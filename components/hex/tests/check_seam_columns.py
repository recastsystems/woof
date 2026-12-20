"""Check two independent METIS rank updates against the entire horizontal FCT step.

The input halos come solely from peer sends. No CUDA or communication runtime
is exercised. Remap an already constructed stencil, including its original
order. Only the three-ring layout's owned results and shared faces count.
"""
import argparse
import json
import tempfile
from types import SimpleNamespace
from pathlib import Path

import netCDF4
import numpy as np

from woof.hex.ad.rank_map import load_layouts
from woof.hex.partition_executor_v841 import HaloExchangeTables
from check_fct_columns import compile_host, replay_horizontal


def words(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    return int(np.count_nonzero(a.view('u4') != b.view('u4')))


class Pair:
    def __init__(self, grid, tmp, skip, alias_missing):
        self.layouts = load_layouts(grid, 2, tmp)
        self.tables = [HaloExchangeTables.build(self.layouts, p) for p in range(2)]
        self.skip = skip
        self.alias_missing = alias_missing
        self.ranks = []
        self.shared = {}
        self.errors = 0

    def exchange(self, a, kind, skip=False):
        owned = []
        for part in self.layouts:
            ids = getattr(part, kind+'_l2g')[:getattr(part, 'n_owned_'+kind+'s')]
            owned.append(np.take(a, ids, axis=-1))
        for rank in range(2):
            send = getattr(self.tables[1-rank], kind+'_send')
            actual = np.take(owned[1-rank], send, axis=-1)
            if skip and rank == 1:
                actual.fill(0)
            yield np.concatenate((owned[rank], actual), axis=-1)

    def geometry(self, run, dt, area, dz, counts, edges, sign, dv, inv, inv_dz,
                 wind, rho, target, coe, neighbors, adv, edge_mask, pad):
        self.pad = pad
        self.run = run
        self.dt = dt
        self.n = rho.shape[1]
        self.levels = len(rho)
        self.area = area.sum(dtype='d')
        self.slots = edges.shape[1]
        self.width = adv[0].shape[-1]
        for rank, (p, flux, old) in enumerate(zip(
                self.layouts, self.exchange(wind, 'edge'), self.exchange(rho, 'cell'))):
            c, e = p.cell_l2g, p.edge_l2g
            ci, ei = p.cell_g2l(), p.edge_g2l()
            local = SimpleNamespace()
            local.n, local.e = len(c), len(e)
            local.rank = rank
            local.out = np.empty_like(old)
            local.rho = old
            local.wind = flux
            local.dv, local.inv = dv[e], inv[c]
            local.inv_dz = inv_dz
            local.vertical = np.zeros((self.levels+1, len(c)), 'f')
            local.mask = edge_mask[e]
            local.owner = c[:p.n_owned_cells]
            local.weight = dz[:, None] * (area[local.owner].astype('d')/self.area)
            local.sign = sign[c]
            # A stencil leaving ring three can never be needed by an owned
            # output. Give such incomplete rows finite, in-bounds padding.
            def translate(ids, inverse):
                return np.maximum(0, inverse[ids]).astype('i')
            local.count = counts[c]
            local.edges = translate(edges[c], ei)
            local.neighbors = translate(neighbors[c], ci)
            local.coe = translate(coe[e], ci)
            local.adv = [v[e].copy() for v in adv]
            padded = np.append(ci, len(c))
            local.adv[3] = translate(adv[3][e], padded)
            member = np.zeros(len(ci), bool)
            member[local.owner] = True
            orient = member[coe[:, 1]].astype('i') - member[coe[:, 0]].astype('i')
            cut = np.flatnonzero(orient)
            local.cut = ei[cut]
            assert len(cut) and np.min(local.cut) >= 0
            assert (ci[coe[cut]] >= 0).all()
            local.factor = (dz[:, None] * orient[cut])/self.area
            self.ranks.append(local)
            run('transport_target_density_v841', self.levels, len(c), len(e), self.slots,
                1, dt, local.count, local.edges, local.sign, local.dv, local.inv,
                flux, local.vertical, inv_dz, old, old, local.out)
            # A remote stencil on the truncated outer ring has no consumers
            # in the owned calculation. Do not silently clip owned density.
            assert np.isfinite(local.out).all() and local.out.min() > 0
            self.record(local, 'dry', target, old, local.out,
                        [flux[:, local.cut]], local.factor * local.dv[local.cut] * dt)

    def record(self, r, field, whole, before, after, faces, factor, tracer=False):
        count = len(r.owner)
        mass0 = r.weight * r.rho[:, :count] if tracer else r.weight
        mass1 = r.weight * r.out[:, :count] if tracer else r.weight
        initial = before[:, :count]*mass0
        change = (after[:, :count]*mass1 - initial).sum()
        stock = initial.sum()
        influx = sum((factor * face).sum() for face in faces)
        limit = (abs(stock)+abs(influx)+abs(change))*2**-23
        residual = change-influx
        bad = words(whole[:, r.owner], after[:, :count])
        if r.rank == 0:
            self.shared[field] = (faces, influx)
            different = 0
            mismatch = 0.
        else:
            previous, value = self.shared.pop(field)
            different = sum(words(a,b) for a,b in zip(previous,faces,strict=True))
            mismatch = influx + value
        self.errors += bad + different + int(mismatch != 0.) + int(abs(residual) > limit)
        print(json.dumps(dict(n=self.n, levels=self.levels, dt=self.dt, field=field,
            rank=r.rank, owned=count, halo=r.n-count, shared_edges=len(r.cut),
            skip_qv=self.skip, alias_missing=self.alias_missing, stock=stock, delta=change, net=influx, residual=residual,
            screen=limit, differing_words=bad, compared_words=count*self.levels,
            face_mismatches=different if r.rank else None,
            face_words=sum(x.size for x in faces) if r.rank else None,
            seam=mismatch if r.rank else None, equivalent_W_m2=None if field=='dry'
            else residual*2.5e6/self.dt), allow_nan=False), flush=True)

    def tracer(self, field, old, output):
        stages = []
        for r, q in zip(self.ranks, self.exchange(old, 'cell', self.skip and field=='qv')):
            run, nz, nc, ne = self.run, self.levels, r.n, r.e
            source, low, high, after = (np.empty_like(q) for _ in range(4))
            hi, up, res = (np.empty((1,nz,ne),'f') for _ in range(3))
            run('transport_edge_values_mono_v841', 1, nz, nc+self.pad, ne, self.width,
                .25, np.pad(q, ((0,0),(0,0),(0,1))) if self.pad else q, r.wind, *r.adv, hi)
            run('fct_minmax_source', 1, nz, nc, self.slots, self.dt,
                r.count, r.neighbors, q, np.zeros_like(q), r.rho, source, low, high)
            mass = source*r.rho
            inc, out = np.zeros_like(q), np.zeros_like(q)
            run('fct_edge_residual_v841', 1, nz, nc, ne, self.dt, source, r.wind,
                r.dv, r.coe, hi, up, res)
            if r.mask.any():
                run('fct_boundary_residual_v841', 1, nz, ne, r.mask, res)
            run('fct_horizontal_low_order_v841', 1, nz, nc, ne, self.slots, r.count,
                r.edges, r.sign, r.inv, up, res, mass, inc, out)
            run('fct_scale', 1, nz, nc, low, high, r.out, mass, inc, out)
            stages.append((r, q, mass, inc, out, res, up, after))
        # Round E publishes each owner's scale factors before limiting.
        for sender, stage in enumerate(stages):
            table = self.tables[sender].cell_send
            start = len(stages[1-sender][0].owner)
            for i in (3, 4):
                stages[1-sender][i][:,:,start:] = stage[i][:,:,table]
        for r, q, mass, inc, out, res, up, after in stages:
            nc, ne = r.n, r.e
            run('fct_limit_horizontal', 1, nz, nc, ne, r.coe, inc, out, res)
            run('fct_finish_v841', 1, nz, nc, ne, self.slots, r.count, r.edges,
                r.sign, r.inv, r.inv_dz, res, r.vertical, r.out, mass, after)
            self.record(r, field, output[0], q[0], after[0],
                        [v[0][:, r.cut] for v in (up,res)], r.factor, tracer=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('init', type=Path)
    parser.add_argument('--grid', type=Path)
    parser.add_argument('--dt', type=float, required=True)
    parser.add_argument('--skip-qv', action='store_true')
    parser.add_argument('--alias-missing', action='store_true',
                        help='negative control remapping exterior references to cell zero')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, netCDF4.Dataset(args.init) as d:
        d.set_auto_mask(False)
        pair = Pair(args.grid or args.init, Path(tmp), args.skip_qv, args.alias_missing)
        replay_horizontal(d, args.dt, compile_host(tmp), False, None,
                          species=['qv'] if args.skip_qv else None, pair=pair)
        assert not pair.shared and not pair.errors, pair.errors
