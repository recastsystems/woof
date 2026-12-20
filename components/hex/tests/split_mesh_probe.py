"""Experimental CPU geometry check of the active LTS partitions on a supplied MPAS grid.

Checks ownership and boundary replication. Pass --init to include cold-start
CFL and transport demotions using the native mesh overlay.
Pass --column-files to reassemble an existing frame across the block layouts.
This is not a forecast. Use split_equals_whole.py for the GPU differential.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from woof.netcdf_bridge import open_dataset
from woof.hex.fullstep_lts import buffer_rates
from woof.hex.fullstep_lts_admission import boundary_zone, EARTH_RADIUS_M, MOVING_CONVECTIVE_SPACING_M
from woof.hex.fullstep_lts_blocks import build_block_plan, blocks_per_class
from woof.hex.fullstep_lts_classes import build_class_plan, cell_spacing, grade_rates, inner_edges
from woof.hex.drivers.fullstep_lts_restart_v841 import block_digest, plan_digest


def owners(layouts, kind, count):
    assigned = np.full(count, -1, dtype=np.int32)
    for index, layout in layouts:
        name = "vertices" if kind == "vertex" else kind + "s"
        ids = getattr(layout, kind + "_l2g")[:getattr(layout, "n_owned_" + name)]
        if np.any(assigned[ids] != -1) or len(ids) != len(np.unique(ids)):
            raise AssertionError(f"duplicate {kind} owner")
        assigned[ids] = index
    if np.any(assigned < 0):
        raise AssertionError(f"missing {kind} owner")
    return assigned


def check_transfers(blocks, whole):
    """Send global IDs through each ordered gather/scatter table and compare with local IDs."""
    result = {}
    for kind in ("cell", "edge"):
        attr = kind + "_l2g"
        owned = "n_owned_" + kind + "s"
        peer_words = mail_words = 0
        for members, rows in zip(blocks.by_class, blocks.transport):
            if rows is None:
                continue
            for rank, row in enumerate(rows):
                layout = blocks.blocks[members[rank]].layout
                ids = getattr(layout, attr)
                start = getattr(row, owned)
                end = getattr(row, "n_local_" + kind + "s")
                received = np.full(end - start, -1, dtype=np.int64)
                for peer in row.peers:
                    reverse = next(p for p in rows[peer.peer].peers if p.peer == rank)
                    source = blocks.blocks[members[peer.peer]].layout
                    send = getattr(reverse, kind + "_send")
                    recv = getattr(peer, kind + "_recv")
                    if (len(send) != len(recv) or np.any(send < 0) or np.any(recv < start)
                            or np.any(send >= getattr(rows[peer.peer], owned))
                            or np.any(received[recv - start] >= 0)):
                        raise AssertionError(f"invalid {kind} peer exchange")
                    received[recv - start] = getattr(source, attr)[send]
                if not np.array_equal(received, ids[start:end]):
                    raise AssertionError(f"misrouted {kind} peer")
                peer_words += received.size
        slots = sum(getattr(b, f"pub_{kind}_mail").size for b in blocks.blocks)
        cards = {d: np.full(slots, -1, dtype=np.int64) for d in blocks.devices}
        for b in blocks.blocks:
            ids = getattr(b.layout, attr)
            cards[b.device][getattr(b, f"pub_{kind}_mail")] = ids[getattr(b, f"pub_{kind}_local")]
        for (gid, card), route in getattr(blocks, f"route_{kind}s").items():
            source = blocks.blocks[gid]
            if not np.isin(route, getattr(source, f"pub_{kind}_mail")).all():
                raise AssertionError(f"unpublished {kind} mail")
            cards[card][route] = cards[source.device][route]
        for b in blocks.blocks:
            halo = getattr(b.layout, attr)[getattr(b.layout, owned):]
            foreign = whole[kind][halo] != b.index
            read = getattr(b, f"halo_{kind}_mail")[foreign]
            if not np.array_equal(cards[b.device][read], halo[foreign]):
                raise AssertionError(f"misrouted {kind} mail")
            mail_words += read.size
        result[kind] = dict(peer=peer_words, mail=mail_words)

    edges = blocks.plan.register_edge_global
    buffers = {d: np.full(len(edges), -1, dtype=np.int64) for d in blocks.devices}
    for b in blocks.blocks:
        buffers[b.device][b.fine_slot] = b.layout.edge_l2g[b.fine_edge_local]
    readers = 0
    for members, pulls in zip(blocks.by_class, blocks.register_pulls):
        for source, card, ids in pulls:
            buffers[card][ids] = buffers[source][ids]
        for gid in members:
            b = blocks.blocks[gid]
            received = buffers[b.device][b.packet_slot]
            if (not np.array_equal(received, b.layout.edge_l2g[b.packet_edge_local])
                    or not np.array_equal(received, edges[b.packet_slot])):
                raise AssertionError("misrouted register packet")
            readers += received.size
    return dict(**result, registers=len(edges), packets=readers)


def initial_rates(grid, init, dt, regional, substeps):
    from woof.hex.driver import load_mpas_initial_state, load_mpas_vertical_grid
    from woof.hex.fullstep_lts_admission import admit_mesh_rates
    from woof.hex.mesh import Mesh

    # Only horizontal geometry is consumed from the overlay. The readers
    # below take all vertical metrics and state directly from the init file.
    with open_dataset(init) as ds:
        vertical = frozenset(name for name, var in ds.variables.items()
                             if {"nVertLevels", "nVertLevelsP1"}.intersection(var.dimensions))
    mesh = Mesh.from_netcdf(grid, init, native_parent_chain=True, exclude_variables=vertical)
    # Release reconstruction and stencil tables before loading a full column
    # stack. Use the validated, zero-based mesh arrays for all connectivity.
    keep = {"dcEdge", "dvEdge", "cellsOnEdge", "areaCell", "edgesOnCell", "nEdgesOnCell", "bdyMaskCell"}
    arrays = {name: value for name, value in mesh.arrays.items() if name in keep}
    for name, value in arrays.items():
        if getattr(value, "dtype", None) == np.float64:
            arrays[name] = np.ascontiguousarray(value, dtype=np.float32)
    mesh = SimpleNamespace(arrays=arrays, area_cell=arrays["areaCell"])
    profile = load_mpas_vertical_grid(init, mesh, config_coef_3rd_order=0.25,
                                      allow_regional_sentinels=regional)
    state, reference, saved = load_mpas_initial_state(
        init, mesh, profile.vertical_grid, scalar_names=(), reference_path=init,
        terrain_metrics=profile.terrain_metrics, return_saved_diagnostics=True,
        cold_start=True, allow_regional_sentinels=regional)
    vertical_grid = profile.vertical_grid
    del reference, profile  # release the base state and terrain coupling before the float64 CFL check
    rates, info = admit_mesh_rates(mesh, state, saved, vertical_grid, dt=dt,
                                   max_rate=4, acoustic_substeps=substeps, target_transport=0.90)
    return rates, dict(init=init.name, acoustic_substeps=substeps, levels=state.rho.shape[0], admission=info)


def check_budget(plan, blocks, interior, pairs):
    """Exercise the diagnostic's actual edge ownership with synthetic accepted fluxes."""
    from contextlib import nullcontext
    from woof.hex.cuda_fullstep_lts_active import FullStepLtsActive
    from woof.hex.cuda_fullstep_lts_multi import FullStepLtsMulti

    cp = SimpleNamespace(cuda=SimpleNamespace(Device=nullcontext, get_current_stream=lambda: SimpleNamespace(
        synchronize=lambda: None)), asarray=np.asarray, asnumpy=np.asarray, float64=np.float64,
        zeros=np.zeros, zeros_like=np.zeros_like, sum=np.sum)
    levels = 55
    dzw = np.linspace(27., 350., levels)
    mask = np.asarray(interior, dtype=bool)
    valid = (pairs >= 0).all(axis=1)
    expected = np.flatnonzero(valid & (mask[pairs[:, 0]] != mask[pairs[:, 1]]))

    def unit(t):
        n = t.layout.n_owned_cells
        return SimpleNamespace(tables=t, index=t.index, n_owned_cells=n,
                               device=getattr(t, "device", 0), budget_edge=None,
                               mass_weight=np.ones((1, n)), interior_weight=None)

    def sample(split):
        units = [unit(t) for t in (blocks.blocks if split else plan.classes)]
        obj = SimpleNamespace(cp=cp, nlev=levels, n_classes=len(plan.classes),
                              **(dict(blocks=units) if split else dict(classes=units)))
        cls = FullStepLtsMulti if split else FullStepLtsActive
        info = cls.attach_interior_budget(obj, mask, dzw, pairs)
        edges = []
        for u in units:
            if u.budget_edge is None:
                continue
            ids = u.tables.layout.edge_l2g[u.budget_edge]
            edges.extend(ids)
            owner = u if split else obj
            values = (ids[None, :] + .1) * np.linspace(.31, .78, levels)[:, None]
            owner.budget_mass[:, u.budget_slot] = values
            if not np.array_equal(owner.budget_sign[u.budget_slot], np.where(mask[pairs[ids, 0]], 1., -1.)):
                raise AssertionError("wrong direction on a boundary edge")
        if not np.array_equal(np.sort(edges), expected):
            raise AssertionError("missing or duplicate flux edges")
        from woof.hex.cuda_fullstep_lts_active import _boundary_outflow
        return info, _boundary_outflow(cp, units if split else [obj], blocks=split)

    reference = sample(False)
    result = sample(True)
    if reference != result or not expected.size:
        raise AssertionError((reference, result))
    return dict(**result[0], outflow=result[1], different=0)


def probe(grid, dt, init=None, substeps=6, column_files=(), budget=False):
    with open_dataset(grid) as ds:
        def read(key, dtype=np.int32):
            return np.asarray(ds.variables[key][:], dtype=dtype)
        coe, cov = read("cellsOnEdge") - 1, read("cellsOnVertex") - 1
        area, dc = read("areaCell", float), read("dcEdge", float)
        if dc.max() < 10:
            dc *= EARTH_RADIUS_M
            area *= EARTH_RADIUS_M**2
        lat, lon = read("latCell", float), read("lonCell", float)
        xyz = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=1)
        geometry = dict(cells_on_cell=read("cellsOnCell") - 1, n_edges_on_cell=read("nEdgesOnCell"),
                        cells_on_edge=coe, cells_on_vertex=cov, area_cell=area,
                        edges_on_edge=read("edgesOnEdge") - 1, n_edges_on_edge=read("nEdgesOnEdge"))
        n = len(area)
        regional = bool(np.any(coe < 0))
        if budget:
            if not regional:
                raise ValueError("a regional grid is required for the interior flux probe")
            interior = read("bdyMaskCell").reshape(-1)[:n] == 0
        if regional:
            donor = int(getattr(ds, "regional_garbage_donor_cell", n - 1))
            zone = boundary_zone(SimpleNamespace(arrays={"bdyMaskCell": read("bdyMaskCell")}), coe, n)
    state = {}
    if init:
        rates, state = initial_rates(grid, init, dt, regional, substeps)
    else:
        spacing = cell_spacing(dc, coe, n)
        rates = np.ones(n, dtype=np.int32)
        for rate in (2, 4):
            rates[spacing >= spacing.min()*rate] = rate
        rates[spacing < MOVING_CONVECTIVE_SPACING_M] = 1
        rates = buffer_rates(rates, inner_edges(coe))
        if regional:
            rates[zone] = 1
        rates = grade_rates(rates, coe)
    plan = build_class_plan(rates=rates, **geometry, dc_edge_m=dc, base_dt=dt,
                            replicated_cells=[donor] if regional else [])
    record = dict(grid=grid.name, dt=dt, cells=n, open_sides=int((coe < 0).sum()),
                  rates={str(r): int((rates == r).sum()) for r in plan.rates}, plan=plan_digest(plan),
                  boundary_zone=int(zone.sum()) if regional else 0, splits=[])
    record.update(state)
    extents = dict(cell=n, edge=len(coe), vertex=len(cov))
    whole = {kind: owners([(t.index, t.layout) for t in plan.classes], kind, count)
             for kind, count in extents.items()}
    for ranks in (2, 3, 4):
        counts = blocks_per_class(plan, ranks)
        blocks = build_block_plan(plan, **geometry, devices=range(ranks), n_blocks=counts, cell_xyz=xyz)
        actual = [(t.index, t.layout) for t in blocks.blocks]
        diffs = {kind: int(np.count_nonzero(owners(actual, kind, count) != whole[kind]))
                 for kind, count in extents.items()}
        if any(diffs.values()):
            raise AssertionError(f"rate assignment changed on {ranks} ranks: {diffs}")
        if regional and any(donor not in layout.cell_l2g for _, layout in actual):
            raise AssertionError("missing replicated boundary donor")
        record["splits"].append(dict(ranks=ranks, counts=counts, used=sorted({b.rank for b in blocks.blocks}),
                                     transfers=check_transfers(blocks, whole),
                                     changed_owners=diffs, sha256=block_digest(blocks)))
        if budget:
            record["splits"][-1]["budget"] = check_budget(plan, blocks, interior, coe)
        if column_files:
            from split_layout_probe import column_frames
            record["splits"][-1]["column"] = column_frames(column_files, [t.layout for t in blocks.blocks])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--substeps", type=int, default=6)
    parser.add_argument("--column-files", type=Path, nargs="+")
    parser.add_argument("--budget", action="store_true")
    args = parser.parse_args()
    print(json.dumps(probe(args.grid, args.dt, args.init, args.substeps, args.column_files, args.budget), indent=2))
