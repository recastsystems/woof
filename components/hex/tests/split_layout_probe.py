"""Experimental CPU check of the forecast door's fixed-step partitions.

Run with GRID [HISTORY DIAG ...]. For each provided numeric array the native
projector cuts native-precision values from the Rust bridge by global ID. Corrupt all halo replicas, then
require native owner assembly to reconstruct every original word. Connectivity
values here are global IDs, as published. This checks transport and assembly,
not GPU dynamics or local renumbering of the model's internal connectivity.

With --column-files, also give the column history collector each local
slice, with halo words inverted. Data come from the supplied frame.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from woof.netcdf_bridge import open_dataset
from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays
from woof.hex.drivers.samehost_forecast_v841 import built_layout_arguments, _layouts_and_tables
from woof.hex.file_digest import sha256_file
from woof.hex.mpasphys.partition_v842 import _project_buffer, gather_owned_field, partition_maps
from woof.hex.mpasphys.rank_ledger import MIB, rank_ledger

ENTITIES = ("nCells", "nEdges", "nVertices")


def roundtrip(name, values, dims, layout, parts, maps):
    if values.dtype not in (np.float32, np.int32):
        raise ValueError(f"{name}: expected native 32-bit words, got {values.dtype}")
    axes = [(axis, dim) for axis, dim in enumerate(dims) if dim in ENTITIES]
    if len(axes) > 1:
        raise ValueError(f"{name}: ambiguous target axes {axes}")
    layout.dimensions.update({d: n for d, n in zip(dims, values.shape) if d not in ENTITIES})
    for axis, dim in axes:
        if layout.dimensions[dim] != values.shape[axis]:
            raise ValueError(f"{name}: field and grid disagree on {dim}")
    # Published arrays include real columns and omit the native dummy.
    row = dict(name=name, pool="published", kind="real" if values.dtype.kind == "f" else "integer",
               dimensions=[d+"All" if d in ENTITIES else d for d in dims], shape=values.shape)
    buffers = [_project_buffer(values, row, layout, mapping) for mapping in maps]
    poisoned = 0
    for axis, dim in axes:
        for mapping, local in zip(maps, buffers):
            _, owned, _ = mapping[dim]
            replica = np.moveaxis(local, axis, 0)[owned:]
            replica.view(np.uint32)[:] ^= np.uint32(0xffffffff)
            poisoned += replica.size
    result = gather_owned_field(row, layout, parts, buffers, maps=maps)
    if result.shape != values.shape:
        raise AssertionError(f"{name}: shape changed")
    different = int(np.count_nonzero(values.view(np.uint32) != result.view(np.uint32)))
    if different:
        raise AssertionError(f"{name}: {different} unequal words after assembly")
    return dict(values=values.size, poisoned=poisoned, different=different)


def column_roundtrip(name, values, dims, layouts):
    """Put the mesh axis last as in a column capture, then invoke the forecast collector."""
    kinds = dict(nCells="cell", nEdges="edge", nVertices="vertex")
    axes = [(i, d) for i, d in enumerate(dims) if d in kinds]
    if len(axes) > 1 or values.dtype.kind not in "iuf":
        raise ValueError(f"{name}: unsupported column array {dims}, {values.dtype}")
    words = np.dtype(f"u{values.dtype.itemsize}")
    mappings = []
    poisoned = 0
    kind = "none"
    if axes:
        axis, dim = axes[0]
        kind = kinds[dim]
        values = np.moveaxis(values, axis, -1)
        for layout in layouts:
            plural = dim[1:].lower()
            if values.shape[-1] != getattr(layout, "_global_" + plural):
                raise ValueError(f"{name}: field and grid disagree on {dim}")
            local = np.take(values, getattr(layout, kind + "_l2g"), axis=-1)
            halo = local[..., getattr(layout, "n_owned_" + plural):].view(words)
            np.invert(halo, out=halo)
            poisoned += halo.size
            mappings.append({name: local})
    else:
        mappings = [{name: values} for _ in layouts]
    result = assemble_owned_arrays(layouts, mappings, kinds={name: kind})[name]
    if result.shape != values.shape or result.dtype != values.dtype:
        raise AssertionError(f"{name}: column schema changed")
    different = int(np.count_nonzero(values.view(words) != result.view(words)))
    if different:
        raise AssertionError(f"{name}: {different} unequal column words after assembly")
    return dict(kind=kind, values=values.size, poisoned=poisoned, different=different)


def column_frames(files, layouts):
    fields = {}
    hashes = {}
    for file in files:
        if file.name in hashes:
            raise ValueError(f"duplicate input {file.name}")
        hashes[file.name] = sha256_file(file)
        with open_dataset(file) as ds:
            for key, var in ds.variables.items():
                if var.dtype.kind in "OSU":
                    continue
                var.set_auto_maskandscale(False)
                # The bridge otherwise retains each decoded float64 payload
                # through the end of the frame, including the edge winds.
                fields[file.name + "/" + key] = column_roundtrip(
                    key, np.asarray(var.read_transformed(cache=False), dtype=var.dtype), var.dimensions, layouts)
    if not any(row["poisoned"] for row in fields.values()):
        raise ValueError("no column halo words checked")
    return dict(sha256=hashes, fields=fields, numeric_values=sum(r["values"] for r in fields.values()),
                poisoned=sum(r["poisoned"] for r in fields.values()),
                different=sum(r["different"] for r in fields.values()))


def probe(grid, files, ranks, levels, column_files=()):
    sha = sha256_file(grid)
    with open_dataset(grid) as ds:
        extent = {name: len(ds.dimensions[name]) for name in ENTITIES}
    layout = SimpleNamespace(dimensions=extent.copy())
    record = dict(grid=grid.name, sha256=sha, extent=extent, levels=levels, partitions=[])
    for count in ranks:
        args = built_layout_arguments(SimpleNamespace(), SimpleNamespace(grid=grid), count)
        part_hash = sha256_file(args.samehost_part)
        parts, _ = _layouts_and_tables(args.samehost_layouts, mesh_sha256=sha, part_sha256=part_hash)
        if len(parts) != count:
            raise ValueError("partition count changed")
        maps = partition_maps(layout, parts)
        pricing = [rank_ledger(p.n_local_cells, levels, suite="convection_permitting",
                               owned_cells=p.n_owned_cells) for p in parts]
        fields = {}
        for key, n in extent.items():
            fields[key] = roundtrip(key, np.arange(n, dtype=np.int32), [key], layout, parts, maps)
        for file in files:
            with open_dataset(file) as ds:
                for key, var in ds.variables.items():
                    if var.dtype.kind in "OSU":
                        continue
                    name = file.name + "/" + key
                    if name in fields:
                        raise ValueError(f"duplicate input {name}")
                    var.set_auto_maskandscale(False)
                    fields[name] = roundtrip(key, np.asarray(var[...], dtype=var.dtype), var.dimensions, layout, parts, maps)
        rows = [r for k, r in fields.items() if k not in ENTITIES]
        record["partitions"].append(dict(
            ranks=count, part_sha256=part_hash, owned=[int(p.n_owned_cells) for p in parts],
            local=[int(p.n_local_cells) for p in parts],
            required_mib=[p["required_bytes"]/MIB for p in pricing], fields=fields,
            numeric_values=sum(r["values"] for r in rows), poisoned=sum(r["poisoned"] for r in rows),
            different=sum(r["different"] for r in rows)))
        if column_files:
            record["partitions"][-1]["column"] = column_frames(column_files, parts)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--ranks", type=int, nargs="+", choices=[2, 3, 4], default=[2, 3, 4])
    parser.add_argument("--levels", type=int, default=55)
    parser.add_argument("--column-files", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(probe(args.grid, args.files, args.ranks, args.levels, args.column_files), indent=2))
