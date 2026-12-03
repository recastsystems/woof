"""The cell centres of a hex mesh, filed by cube tile, for a globe that draws each cell to its own edge (``cells.wcc``).

A hex (MPAS) mesh is the Voronoi tessellation of its cell centres on the sphere, so a point's cell is its nearest
centre. A page that holds the centres in view can therefore colour every pixel with the value of the cell it falls in,
read from the data tiles at that cell's centre: the colour then ends exactly on the cell's edge at any zoom, whatever
level the tiles were written at. Every kept store holds this file beside its index (woof.hex.store_record), and
``woof hex tiles`` puts it beside the manifest and names it there as ``run.cells``.

THE BREAKAGE THIS PREVENTS (18Z live cycle, 24-25 Nov 2026): the cycle's tiles were made cell-true by hand, and the
file of cell centres the page needs was made by a second hand step with a tool kept in the site's checkout; a cycle
tiled by the one command alone came out with staircase edges one or two texels off each cell's outline.

Each cell is filed under one tile of the equiangular cube (the tile pyramid's own cube, rw-wxtiles ``cube.rs``) at a
level chosen from its own size, so a tile holds a few thousand cells whatever the spacing (about 64 cells a side,
levels 0 to 7); a reader fetches, by byte range, only the tiles in view.

Layout, little endian::

    bytes 0-3 'WCC1'; uint32 version (2); uint32 cells; uint32 tiles; char[48] mesh name (zero padded)     64 bytes
    tiles x 20 bytes: uint8 level, uint8 face, uint16 x, uint16 y, uint16 unused, uint32 first cell,
                      uint32 cells, float32 largest cell radius in the tile (km)
    then for each tile in that order (at byte 64 + 20 * tiles + 10 * first):
        cells x (uint16 qu, uint16 qv, uint16 qr), then cells x uint32 cell id (the mesh's indexToCellID)

A centre is at face coordinates ``u = (x + qu / 65535) / 2**level``, ``v = (y + qv / 65535) / 2**level``. The low 14
bits of ``qr`` are the cell's radius (centre to farthest corner) as a fraction of the tile's side,
``(pi / 2) * 6371.229 / 2**level`` km, over 65535; its top two bits are the cell's barb rank (:func:`barb_ranks`).

Version 3 (written whenever the mesh file holds ``cellsOnVertex``) adds, after the last tile's cells, the mesh's dual
triangles, so the page draws contour lines from the cells' own values (the site's ``wx/duals.ts``). Each mesh vertex
where three cells meet is one triangle, its corners those cells. A triangle is filed under the tile of its first
cell; a corner in another tile is listed with the tile as a halo cell::

    at byte 64 + 20 * tiles + 10 * cells: 'WCT1'; uint32 triangles; uint32 halo cells; uint32 unused     16 bytes
    tiles x 16 bytes (the tiles' own order): uint32 first halo cell, uint32 halo cells, uint32 first triangle,
                      uint32 triangles
    then for each tile: halo cells x (uint8 level, uint8 face, uint16 x, uint16 y, uint16 qu, uint16 qv: the cell's
        own tile and place there, so its centre reads back bit for bit the same from either tile), then
        triangles x 3 uint16: a corner under the tile's cell count is that cell of the tile, in the tile's order;
        one at or over it is halo cell (corner - cells). Corners run counter-clockwise seen from outside the Earth.

A reader of version 2 reads a version 3 file as it did: the cells' part is unchanged. The layout is the site tool's
(``tools/atlas-mesh-cells.py``), byte for byte.

THE BREAKAGE VERSION 3 PREVENTS (25-26 Nov 2026): the globe's contour lines from cells need the triangles, which
only the site's hand tool wrote; a run tiled by ``woof hex globe`` alone rendered its isobars as hexagon staircases.
"""

from __future__ import annotations

import math
import os
import struct
import threading
from pathlib import Path

CENTRES_FILE = "cells.wcc"
MAGIC = b"WCC1"
TRIANGLES_MAGIC = b"WCT1"
VERSION = 3
EARTH_KM = 6371.229
FACE_KM = math.pi / 2.0 * EARTH_KM
MAX_LEVEL = 7
#: A tile's side is about this many cell spacings, so a tile holds a few thousand cells.
CELLS_PER_SIDE = 64
#: Barbs are thinned by whole-cell strides: ranks 0, 1 and 2 are at least this many cells apart; rank 3 is the rest.
STRIDES = (8, 4, 2)
#: The fixed order the barb ranks are chosen in, so one mesh always gives one file.
RANK_SEED = 20261124
#: The cube's faces as (normal, right, up), in the globe's axes: x toward 90 E, y to the north pole, z toward 0 E.
_FACES = (((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
          ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)))


class CentresError(ValueError):
    """The mesh cannot be filed (a cell wider than a tile), or a file is not a cell-centre file."""


def _unit(x, y, z):
    import numpy as np

    p = np.stack([np.asarray(x), np.asarray(y), np.asarray(z)], axis=1).astype(np.float64)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def face_uv(p):
    """Each unit vector's cube face and its coordinates there, both in 0..1 (u to the right, v down)."""

    import numpy as np

    faces = np.asarray(_FACES, dtype=np.float64)
    a = np.abs(p)
    face = np.where((a[:, 0] >= a[:, 1]) & (a[:, 0] >= a[:, 2]), np.where(p[:, 0] >= 0, 0, 1),
                    np.where(a[:, 1] >= a[:, 2], np.where(p[:, 1] >= 0, 2, 3), np.where(p[:, 2] >= 0, 4, 5)))
    normal, right, up = faces[face, 0], faces[face, 1], faces[face, 2]
    depth = np.einsum("ij,ij->i", p, normal)
    us = np.arctan(np.einsum("ij,ij->i", p, right) / depth) * 4.0 / np.pi
    ut = np.arctan(np.einsum("ij,ij->i", p, up) / depth) * 4.0 / np.pi
    return face, (us + 1.0) * 0.5, (1.0 - ut) * 0.5


def uv_vector(face, u, v):
    """The unit vectors of face coordinates (the inverse of :func:`face_uv`)."""

    import numpy as np

    faces = np.asarray(_FACES, dtype=np.float64)
    s = np.tan((np.asarray(u) * 2.0 - 1.0) * np.pi / 4.0)[:, None]
    t = np.tan((1.0 - np.asarray(v) * 2.0) * np.pi / 4.0)[:, None]
    q = faces[face, 0] + s * faces[face, 1] + t * faces[face, 2]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def barb_ranks(cells_on_cell, n_edges, seed: int = RANK_SEED):
    """Each cell's barb rank, by whole-cell strides along the mesh's own neighbours: rank 0 cells are at least 8
    cells apart (steps from neighbour to neighbour), rank 1 at least 4 from every rank 0 or 1 cell, rank 2 at least
    2, rank 3 every other cell. Chosen greedily in one fixed random order over the whole mesh, so the sets have no
    seams and are nested: a closer view only adds barbs to those already drawn."""

    import numpy as np

    n = len(n_edges)
    rank = np.full(n, 3, dtype=np.int64)
    order = np.random.default_rng(seed).permutation(n)
    near = [cells_on_cell[i, : n_edges[i]] for i in range(n)]
    for j, stride in enumerate(STRIDES):
        blocked = np.zeros(n, dtype=bool)

        def block(cell: int) -> None:
            # Every cell fewer than `stride` steps from this one.
            seen = {cell}
            front = [cell]
            for _ in range(stride - 1):
                following = []
                for a in front:
                    for b in near[a]:
                        if b >= 0 and b not in seen:
                            seen.add(b)
                            following.append(b)
                front = following
            blocked[list(seen)] = True

        for cell in np.flatnonzero(rank < j):
            block(int(cell))
        for cell in order:
            if rank[cell] < j or blocked[cell]:
                continue
            rank[cell] = j
            block(int(cell))
    return rank


def cell_radius_km(centre, corner, n_edges, corners_on_cell):
    """Each cell's radius: the angle from its centre to its farthest corner, km."""

    import numpy as np

    radius = np.zeros(len(centre))
    for j in range(corners_on_cell.shape[1]):
        on = j < n_edges
        w = corner[np.where(on, corners_on_cell[:, j], 0)]
        angle = np.arctan2(np.linalg.norm(np.cross(centre, w), axis=1), np.einsum("ij,ij->i", centre, w))
        radius = np.where(on, np.maximum(radius, angle), radius)
    return radius * EARTH_KM


def dual_triangles(cells_on_vertex, centre):
    """The mesh's dual triangles as rows of three cell indices (0-based), counter-clockwise seen from outside: one for
    each mesh vertex where three cells meet (a vertex on a regional mesh's rim has fewer, and is no triangle)."""

    import numpy as np

    t = np.asarray(cells_on_vertex, dtype=np.int64)
    t = t[(t >= 0).all(axis=1)]
    a, b, d = centre[t[:, 0]], centre[t[:, 1]], centre[t[:, 2]]
    clockwise = np.einsum("ij,ij->i", np.cross(b - a, d - a), a) < 0
    t[clockwise] = t[clockwise][:, [0, 2, 1]]
    return t


def _triangles_bytes(tris, placed, order, starts, counts) -> tuple[bytes, int]:
    """The dual-triangle section (version 3) for cells filed as ``order``/``starts``/``counts`` say; ``placed`` is
    each cell's (level, face, x, y, qu, qv) there. Returns the bytes and the number of halo cells."""

    import numpy as np

    n = len(placed)
    tile_of = np.empty(n, dtype=np.int64)
    local_of = np.empty(n, dtype=np.int64)
    for k, (s, m) in enumerate(zip(starts, counts)):
        i = order[s:s + m]
        tile_of[i] = k
        local_of[i] = np.arange(m)
    owner = tile_of[tris[:, 0]]
    by = np.argsort(owner, kind="stable")
    tris, owner = tris[by], owner[by]
    t_start = np.searchsorted(owner, np.arange(len(starts)), side="left")
    t_end = np.searchsorted(owner, np.arange(len(starts)), side="right")
    halo_type = [("level", "u1"), ("face", "u1"), ("x", "<u2"), ("y", "<u2"), ("qu", "<u2"), ("qv", "<u2")]
    rows, blocks = [], []
    halo_total = 0
    for k, m in enumerate(counts):
        t = tris[t_start[k]:t_end[k]]
        inside = tile_of[t] == k
        halo_cells, inverse = np.unique(t[~inside], return_inverse=True)
        idx = np.where(inside, local_of[t], 0)
        idx[~inside] = m + inverse
        if len(t) and idx.max() > 65535:
            raise CentresError(f"a tile's cells and halo cells are over 65535: {idx.max() + 1}")
        rows.append(struct.pack("<IIII", halo_total, len(halo_cells), int(t_start[k]), len(t)))
        halo = np.zeros(len(halo_cells), dtype=halo_type)
        for j, field in enumerate(halo.dtype.names):
            halo[field] = placed[halo_cells, j]
        blocks.append(halo.tobytes() + idx.astype("<u2").tobytes())
        halo_total += len(halo_cells)
    head = TRIANGLES_MAGIC + struct.pack("<III", len(tris), halo_total, 0)
    return head + b"".join(rows) + b"".join(blocks), halo_total


def centres_bytes(centre, radius_km, ids, name: str, rank=None, tris=None) -> tuple[bytes, dict]:
    """The file's bytes for cells given as unit vectors (the globe's axes), radii (km), ids and barb ranks (version
    2), and the mesh's dual triangles when given (rows of three indices into ``centre``: version 3); and a summary
    (tiles, cells at each level, most cells in a tile, triangles)."""

    import numpy as np

    n = len(centre)
    level = np.clip(np.rint(np.log2(FACE_KM / (CELLS_PER_SIDE * np.sqrt(3.0) * radius_km))), 0, MAX_LEVEL).astype(np.int64)
    face, u, v = face_uv(centre)
    side = (1 << level).astype(np.float64)
    tx = np.minimum(np.floor(u * side), side - 1).astype(np.int64)
    ty = np.minimum(np.floor(v * side), side - 1).astype(np.int64)
    qu = np.clip(np.rint((u * side - tx) * 65535), 0, 65535).astype(np.uint16)
    qv = np.clip(np.rint((v * side - ty) * 65535), 0, 65535).astype(np.uint16)
    qr = np.ceil(radius_km / (FACE_KM / side) * 65535) + 1
    if qr.max() >= 16384:
        raise CentresError(f"a cell's radius needs more than 14 bits of its tile's side ({qr.max():.0f}): "
                           "the mesh is coarser than the file's coarsest tile")
    if rank is not None:
        qr = qr + np.asarray(rank, dtype=np.int64) * 16384
    qr = qr.astype(np.uint16)
    key = ((level * 8 + face) << 40) | (ty << 20) | tx
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    starts = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
    counts = np.diff(np.r_[starts, n])
    ids = np.asarray(ids)
    rows, blocks = [], []
    for start, count in zip(starts, counts):
        i = order[start:start + count]
        rows.append(struct.pack("<BBHHHIIf", int(level[i[0]]), int(face[i[0]]), int(tx[i[0]]), int(ty[i[0]]), 0,
                                int(start), int(count), float(radius_km[i].max())))
        blocks.append(np.stack([qu[i], qv[i], qr[i]], axis=1).astype("<u2").tobytes() + ids[i].astype("<u4").tobytes())
    version = 1 if rank is None else 2 if tris is None else 3
    head = MAGIC + struct.pack("<III", version, n, len(rows)) \
        + name.encode("ascii", "replace")[:48].ljust(48, b"\0")
    summary = {"cells": int(n), "tiles": len(rows), "most_cells_in_a_tile": int(counts.max()) if n else 0,
               "cells_by_level": {int(k): int((level == k).sum()) for k in np.unique(level)}, "version": version}
    tail = b""
    if version == 3:
        placed = np.stack([level, face, tx, ty, qu.astype(np.int64), qv.astype(np.int64)], axis=1)
        tail, halo = _triangles_bytes(np.asarray(tris, dtype=np.int64), placed, order, starts, counts)
        summary.update(triangles=int(len(tris)), halo_cells=int(halo))
    return head + b"".join(rows) + b"".join(blocks) + tail, summary


def write_centres(mesh: Path, out: Path) -> dict:
    """``out`` (``cells.wcc``) from any file of the mesh that holds its cells' centres, corners and neighbours (a
    ``.grid.nc`` or a ``.static.nc``), whole or not at all; the summary of what was written."""

    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(mesh)) as grid:
        # MPAS's axes are z to the north pole and x toward 0 E; the globe's are y north and z toward 0 E.
        centre = _unit(grid["yCell"][:], grid["zCell"][:], grid["xCell"][:])
        corner = _unit(grid["yVertex"][:], grid["zVertex"][:], grid["xVertex"][:])
        n_edges = np.asarray(grid["nEdgesOnCell"][:], dtype=np.int64)
        corners_on_cell = np.asarray(grid["verticesOnCell"][:], dtype=np.int64) - 1
        cells_on_cell = np.asarray(grid["cellsOnCell"][:], dtype=np.int64) - 1
        ids = (np.asarray(grid["indexToCellID"][:], dtype=np.int64) if "indexToCellID" in grid.variables
               else np.arange(1, len(centre) + 1))
        cells_on_vertex = (np.asarray(grid["cellsOnVertex"][:], dtype=np.int64) - 1
                           if "cellsOnVertex" in grid.variables else None)
    radius = cell_radius_km(centre, corner, n_edges, corners_on_cell)
    rank = barb_ranks(cells_on_cell, n_edges)
    name = Path(mesh).name.split(".")[0]
    tris = None if cells_on_vertex is None else dual_triangles(cells_on_vertex, centre)
    body, summary = centres_bytes(centre, radius, ids, name, rank, tris)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A name of this writer's own: two tile jobs in one process once shared a name and one lost its file.
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(body)
    os.replace(tmp, out)
    summary.update(file=str(out), bytes=len(body), mesh=name,
                   radius_km=[round(float(radius.min()), 3), round(float(radius.max()), 3)],
                   barb_ranks=np.bincount(rank, minlength=4).tolist())
    return summary


def read_centres(path: Path) -> dict:
    """A cell-centre file back as arrays: each cell's unit vector, latitude and longitude (degrees), radius (km),
    id and barb rank, in the file's order; and its tiles."""

    import numpy as np

    raw = Path(path).read_bytes()
    if raw[:4] != MAGIC or len(raw) < 64:
        raise CentresError(f"{path} is not a cell-centre file")
    version, n, tiles = struct.unpack_from("<III", raw, 4)
    if version not in (1, 2, VERSION):
        raise CentresError(f"{path}: version {version} is not one this reader knows")
    base = 64 + 20 * tiles
    want = whole_size(raw[:64], raw)
    if want is None or len(raw) != want:
        raise CentresError(f"{path}: {len(raw)} bytes, not the {want} of {n} cells in {tiles} tiles (version {version})")
    vector = np.zeros((n, 3))
    radius = np.zeros(n)
    ids = np.zeros(n, dtype=np.int64)
    rank = np.zeros(n, dtype=np.int64)
    rows = []
    for k in range(tiles):
        level, face, x, y, _, first, count, largest = struct.unpack_from("<BBHHHIIf", raw, 64 + 20 * k)
        rows.append({"level": level, "face": face, "x": x, "y": y, "first": first, "cells": count,
                     "largest_radius_km": largest})
        at = base + 10 * first
        q = np.frombuffer(raw, "<u2", 3 * count, at).reshape(count, 3).astype(np.int64)
        side = float(1 << level)
        sel = slice(first, first + count)
        vector[sel] = uv_vector(np.full(count, face), (x + q[:, 0] / 65535.0) / side, (y + q[:, 1] / 65535.0) / side)
        low = q[:, 2] & 16383 if version >= 2 else q[:, 2]
        radius[sel] = low / 65535.0 * FACE_KM / side
        rank[sel] = q[:, 2] >> 14 if version >= 2 else 0
        ids[sel] = np.frombuffer(raw, "<u4", count, at + 6 * count)
    lat = np.degrees(np.arcsin(np.clip(vector[:, 1], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(vector[:, 0], vector[:, 2]))
    out = {"version": version, "name": raw[16:64].rstrip(b"\0").decode("ascii", "replace"), "cells": n,
           "tiles": rows, "vector": vector, "lat": lat, "lon": lon, "radius_km": radius, "id": ids, "rank": rank}
    if version >= 3:
        out["triangles"] = _read_triangles(raw, base + 10 * n, rows)
    return out


def whole_size(head: bytes, raw: bytes | None = None, *, read_at=None) -> int | None:
    """The size a whole cell-centre file has, from its first 64 bytes (and, for version 3, the 16 bytes of its
    triangle section's head, taken from ``raw`` or read with ``read_at(offset, size)``); None when it is not one."""

    if len(head) < 16 or head[:4] != MAGIC:
        return None
    version, n, tiles = struct.unpack_from("<III", head, 4)
    cells_end = 64 + 20 * tiles + 10 * n
    if version < 3:
        return cells_end
    tri_head = raw[cells_end:cells_end + 16] if raw is not None else (read_at(cells_end, 16) if read_at else b"")
    if len(tri_head) != 16 or tri_head[:4] != TRIANGLES_MAGIC:
        return None
    triangles, halo, _ = struct.unpack_from("<III", tri_head, 4)
    return cells_end + 16 + 16 * tiles + 10 * halo + 6 * triangles


def file_version(path: Path, cells: int | None = None) -> int | None:
    """The version of the whole cell-centre file at ``path`` (of ``cells`` cells, when given), or ``None`` when there is
    none there, or it is cut short, or it is of another mesh's size."""

    try:
        with open(path, "rb") as handle:
            head = handle.read(64)

            def read_at(offset: int, size: int) -> bytes:
                handle.seek(offset)
                return handle.read(size)

            want = whole_size(head, read_at=read_at)
        if want is None or os.path.getsize(path) != want:
            return None
        version, n, _tiles = struct.unpack_from("<III", head, 4)
        return version if not cells or int(cells) == n else None
    except OSError:
        return None


def writer_version(mesh: Path) -> int:
    """The version :func:`write_centres` writes from this mesh file: 3 when it holds ``cellsOnVertex`` (the dual
    triangles), else 2. A file of a lower version beside a store or a tile folder of this mesh was written by an older
    writer, and is written again."""

    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(mesh)) as grid:
        return VERSION if "cellsOnVertex" in grid.variables else 2


def _read_triangles(raw: bytes, at: int, rows: list[dict]):
    """A version 3 file's dual triangles as rows of three cell indices in the file's order, each halo corner found
    in its own tile at its very place there (so two tiles' triangles share their corners)."""

    import numpy as np

    halo_type = [("level", "u1"), ("face", "u1"), ("x", "<u2"), ("y", "<u2"), ("qu", "<u2"), ("qv", "<u2")]
    tiles = len(rows)
    table = np.frombuffer(raw, "<u4", 4 * tiles, at + 16).reshape(tiles, 4).astype(np.int64)
    body = at + 16 + 16 * tiles
    base = 64 + 20 * tiles
    place: dict[tuple, int] = {}
    for row in rows:
        q = np.frombuffer(raw, "<u2", 3 * row["cells"], base + 10 * row["first"]).reshape(-1, 3)
        tile = (row["level"], row["face"], row["x"], row["y"])
        for j, (qu, qv) in enumerate(q[:, :2].tolist()):
            place.setdefault(tile + (qu, qv), row["first"] + j)
    out = []
    for row, (first_halo, halo_n, first_tri, tri_n) in zip(rows, table.tolist()):
        start = body + 10 * first_halo + 6 * first_tri
        halo = np.frombuffer(raw, halo_type, halo_n, start)
        halo_index = np.array([place.get(tuple(int(h[f]) for f in ("level", "face", "x", "y", "qu", "qv")), -1)
                               for h in halo], dtype=np.int64)
        tri = np.frombuffer(raw, "<u2", 3 * tri_n, start + 10 * halo_n).reshape(tri_n, 3).astype(np.int64)
        m = row["cells"]
        inside = tri < m
        g = np.where(inside, row["first"] + tri, halo_index[np.clip(tri - m, 0, max(halo_n - 1, 0))] if halo_n else -1)
        out.append(g)
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.int64)
