"""Where a limited-area forecast ends: the outline of its cells, for the renderer's overlay file (``areas``).

THE BREAKAGE THIS PREVENTS (a 3 km California region, 16 Dec 2026 13Z): the maps of a region drew the ground beyond the
forecast's edge exactly as they draw dry, calm ground inside it, so a town outside, Sacramento, read as a town with no
rain and no wind. The map outside the outline is shaded grey now and the time line says so.

The outline is the edge of the cells the maps DRAW. The converter leaves out a region's boundary zone (``bdyMaskCell``
above 0: seven rows that follow the driving model), and an outline round the whole mesh left that ring white inside it:
on 23 Dec 2026 13Z (Tennessee, 3 km) it was 26 % of the outlined ground, held echoes of 52 dBZ, and Birmingham and
Chattanooga lay in it, read as dry.
"""

from __future__ import annotations

from pathlib import Path

#: The words the map's time line carries beside the shading.
NOTE = "outside the line: no forecast"


def outline(mesh) -> list[list[tuple[float, float]]]:
    """The closed outlines of a limited-area mesh as rings of (latitude, longitude) in degrees, a hole one ring more;
    ``[]`` for a mesh with no edge (a globe) or one that cannot be read.

    An edge with a drawn cell on one side alone lies on the outline (the other ``cellsOnEdge`` entry is 0, or a cell of
    the boundary zone), and its two vertices are its ends; the edges are walked end to end."""

    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    try:
        with NETCDF, Dataset(str(mesh)) as grid:
            if "cellsOnEdge" not in grid.variables:
                return []
            sides = np.asarray(grid["cellsOnEdge"][:])
            if not (sides <= 0).any():
                return []
            drawn = np.ones(len(grid.dimensions["nCells"]) + 1, dtype=bool)
            if "bdyMaskCell" in grid.variables:
                drawn[1:] = np.asarray(grid["bdyMaskCell"][:]).reshape(-1) <= 0
                if not drawn[1:].any():
                    drawn[1:] = True
            drawn[0] = False
            shown = drawn[np.maximum(sides, 0)]
            open_edges = np.nonzero(shown[:, 0] != shown[:, 1])[0]
            ends = np.asarray(grid["verticesOnEdge"][:])[open_edges] - 1
            lat = np.degrees(np.asarray(grid["latVertex"][:], dtype=np.float64))
            lon = np.degrees(np.asarray(grid["lonVertex"][:], dtype=np.float64))
    except (OSError, KeyError, IndexError, ValueError):
        return []
    neighbours: dict[int, list[int]] = {}
    for a, b in ends.tolist():
        if a < 0 or b < 0:
            return []  # a mesh cut without its outer vertices: no outline can be closed
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    if any(len(near) != 2 for near in neighbours.values()):
        return []
    lon = (lon + 180.0) % 360.0 - 180.0
    rings, left = [], set(neighbours)
    while left:
        first = previous = min(left)
        here = neighbours[first][0]
        walk = [first]
        while here != first:
            walk.append(here)
            one, other = neighbours[here]
            previous, here = here, (other if one == previous else one)
        left.difference_update(walk)
        rings.append([(round(float(lat[v]), 5), round(float(lon[v]), 5)) for v in walk])
    return sorted((ring for ring in rings if len(ring) >= 3), key=len, reverse=True)


def same_cells(mesh, history) -> bool:
    """Whether a history frame's cells lie where the mesh's do: a moving region's later frames have moved off it."""

    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    try:
        with NETCDF, Dataset(str(mesh)) as grid, Dataset(str(history)) as frame:
            if "latCell" not in frame.variables or "lonCell" not in frame.variables:
                return True  # MPAS's own output stream: a fixed mesh, named beside it
            pairs = [(np.asarray(grid[name][:], np.float64).reshape(-1), np.asarray(frame[name][:], np.float64).reshape(-1))
                     for name in ("latCell", "lonCell")]
    except (OSError, KeyError, ValueError):
        return False
    return all(a.shape == b.shape and float(np.abs(np.sin(a - b)).max(initial=0.0)) < 1.0e-5 for a, b in pairs)


def overlay(mesh, histories=()) -> dict | None:
    """The overlay entry that shades the map outside a limited-area forecast, or None where the mesh has no edge, or
    where the run's cells moved off it."""

    if mesh is None or not Path(mesh).is_file():
        return None
    rings = outline(mesh)
    if not rings:
        return None
    frames = list(histories or ())
    if any(not same_cells(mesh, frame) for frame in {str(f): f for f in (*frames[:1], *frames[-1:])}.values()):
        return None
    return {"rings": rings, "outside": "#6b728066", "color": "#1f2937", "width": 2, "note": NOTE}
