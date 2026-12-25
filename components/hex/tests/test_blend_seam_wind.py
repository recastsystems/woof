"""The wind of a blended start blows no air together in the seam that neither half blows together."""
import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import blend_start as blend

RADIUS = 6371229.0


def globe(count=2500):
    """A Voronoi mesh of the whole earth: cells, edges with their two cells and two corners, lengths, areas."""
    from scipy.spatial import SphericalVoronoi

    n = np.arange(count) + 0.5
    z, turn = 1 - 2 * n / count, np.pi * (1 + 5 ** 0.5) * n
    cells = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], axis=1)
    mesh = SphericalVoronoi(cells)
    mesh.sort_vertices_of_regions()
    sides: dict[tuple[int, int], list[int]] = {}
    for cell, ring in enumerate(mesh.regions):
        for one, two in zip(ring, ring[1:] + ring[:1]):
            sides.setdefault((min(one, two), max(one, two)), []).append(cell)
    corners, pairs = np.array(list(sides)), np.array(list(sides.values()))
    arc = lambda p, q: RADIUS * 2 * np.arcsin(np.linalg.norm(p - q, axis=1) / 2)  # noqa: E731
    middle = cells[pairs[:, 0]] + cells[pairs[:, 1]]
    middle /= np.linalg.norm(middle, axis=1)[:, None]
    # The sign that makes a flow along a stream function free of divergence: corner 2 less corner 1, seen from the pair.
    side = np.sign(np.einsum("ij,ij->i", np.cross(middle, cells[pairs[:, 1]] - cells[pairs[:, 0]]),
                             mesh.vertices[corners[:, 1]] - mesh.vertices[corners[:, 0]]))
    return {"cells": cells, "middle": middle, "corner": mesh.vertices, "corners": corners, "pairs": pairs, "side": side,
            "dv": arc(mesh.vertices[corners[:, 0]], mesh.vertices[corners[:, 1]]),
            "dc": arc(cells[pairs[:, 0]], cells[pairs[:, 1]]), "area": mesh.calculate_areas() * RADIUS ** 2}


LEVELS = 6


def start(path, mesh, axis, speed, cells=None, edges=None):
    """A start with one air mass everywhere and a turning wind about ``axis``: no column gains or loses air."""
    n, m = len(mesh["cells"]), len(mesh["pairs"])
    cells, edges = np.arange(n) if cells is None else cells, np.arange(m) if edges is None else edges
    stream = -speed * RADIUS * mesh["corner"] @ (np.asarray(axis, float) / np.linalg.norm(axis))
    u = (mesh["side"] * (stream[mesh["corners"][:, 1]] - stream[mesh["corners"][:, 0]]) / mesh["dv"])[edges]
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        for name, size in (("Time", None), ("nCells", len(cells)), ("nEdges", len(edges)), ("nVertLevels", LEVELS),
                           ("nVertLevelsP1", LEVELS + 1)):
            d.createDimension(name, size)
        for axis_name, column in zip("xyz", range(3)):
            d.createVariable(f"{axis_name}Cell", "f8", ("nCells",))[:] = mesh["cells"][cells, column] * RADIUS
        for name, values in (("dvEdge", mesh["dv"][edges]), ("dcEdge", mesh["dc"][edges])):
            d.createVariable(name, "f8", ("nEdges",))[:] = values
        d.createVariable("areaCell", "f8", ("nCells",))[:] = mesh["area"][cells]
        d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = np.linspace(0, 24000, LEVELS + 1)
        for name, value in (("rho", 1.0), ("qv", 0.0)):
            d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = np.full((len(cells), LEVELS), value)
        d.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[0] = np.repeat(u[:, None], LEVELS, axis=1)
    return path


@pytest.fixture(scope="module")
def mesh():
    return globe()


@pytest.mark.parametrize("lid", [None, (15000.0, 20000.0)])
def test_the_blend_blows_no_air_together_in_the_seam(tmp_path, mesh, lid):
    # THE BREAKAGE (HRRR inside GEFS, 2026-12-23 06Z): 18 hPa an hour of false inflow over 100 km, and from it a pressure
    # wave of 1.3 hPa in the seam after 10 minutes and 1.0 hPa in the fine area after 15.
    distance = np.degrees(np.arccos(np.clip(mesh["cells"] @ [0.0, 0.6, 0.8], -1, 1)))
    weight = blend.smoothstep(np.clip((60.0 - distance) / 25.0, 0.0, 1.0))
    a, b = mesh["pairs"].T
    cut_cells = np.flatnonzero(distance < 75.0)
    cut_edges = np.flatnonzero(np.isin(a, cut_cells) & np.isin(b, cut_cells))
    outside = start(tmp_path / "outside.nc", mesh, (0.0, 0.0, 1.0), 20.0)
    inside = start(tmp_path / "inside.nc", mesh, (1.0, 0.3, 0.5), 30.0, cut_cells, cut_edges)
    target = start(tmp_path / "target.nc", mesh, (0.0, 0.0, 1.0), 20.0)
    level = blend.lid_factor(np.broadcast_to(np.linspace(2000, 22000, LEVELS), (1, LEVELS)), lid)
    edge_weight = (0.5 * (weight[a] + weight[b]))[:, None] * level
    with Dataset(outside) as one, Dataset(inside) as two, Dataset(target, "r+") as out:
        mixed = np.asarray(one["u"][0], dtype=float)
        mixed[cut_edges] += edge_weight[cut_edges] * (np.asarray(two["u"][0], dtype=float) - mixed[cut_edges])
        out["u"][0] = mixed

    def inflow(values):
        flow = values.sum(axis=1) * mesh["dv"]
        return (np.bincount(b, flow, len(weight)) - np.bincount(a, flow, len(weight))) / mesh["area"]

    result = blend.still_the_seam(outside, inside, target, cell_index=cut_cells, edge_index=cut_edges, weight=weight,
                                  cells_on_edge=mesh["pairs"], lid_m=lid)
    with Dataset(target) as out:
        after = np.asarray(out["u"][0], dtype=float)
    before = inflow(mixed.astype("f4").astype(float))
    seam = (weight > 0) & (weight < 1)
    size = lambda flow: np.sqrt(np.mean(flow[seam] ** 2))  # noqa: E731
    assert size(before) > 20 * size(inflow(np.asarray(Dataset(outside)["u"][0], dtype=float)))
    assert size(inflow(after)) < 0.02 * size(before)
    assert result["applied"] and result["left_hpa_per_hour"] < 0.02 * result["added_hpa_per_hour"]
    # A cell without weight keeps the outside's wind to the bit, and air over the lid is not moved.
    untouched = (weight[a] == 0) | (weight[b] == 0)
    assert np.array_equal(after[untouched], mixed.astype("f4")[untouched])
    if lid:
        assert np.array_equal(after[:, -1], mixed.astype("f4")[:, -1])
    # The change stays under what the two winds differ by (here up to 50 m/s; 4 m/s between real analyses).
    with Dataset(outside) as one, Dataset(inside) as two:
        apart = np.abs(np.asarray(two["u"][0], dtype=float) - np.asarray(one["u"][0], dtype=float)[cut_edges]).max()
    assert np.abs(after - mixed).max() < apart
    # THE BREAKAGE (the same start): the change ended at the blend's outer rim in a step of up to 1.9 m/s, a ring of false
    # turning.  Air led round one corner now meets a part of the largest change at most, not the whole of it.
    lengths = mesh["side"] * (after - mixed.astype("f4"))[:, 0] * mesh["dc"]
    round_corner = (np.bincount(mesh["corners"][:, 1], lengths, len(mesh["corner"]))
                    - np.bincount(mesh["corners"][:, 0], lengths, len(mesh["corner"])))
    assert np.abs(round_corner).max() < 0.6 * np.abs(lengths).max()


def test_two_halves_that_blow_alike_are_left_alone(tmp_path, mesh):
    weight = np.clip(mesh["cells"][:, 2] * 3.0, 0.0, 1.0)
    paths = [start(tmp_path / f"{name}.nc", mesh, (0.0, 0.0, 1.0), 20.0) for name in ("outside", "inside", "target")]
    everything = np.arange(len(weight)), np.arange(len(mesh["pairs"]))
    blend.still_the_seam(*paths, cell_index=everything[0], edge_index=everything[1], weight=weight,
                         cells_on_edge=mesh["pairs"])
    with Dataset(paths[0]) as one, Dataset(paths[2]) as out:
        assert np.allclose(one["u"][:], out["u"][:], rtol=0, atol=1e-5)
