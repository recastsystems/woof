"""The blend's classic route (parallel copy, cut-only reads and writes on threads) writes the netCDF4 route's bytes.

THE COST IT REMOVES (North America 3 km start, 13.4 M cells, 190 GB outside init, 30 Nov 2026): one-thread copy, a
Python dict over 80 million mesh rows, and every blended variable read and written whole on one thread; and the
hrrrv5 route cut the 190 GB start twice with the same arguments.  These tests hold the new route to the old one's
bytes on classic (CDF-5) inits, the vectorised element match to the dict's answer, and the second cut to a link.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import blend_start as blend

PARENT_CELLS, PARENT_EDGES, PARENT_VERTICES, LEVELS = 40, 90, 60, 5


def _geometry(rng):
    def unique_xyz(count):
        rows = rng.normal(size=(count, 3))
        return rows / np.linalg.norm(rows, axis=1)[:, None]

    parent = {"Cell": unique_xyz(PARENT_CELLS), "Edge": unique_xyz(PARENT_EDGES), "Vertex": unique_xyz(PARENT_VERTICES),
              "cellsOnEdge": rng.integers(0, PARENT_CELLS + 1, size=(PARENT_EDGES, 2)),
              "cellsOnVertex": rng.integers(0, PARENT_CELLS + 1, size=(PARENT_VERTICES, 3)),
              "bdyMaskCell": np.where(np.arange(PARENT_CELLS) < 3, 7, 0)}
    keep = {"Cell": np.sort(rng.choice(PARENT_CELLS, 25, replace=False)),
            "Edge": np.sort(rng.choice(PARENT_EDGES, 50, replace=False)),
            "Vertex": np.sort(rng.choice(PARENT_VERTICES, 33, replace=False))}
    cut = {kind: parent[kind][keep[kind]] for kind in ("Cell", "Edge", "Vertex")}
    cut["bdyMaskCell"] = np.where(np.arange(25) % 6 == 0, 1, 0)
    return parent, cut, keep


def _write_init(path, rng, cells, edges, vertices, *, zgrid, base=None, keep=None, extra=False, fmt="NETCDF3_64BIT_DATA"):
    with Dataset(str(path), "w", format=fmt) as f:
        f.createDimension("Time", None)
        for name, count in [("nCells", cells), ("nEdges", edges), ("nVertices", vertices), ("nVertLevels", LEVELS),
                            ("nVertLevelsP1", LEVELS + 1), ("StrLen", 64)]:
            f.createDimension(name, count)
        f.createVariable("xtime", "S1", ("Time", "StrLen"))[0, :] = np.array(list("2026-11-30_12:00:00".ljust(64)),
                                                                             dtype="S1")
        f.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = zgrid
        fields = {"theta": ("f4", ("Time", "nCells", "nVertLevels"), 300.0, 5.0),
                  "u": ("f4", ("Time", "nEdges", "nVertLevels"), 0.0, 10.0),
                  "vorticity_like": ("f8", ("Time", "nVertices", "nVertLevels"), 0.0, 1e-4),
                  "skintemp": ("f4", ("Time", "nCells"), 280.0, 3.0),
                  "landmask_f": ("f4", ("Time", "nCells"), 0.0, 0.0),
                  "same": ("f4", ("Time", "nCells"), 1.0, 0.0),
                  "w": ("f4", ("Time", "nCells", "nVertLevelsP1"), 0.0, 0.1)}
        sizes = {"nCells": cells, "nEdges": edges, "nVertices": vertices, "nVertLevels": LEVELS,
                 "nVertLevelsP1": LEVELS + 1, "Time": 1}
        for name, (kind, dims, mean, spread) in fields.items():
            shape = tuple(sizes[d] for d in dims)
            if base is None:
                values = mean + spread * rng.normal(size=shape)
                if name == "landmask_f":
                    values = rng.integers(1, 3, size=shape).astype(float)  # a flag held as a float
                if name == "theta":
                    values.reshape(-1)[::17] = -0.0 if spread else values.reshape(-1)[::17]
            else:
                element = [d for d in dims if d in blend.MESH_DIMS][0]
                axis = dims.index(element)
                values = np.take(base[name], keep[blend.MESH_DIMS[element]], axis=axis).astype(np.float64)
                if name not in ("same",):
                    values = values + (rng.normal(size=values.shape) if name != "landmask_f"
                                       else (rng.integers(0, 2, size=values.shape) * (3 - 2 * values)))
            f.createVariable(name, kind, dims)[:] = values
        f.createVariable("ivgtyp", "i4", ("nCells",))[:] = np.arange(cells)
        f.createVariable("cf1", "f4", ())[...] = 0.5  # a scalar, as MPAS inits carry (never blended)
        if extra:
            f.createVariable("only_inside", "f4", ("Time", "nCells"))[:] = 1.0


def _case(tmp_path, monkeypatch, seed=3):
    rng = np.random.default_rng(seed)
    parent, cut, keep = _geometry(rng)
    monkeypatch.setattr(blend, "_grid_geometry", lambda p: parent if Path(p).name == "grid" else cut)
    zgrid = np.cumsum(rng.uniform(100, 5000, size=(PARENT_CELLS, LEVELS + 1)), axis=1)
    outside = tmp_path / "outside.nc"
    _write_init(outside, rng, PARENT_CELLS, PARENT_EDGES, PARENT_VERTICES, zgrid=zgrid)
    with Dataset(str(outside)) as f:
        f.set_auto_maskandscale(False)
        base = {name: np.asarray(f[name][:], dtype=np.float64) for name in f.variables
                if f[name].dtype.kind == "f"}
    inside = tmp_path / "inside.nc"
    _write_init(inside, rng, 25, 50, 33, zgrid=zgrid[keep["Cell"]], base=base, keep=keep, extra=True)
    return outside, inside


@pytest.mark.parametrize("lid", [None, [3000.0, 9000.0]])
def test_classic_route_writes_the_netcdf4_routes_bytes(tmp_path, monkeypatch, lid):
    outside, inside = _case(tmp_path, monkeypatch)
    monkeypatch.setattr(blend, "BLEND_BLOCK_WORDS", 7)  # many blocks a variable, on several threads
    monkeypatch.setattr(blend, "COPY_PIECE_BYTES", 4096)  # the copy in pieces on threads
    kwargs = dict(taper_km=4000.0, parent_grid=Path("grid"), cut_grid=Path("cut"), lid_m=lid, workers=4)
    called = []
    real = blend._blend_classic
    monkeypatch.setattr(blend, "_blend_classic", lambda *a, **k: called.append(1) or real(*a, **k))
    reference = blend.blend_inits(outside, inside, tmp_path / "netcdf4.nc", route="netcdf4", **kwargs)
    assert not called
    result = blend.blend_inits(outside, inside, tmp_path / "classic.nc", **kwargs)
    assert called
    assert (tmp_path / "classic.nc").read_bytes() == (tmp_path / "netcdf4.nc").read_bytes()
    for key in ("fields_blended", "fields_switched_not_averaged", "fields_equal", "fields_only_inside", "cells",
                "edges_blended", "vertices_blended"):
        assert json.dumps(result[key], sort_keys=True) == json.dumps(reference[key], sort_keys=True), key
    assert "landmask_f" in result["fields_switched_not_averaged"] and "same" in result["fields_equal"]
    assert (tmp_path / "classic.nc").read_bytes() != outside.read_bytes()


def test_classic_route_refuses_a_non_finite_inside_field_as_the_netcdf4_route_does(tmp_path, monkeypatch):
    outside, inside = _case(tmp_path, monkeypatch, seed=5)
    with Dataset(str(inside), "r+") as f:
        f["u"][0, 3, 2] = np.nan
    kwargs = dict(taper_km=4000.0, parent_grid=Path("grid"), cut_grid=Path("cut"), workers=3)
    messages = []
    for route in ("netcdf4", "auto"):
        with pytest.raises(blend.BlendRefusal) as caught:
            blend.blend_inits(outside, inside, tmp_path / f"{route}.nc", route=route, **kwargs)
        messages.append(str(caught.value))
        assert not (tmp_path / f"{route}.nc").exists()
    assert messages[0] == messages[1] and "u is not finite" in messages[0]


def test_hdf5_inits_take_the_netcdf4_route(tmp_path):
    path = tmp_path / "h.nc"
    with Dataset(str(path), "w") as f:
        f.createDimension("nCells", 2)
    assert blend._classic_pair(path, path) is None


def test_parallel_copy_is_the_files_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(blend, "COPY_PIECE_BYTES", 1000)
    source = tmp_path / "s.bin"
    source.write_bytes(np.random.default_rng(1).integers(0, 256, size=10_337, dtype=np.uint8).tobytes())
    blend._copy_file(source, tmp_path / "t.bin", 4)
    assert (tmp_path / "t.bin").read_bytes() == source.read_bytes()


def _dict_index(small, large):
    where = {row.tobytes(): index for index, row in enumerate(large)}
    return np.fromiter((where.get(row.tobytes(), -1) for row in small), dtype=np.int64, count=len(small))


@pytest.mark.parametrize("collide", [False, True])
def test_element_index_is_the_dicts_answer(monkeypatch, collide):
    rng = np.random.default_rng(7)
    large = rng.normal(size=(500, 3))
    large[[10, 20, 30]] = large[5]  # a coordinate repeated: the dict keeps the last
    large[40] = [0.0, -0.0, 1.0]
    large[41] = [0.0, 0.0, 1.0]  # -0.0 and 0.0 are different bytes
    small = large[[5, 41, 40, 499, 0, 20, 7]].copy()
    if collide:
        monkeypatch.setattr(blend, "_coordinate_keys", lambda w: np.zeros(len(w), dtype=np.uint64))
    found = blend._element_index(small, large, "Cell")
    np.testing.assert_array_equal(found, _dict_index(small, large))
    assert found[0] == 30
    with pytest.raises(blend.BlendRefusal, match="1 cells of the inside init are not in"):
        blend._element_index(np.vstack([small, [[9.0, 9.0, 9.0]]]), large, "Cell")


def test_second_cut_of_the_same_parent_is_a_link(tmp_path):
    parent, first, second = tmp_path / "init.nc", tmp_path / "cut.static.nc", tmp_path / "cut.vertical.nc"
    parent.write_bytes(b"parent")
    first.write_bytes(b"the cut")
    second.write_bytes(b"stale")
    done = {"parent": str(parent), "out": str(first), "seconds": 9.0, "argv": ["x"], "receipt": {"a": 1}}
    row = blend.same_cut(done, parent, second)
    assert second.read_bytes() == b"the cut" and row["same_cut_as"] == str(first)
    assert row["receipt"] == {"a": 1} and row["out"] == str(second)
    other = tmp_path / "capsule.nc"
    other.write_bytes(b"parent")
    assert blend.same_cut(done, other, tmp_path / "x.nc") is None


def test_grid_geometry_reads_the_same_words_from_a_classic_grid(tmp_path):
    rng = np.random.default_rng(11)
    arrays = {}
    for fmt, name in (("NETCDF3_64BIT_DATA", "classic.nc"), ("NETCDF4", "hdf5.nc")):
        with Dataset(str(tmp_path / name), "w", format=fmt) as f:
            for dim, count in (("nCells", 7), ("nEdges", 9), ("nVertices", 5), ("TWO", 2), ("vertexDegree", 3)):
                f.createDimension(dim, count)
            for kind, dim in (("Cell", "nCells"), ("Edge", "nEdges"), ("Vertex", "nVertices")):
                for axis in "xyz":
                    key = f"{axis}{kind}"
                    arrays.setdefault(key, rng.normal(size=len(f.dimensions[dim])))
                    f.createVariable(key, "f8", (dim,))[:] = arrays[key]
            arrays.setdefault("cellsOnEdge", rng.integers(0, 8, size=(9, 2)))
            arrays.setdefault("cellsOnVertex", rng.integers(0, 8, size=(5, 3)))
            arrays.setdefault("bdyMaskCell", rng.integers(0, 8, size=7))
            f.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = arrays["cellsOnEdge"]
            f.createVariable("cellsOnVertex", "i4", ("nVertices", "vertexDegree"))[:] = arrays["cellsOnVertex"]
            f.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = arrays["bdyMaskCell"]
    classic, hdf5 = blend._grid_geometry(tmp_path / "classic.nc"), blend._grid_geometry(tmp_path / "hdf5.nc")
    assert sorted(classic) == sorted(hdf5)
    for key in classic:
        assert classic[key].dtype == hdf5[key].dtype and classic[key].shape == hdf5[key].shape, key
        np.testing.assert_array_equal(classic[key], hdf5[key])


def test_cell_weights_stop_the_search_at_the_taper_and_weigh_the_same(monkeypatch):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(4)
    xyz = rng.normal(size=(20000, 3))
    interior = (xyz[:, 2] / np.linalg.norm(xyz, axis=1)) > -0.2
    unit = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    for taper in (50.0, 400.0, 3000.0, 30000.0):
        chord, _ = cKDTree(unit[~interior]).query(unit[interior])
        expect = np.zeros(len(xyz))
        expect[interior] = blend.smoothstep(2.0 * blend.EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
                                            / taper)
        got = blend.cell_weights(xyz, interior, taper)
        assert got.tobytes() == expect.tobytes(), taper
        assert 0 < np.sum((got > 0) & (got < 1))


@pytest.mark.parametrize("cached", [None, "ab" * 32])
def test_the_cull_door_passes_a_cached_parent_digest(tmp_path, monkeypatch, cached):
    from woof.hex import cull_door, file_digest

    engine = tmp_path / "rw_mpas_mesh"
    engine.write_text("#!/bin/sh\nif [ \"$1\" = --help ]; then echo '--cull-parent-sha256 HEX'; exit 0; fi\n"
                      f"echo \"$@\" > {tmp_path / 'argv.txt'}\nexit 0\n")
    engine.chmod(0o755)
    parent = tmp_path / "init.nc"
    parent.write_bytes(b"x")
    monkeypatch.setattr(file_digest, "lookup", lambda path: cached)
    cull_door.cull_one(engine, parent, tmp_path / "region.json", tmp_path / "cut.nc")
    argv = (tmp_path / "argv.txt").read_text().split()
    if cached:
        assert argv[argv.index("--cull-parent-sha256") + 1] == cached
    else:
        assert "--cull-parent-sha256" not in argv
