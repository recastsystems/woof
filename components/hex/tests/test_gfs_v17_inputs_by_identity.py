"""The gfs_v17 start's inputs: the drag statistics are chosen by the mesh they record, and WOOF_OFFLINE=1 is honoured.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 audit, 2 Dec 2026): the start took the newest ``hex-<mesh>-native*`` statistics
file by modification time, so the same init and mesh ran on another file's statistics after only a sibling's time stamp
changed; the column drag took the first ``*.ugwp_oro_data.nc`` in the grid's folder by name, an unrelated grid's
included; and with ``WOOF_OFFLINE=1`` and no ozone records on disk the start opened the network before any check.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import arwen_gfs_drag, gfs_v17_start, ugwp_oro  # noqa: E402
from woof.hex.kim_gwd_static import mesh_digest  # noqa: E402

CELLS = 6


def _grid(path: Path, shift: float) -> Path:
    """A tiny MPAS-like grid: the four topology fields the mesh identity reads."""
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as out:
        out.createDimension("nCells", CELLS)
        out.createDimension("maxEdges", 3)
        out.createVariable("latCell", "f8", ("nCells",))[:] = np.linspace(-0.5, 0.5, CELLS) + shift
        out.createVariable("lonCell", "f8", ("nCells",))[:] = np.linspace(0.0, 3.0, CELLS)
        out.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = np.full(CELLS, 3)
        out.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = (
            (np.arange(CELLS)[:, None] + np.arange(1, 4)[None, :]) % CELLS + 1)
    return path


def _statistics(path: Path, *, mesh: str | None, value: float, cells: int = CELLS, names=ugwp_oro.FIELDS) -> Path:
    """A statistics file recording ``mesh``; with ``mesh=None`` one that records no identity (built before
    identities were recorded, or published by RRFS)."""
    fields = np.full((len(names), cells), value, dtype=np.float32)
    if mesh is not None:
        ugwp_oro.write(path, fields, provenance={"schema": ugwp_oro.SCHEMA, "method": ugwp_oro.METHOD,
                                                 "grid": "case.grid.nc", "mesh_sha256": mesh})
    else:
        with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as out:
            out.createDimension("nCells", cells)
            for k, name in enumerate(ugwp_oro.ORDER):
                out.createVariable(name, "f4", ("nCells",))[:] = fields[k]
    return path


@pytest.fixture
def folder(tmp_path):
    """The case's grid alone in its folder, and the identity of another grid with the same cell count."""
    grid = _grid(tmp_path / "case.grid.nc", 0.0)
    (tmp_path / "elsewhere").mkdir()
    other = _grid(tmp_path / "elsewhere" / "other.grid.nc", 0.25)
    return grid, mesh_digest(grid), mesh_digest(other)


def _start_choice(grid: Path) -> Path:
    with patch("woof.hex.ugwp_oro.cell_maximum_for", side_effect=lambda g, oro: oro), \
            patch("woof.hex.ugwp_oro.ensure", side_effect=AssertionError("built though a file records this mesh")):
        return gfs_v17_start.orography_files(grid)[0]


def test_identities_differ_and_are_recorded_by_the_builder(folder):
    _grid_path, mine, other = folder
    assert mine != other and len(mine) == 64 and ugwp_oro.mesh_identity(_grid_path) == mine
    assert '"mesh_sha256": mesh_identity(grid)' in Path(ugwp_oro.__file__).read_text(encoding="utf-8")


def test_sibling_time_stamps_never_change_the_start_choice(folder):
    grid, mine, other = folder
    right = _statistics(grid.with_name("hex-case-native-A.ugwp_oro_data.nc"), mesh=mine, value=1.0)
    wrong = _statistics(grid.with_name("hex-case-native-B.ugwp_oro_data.nc"), mesh=other, value=2.0)
    for newest in (right, wrong):
        os.utime(right, (10, 10))
        os.utime(wrong, (10, 10))
        os.utime(newest, (20, 20))
        assert _start_choice(grid) == right
        assert arwen_gfs_drag._gsl_statistics_path(grid) == right


def test_an_unrelated_grids_statistics_in_the_folder_are_never_taken(folder):
    grid, _mine, other = folder
    _statistics(grid.with_name("unrelated.ugwp_oro_data.nc"), mesh=other, value=3.0)
    built = []
    with patch("woof.hex.ugwp_oro.ensure", side_effect=lambda g, out, *a, **k: built.append(Path(out))):
        chosen = arwen_gfs_drag._gsl_statistics_path(grid)
    assert chosen == ugwp_oro.default_path(grid, "case") and built == [chosen]


def test_the_meshs_own_name_holding_another_mesh_is_refused_by_name(folder):
    grid, _mine, other = folder
    bad = _statistics(grid.with_name("case.ugwp_oro_data.nc"), mesh=other, value=4.0)
    for choose in (_start_choice, arwen_gfs_drag._gsl_statistics_path):
        with pytest.raises(ugwp_oro.UgwpOroError) as refused:
            choose(grid)
        assert str(bad) in str(refused.value) and other[:16] in str(refused.value)


def test_a_wrong_cell_count_at_the_meshs_own_name_is_refused(folder):
    grid, mine, _other = folder
    bad = _statistics(grid.with_name("hex-case-native.ugwp_oro_data.nc"), mesh=None, value=5.0, cells=CELLS + 1)
    with pytest.raises(ugwp_oro.UgwpOroError, match="nCells 7, the mesh has 6") as refused:
        _start_choice(grid)
    assert str(bad) in str(refused.value)


def test_two_other_names_recording_the_mesh_are_ambiguous(folder):
    grid, mine, _other = folder
    _statistics(grid.with_name("hex-case-native-A.ugwp_oro_data.nc"), mesh=mine, value=1.0)
    _statistics(grid.with_name("hex-case-native-B.ugwp_oro_data.nc"), mesh=mine, value=2.0)
    with pytest.raises(ugwp_oro.UgwpOroError, match="ambiguous"):
        _start_choice(grid)


def test_a_file_with_no_recorded_identity_counts_only_at_the_meshs_own_name(folder):
    grid, _mine, _other = folder
    legacy = _statistics(grid.with_name("case.ugwp_oro_data.nc"), mesh=None, value=6.0)
    _statistics(grid.with_name("hex-case-native-old.ugwp_oro_data.nc"), mesh=None, value=7.0)
    assert _start_choice(grid) == legacy
    legacy.unlink()
    built = []
    with patch("woof.hex.ugwp_oro.cell_maximum_for", side_effect=lambda g, oro: oro), \
            patch("woof.hex.ugwp_oro.ensure", side_effect=lambda g, out, *a, **k: built.append(Path(out))):
        assert gfs_v17_start.orography_files(grid)[0] == ugwp_oro.default_path(grid, "case")
    assert built == [ugwp_oro.default_path(grid, "case")]


def test_offline_with_no_ozone_records_stops_before_any_connection(tmp_path):
    out = tmp_path / "gfs.t00z.pgrb2.0p25.f000.o3mr.grib2"
    sources = {"pgrb_url": "https://example.invalid/analysis", "pgrb_index_url": "https://example.invalid/index"}
    with patch.dict(os.environ, {"WOOF_OFFLINE": "1"}), \
            patch("urllib.request.urlopen", side_effect=AssertionError("network opened")) as opened:
        with pytest.raises(FileNotFoundError) as stopped:
            gfs_v17_start.fetch_o3mr(sources, out)
    assert opened.call_count == 0
    message = str(stopped.value)
    assert str(out) in message and "WOOF_OFFLINE=1" in message and "O3MR" in message


def test_offline_with_the_ozone_records_on_disk_reads_them(tmp_path):
    out = tmp_path / "o3mr.grib2"
    out.write_bytes(b"GRIB")
    with patch.dict(os.environ, {"WOOF_OFFLINE": "1"}), \
            patch("urllib.request.urlopen", side_effect=AssertionError("network opened")):
        assert gfs_v17_start.fetch_o3mr({}, out) == out


def test_online_still_fetches_the_ozone_records(tmp_path):
    out = tmp_path / "o3mr.grib2"
    index = "1:0:d=2024052100:O3MR:10 mb:anl:\n2:40:d=2024052100:TMP:10 mb:anl:\n"

    class Answer:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

    def answer(request, timeout=None):
        return Answer(index.encode() if isinstance(request, str) else b"x" * 40)

    env = {k: v for k, v in os.environ.items() if k != "WOOF_OFFLINE"}
    with patch.dict(os.environ, env, clear=True), patch("urllib.request.urlopen", side_effect=answer) as opened:
        assert gfs_v17_start.fetch_o3mr({"pgrb_url": "https://example.invalid/analysis",
                                        "pgrb_index_url": "https://example.invalid/index"}, out) == out
    assert opened.call_count == 2 and out.read_bytes() == b"x" * 40


def test_the_global_doors_vertical_variants_count_when_equal_and_are_refused_when_they_differ(folder):
    grid, _mine, _other = folder
    first = _statistics(grid.with_name("hex-case-native-v0123456789ab.ugwp_oro_data.nc"), mesh=None, value=8.0)
    second = _statistics(grid.with_name("hex-case-native-vba9876543210.ugwp_oro_data.nc"), mesh=None, value=8.0)
    for newest in (first, second):
        os.utime(first, (10, 10))
        os.utime(second, (10, 10))
        os.utime(newest, (20, 20))
        assert _start_choice(grid) == first
    second.unlink()
    _statistics(second, mesh=None, value=9.0)
    with pytest.raises(ugwp_oro.UgwpOroError, match="differ"):
        _start_choice(grid)


def test_the_start_reads_the_file_its_forecast_reads(folder, monkeypatch):
    grid, _mine, _other = folder
    door = _statistics(grid.with_name("hex-case-native-v0123456789ab.ugwp_oro_data.nc"), mesh=None, value=10.0)
    _statistics(grid.with_name("hex-case-native.ugwp_oro_data.nc"), mesh=None, value=11.0)
    with patch("woof.hex.ugwp_oro.cell_maximum_for", side_effect=lambda g, oro: oro):
        assert gfs_v17_start.orography_files(grid, "hex-case-native-v0123456789ab")[0] == door
    from woof.hex import init_physics
    seen = {}
    monkeypatch.setattr(gfs_v17_start, "prepare_gfs_v17_init", lambda *a, **k: seen.update(k) or (a[1], {}))
    init_physics.prepare_forecast_init(grid, grid.with_name("x.nc"), {"suite": "gfs_v17"}, None, "hex-case-native")
    assert seen.get("mesh") == "hex-case-native"


def _older_method(path: Path, mesh: str) -> Path:
    """A file method 1 made: large-scale statistics with every mountain wider than 20 km taken out."""
    ugwp_oro.write(path, np.full((len(ugwp_oro.ORDER), CELLS), 42.0, dtype=np.float32),
                   provenance={"schema": ugwp_oro.SCHEMA, "method": "hex-ugwp-oro/1", "grid": "case.grid.nc",
                               "mesh_sha256": mesh})
    return path


def test_statistics_an_older_method_made_are_made_anew(folder):
    """THE BREAKAGE THIS PREVENTS (2026-12-21): a mesh folder kept from an earlier release held method 1 statistics,
    a third of the mountains on a 120 km globe, and the corrected release would have gone on reading them."""
    grid, mine, _other = folder
    old = _older_method(grid.with_name("case.ugwp_oro_data.nc"), mine)
    assert ugwp_oro.superseded(old) and ugwp_oro.statistics_for(grid, ("case",)) is None

    def made(grid_, out, *, builder, receipt=None):
        assert not Path(out).exists()
        _statistics(Path(out), mesh=mine, value=135.0)
        return {"source": "built"}

    with patch("woof.hex.prep_store.ugwp_oro", side_effect=lambda g, geog, out, **k: made(g, out, **k)):
        assert ugwp_oro.ensure(grid, old, grid.parent)["source"] == "built"
    assert not ugwp_oro.superseded(old) and ugwp_oro.statistics_for(grid, ("case",)) == old
    assert ugwp_oro.ensure(grid, old)["source"] == "present"
    assert sorted(p.name for p in grid.parent.glob("*ugwp*")) == [old.name]


def test_an_older_file_stays_when_a_new_one_cannot_be_made(folder):
    grid, mine, _other = folder
    old = _older_method(grid.with_name("case.ugwp_oro_data.nc"), mine)
    held = old.read_bytes()
    with patch("woof.hex.prep_store.ugwp_oro", side_effect=ugwp_oro.UgwpOroError("no terrain")):
        with pytest.raises(ugwp_oro.UgwpOroError, match="no terrain"):
            ugwp_oro.ensure(grid, old, grid.parent)
    assert old.read_bytes() == held


def test_the_blocking_height_is_the_cells_own_terrain(folder):
    """THE BREAKAGE THIS PREVENTS (2026-12-21): the drag's elvmax came from the KIM drag's statistics, whose box is
    twice the cell each way: over the mountains of a 120 km globe 1902 m above the surface for 1454 m."""
    grid, mine, _other = folder
    own = _statistics(grid.with_name("case.ugwp_oro_data.nc"), mesh=mine, value=1.0)
    with patch("woof.hex.kim_gwd_static.ensure", side_effect=AssertionError("the KIM drag's box is not this drag's")):
        assert gfs_v17_start.orography_files(grid) == [own]
        _oro, elvmax, where = arwen_gfs_drag._mesh_statistics(grid)
        assert np.all(elvmax == 1.0) and where["elvmax"] == str(own)


def test_a_published_file_gets_the_meshs_own_cell_maximum_beside_it(folder):
    grid, mine, _other = folder
    published = _statistics(grid.with_name("case.ugwp_oro_data.nc"), mesh=None, value=1.0)
    beside = grid.with_name("case.cell_terrain.nc")

    def build(g, out, *a, **k):
        _statistics(Path(out), mesh=mine, value=9.0)

    with patch("woof.hex.ugwp_oro.ensure", side_effect=build):
        assert gfs_v17_start.orography_files(grid) == [published, beside]
