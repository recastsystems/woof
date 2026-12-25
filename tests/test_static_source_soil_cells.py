"""HRRR's soil water stays on HRRR's soil types on every grid.

Defect these close (3.0.19): a domain on another spacing or map projection than
HRRR's own ran HRRR's soil moisture on SoilGrids' soil types, because the WPS
tiles HRRR's map was made from state no licence and no download stages them.
The types come from the soil block of NCEP's own HRRR file instead.
"""
from dataclasses import replace

import numpy as np
import pytest

from woof.static import external_source as es
from woof.static import rust_bridge
from woof.static.projection import projection_class

ROW = "hrrr-conus-v4"
STAGE = es.stage_required_static_sources  # tests/conftest.py replaces the module's.


def _grid(dx, nx=40, ny=30, *, truelat=38.5, lon=-97.5, lat=41.0, ref_lon=-93.0):
    return projection_class("lambert")(lat, ref_lon, truelat, truelat, lon, dx, dx, nx + 1, ny + 1)


def _texture(dominant, levels=16):
    out = np.zeros((levels, *dominant.shape))
    for level in range(levels):
        out[level][dominant == level + 1] = 1.0
    return out


def _baseline(grid, soil=6.0):
    shape = (grid.e_sn - 1, grid.e_we - 1)
    land = np.ones(shape)
    land[:4] = 0.0
    dominant = np.where(land > 0.5, soil, 14.0)
    return {"LANDMASK": land, "SCT_DOM": dominant.copy(), "SCB_DOM": dominant.copy(),
            "SOILCTOP": _texture(dominant), "SOILCBOT": _texture(dominant),
            "HGT_M": np.full(shape, 300.0)}


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A geography tree with the block, served by a source that is silt loam (4)
    with a lake in its columns 1000 to 1009."""
    asked = []
    monkeypatch.setattr(es, "resolve_soil_cells", lambda row, root: (tmp_path / "block", 0))

    def cells(path, offset, levels, ny, nx, x, y):
        asked.append((levels, ny, nx, x, y))
        i = np.floor(x + 0.5)
        top = np.where((i >= 1000) & (i < 1010), 14.0, 4.0)
        inside = (i >= 0) & (i < nx) & (y >= -0.5) & (y < ny - 0.5)
        bottom = np.where(top == 4.0, 8.0, top)
        block = np.concatenate([_texture(top), top[None], _texture(bottom), bottom[None]])
        return np.where(inside, block, np.nan).astype(np.float32)

    monkeypatch.setattr(rust_bridge, "source_cells", cells)
    return asked


def _build(monkeypatch, grid, fields, **table):
    from woof.static import build
    setting = es.parse_static_source({"source": ROW, **table}, source="t")
    monkeypatch.setattr(build, "_build_static_routed", lambda *a, **k: dict(fields))
    monkeypatch.setattr(build, "_with_off_grid_recipe", lambda selection, *a, **k: selection)
    report = {}
    selection = replace(build.GeogSelection.fallback("unused"), static_source=setting)
    return build.build_static(grid, "unused", selection=selection,
                              source_coverage_report=report), report


def test_the_packaged_block_is_the_files_soil_fields():
    row = es.static_source_row(ROW)
    cells = row.soil_cells
    assert [name for name, _ in cells.fields] == ["SOILCTOP", "SCT_DOM", "SOILCBOT", "SCB_DOM"]
    assert row.soil_cells_bytes == 34 * 1799 * 1059 * 4 == 259_099_176
    assert cells.offset + row.soil_cells_bytes <= row.bytes


@pytest.mark.parametrize("grid, table", [
    (_grid(2500.0, truelat=45.0, lon=-93.0), {"source_fields": ["recipe"]}),
    (_grid(1000.0), {}),
    (_grid(12000.0), {"source_fields": ["soil"]}),
])
def test_a_grid_the_file_does_not_describe_takes_its_soil(monkeypatch, staged, grid, table):
    before = _baseline(grid)
    after, report = _build(monkeypatch, grid, before, **table)
    (levels, ny, nx, x, y), = staged
    assert (levels, ny, nx) == (34, 1059, 1799)
    # The source position of a cell is its own ground.
    lat, lon = grid.latlon_mass()
    slat, slon = es.source_grid(es.static_source_row(ROW)).ij_to_latlon(x[5, 7] + 1, y[5, 7] + 1)
    assert abs(slat - lat[5, 7]) < 1e-3 and abs(slon - lon[5, 7]) < 1e-3
    i = np.floor(x + 0.5)
    source_land = ~((i >= 1000) & (i < 1010))
    land = before["LANDMASK"] > 0.5
    take = land & source_land
    assert take.any()
    assert (after["SCT_DOM"][take] == 4).all() and (after["SCB_DOM"][take] == 8).all()
    assert (after["SOILCTOP"][3][take] == 1).all() and (after["SOILCTOP"][5][take] == 0).all()
    # Water here or in the source keeps the build's own texture.
    for name in ("SCT_DOM", "SOILCTOP", "SCB_DOM", "SOILCBOT"):
        assert np.array_equal(after[name][..., ~take], before[name][..., ~take])
    assert np.array_equal(after["HGT_M"], before["HGT_M"])
    soil = report["static_source_soil"]
    assert soil["status"] == "APPLIED"
    assert soil["taken_cells"] == soil["changed_top_category"] == int(take.sum())


def test_cells_outside_the_source_keep_their_own_soil(monkeypatch, staged):
    grid = _grid(3000.0 * 4, lat=52.0, ref_lon=-60.0, truelat=45.0, lon=-60.0)
    before = _baseline(grid)
    after, report = _build(monkeypatch, grid, before, source_fields=["recipe"])
    assert report["static_source_soil"]["taken_cells"] == 0
    assert np.array_equal(after["SOILCTOP"], before["SOILCTOP"])


@pytest.mark.parametrize("table", [
    {"source_fields": ["recipe"], "geog_data_res": "modis_15s"},
    {"source_fields": ["drag"]},
])
def test_a_setting_with_its_own_soil_keeps_it(monkeypatch, staged, table):
    before = _baseline(_grid(1000.0))
    after, report = _build(monkeypatch, _grid(1000.0), before, **table)
    assert not staged and "static_source_soil" not in report
    assert np.array_equal(after["SCT_DOM"], before["SCT_DOM"])


def test_a_tree_without_the_block_says_so_and_builds(monkeypatch, tmp_path, capsys):
    grid = _grid(2500.0, truelat=45.0)
    before = _baseline(grid)
    monkeypatch.setenv(es.CACHE_ENV, str(tmp_path))
    after, report = _build(monkeypatch, grid, before, source_fields=["recipe"])
    assert np.array_equal(after["SCT_DOM"], before["SCT_DOM"])
    assert report["static_source_soil"]["status"] == "NOT_STAGED"
    assert "--static-source hrrr-conus-v4 --root unused --soil-only" in capsys.readouterr().out


def _raw(*spacings, cone=True):
    domains = [{"grid_id": 1, "parent_id": 0, "dx": spacings[0]}]
    for index, dx in enumerate(spacings[1:], start=2):
        domains.append({"grid_id": index, "parent_id": index - 1,
                        "parent_grid_ratio": int(spacings[index - 2] / dx)})
    truelat = 38.5 if cone else 45.0
    return {"projection": {"map_proj": "lambert", "truelat1": truelat, "truelat2": truelat,
                           "stand_lon": -97.5, "ref_lat": 41.0, "ref_lon": -93.0},
            "fetch": {"source": "hrrr"}, "domain": domains}


@pytest.mark.parametrize("raw, whole, soil", [
    (_raw(3000.0), True, False),
    (_raw(3000.0, 1000.0), True, True),
    (_raw(2500.0), False, True),
    (_raw(3000.0, cone=False), False, True),
])
def test_a_run_stages_only_the_part_it_reads(tmp_path, monkeypatch, raw, whole, soil):
    monkeypatch.delenv(es.CACHE_ENV, raising=False)
    assert bool(es.required_static_rows(raw)) is whole
    assert bool(es.required_soil_rows(raw)) is soil
    row, fetched = es.static_source_row(ROW), []

    def fetch(source_id, root, *, progress):
        fetched.append("whole")
        path = root / es.CACHE_SUBDIR / source_id / row.filename
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        return path

    monkeypatch.setattr(es, "verify_local_file", lambda path, row: None)
    STAGE(
        raw, tmp_path, progress=lambda line: None, fetch=fetch,
        fetch_soil=lambda *a, **k: fetched.append("soil") or tmp_path)
    # The whole file holds the block, so a run that reads it fetches once.
    assert fetched == (["whole"] if whole else ["soil"])


def test_a_machine_without_a_network_still_runs(tmp_path, monkeypatch):
    from woof.geog_assets import GeogFetchError
    monkeypatch.delenv(es.CACHE_ENV, raising=False)

    def refuse(*args, **kwargs):
        raise GeogFetchError("no route to host")

    said = []
    assert STAGE(
        _raw(2500.0), tmp_path, progress=said.append, fetch_soil=refuse) == []
    assert said[-1].startswith("warning:") and "no route to host" in said[-1]


def test_the_fine_default_keeps_the_sources_soil():
    """At 600 m and finer the default takes 100 m land cover and SoilGrids soil."""
    from woof.static import highres_production as hp
    carrier = hp.default_static_highres([3000.0, 333.0])
    grid = _grid(333.0)
    assert hp.grid_highres_config(carrier, grid).soil_source == "soilgrids"
    setting = es.parse_static_source({"source": ROW, "source_fields": ["recipe"]}, source="t")
    fine = hp.grid_highres_config(replace(carrier, static_source=setting), grid)
    assert (fine.fields, fine.soil_source) == ("auto", "wps-geog")


def test_the_block_is_read_and_held_to_its_pin(tmp_path, monkeypatch):
    import hashlib
    row = es.static_source_row(ROW)
    values = np.arange(2 * 3 * 4, dtype=">f4").reshape(2, 3, 4)
    data = values.tobytes()
    small = replace(row, grid=tuple(sorted({**row.grid_map, "e_we": 5, "e_sn": 4}.items())),
                    soil_cells=replace(row.soil_cells, fields=(("SOILCTOP", 1), ("SCT_DOM", 1)),
                                       sha256=hashlib.sha256(data).hexdigest()))
    monkeypatch.delenv(es.CACHE_ENV, raising=False)
    assert es.resolve_soil_cells(small, tmp_path) is None
    path = tmp_path / es.CACHE_SUBDIR / ROW / small.soil_cells.filename
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    assert es.resolve_soil_cells(small, tmp_path) == (path, 0)
    try:
        got = rust_bridge.source_cells(path, 0, 2, 3, 4, np.array([[1.4, 3.6]]), np.array([[0.6, 1.0]]))
    except rust_bridge.StaticBridgeError as error:
        if "cannot read a static source's soil types" not in str(error):
            raise
        pytest.skip("the installed static-fields library predates the soil reader")
    assert got.shape == (2, 1, 2) and got[:, 0, 0].tolist() == [5.0, 17.0]
    assert np.isnan(got[:, 0, 1]).all()
    path.write_bytes(data[:-4] + b"\0\0\0\0")
    with pytest.raises(es.StaticSourceError, match="soil categories"):
        es.resolve_soil_cells(small, tmp_path)
