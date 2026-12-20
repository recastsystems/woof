"""Static fields taken from a published static file (woof.static.external_source).

The packaged table parses and its rows are complete; a configuration's
``[static] source`` rides on the static carrier and through a sealed echo;
the crop is computed from grid identity and refuses a grid that is not a
sub-window; the overlay takes exactly the file's values (cut in Rust) for
the fields the build produced, renames the drag fields, recomputes TMN,
and refuses another land-use legend.  A configuration that names no
source never builds a selection that carries one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.static import external_source as es


def test_packaged_table_rows_are_complete():
    rows = es.static_source_rows()
    row = rows["hrrr-conus-v4"]
    assert row.format == "wps-geo_em"
    assert row.bytes == 1112724420
    assert row.sha256.startswith("a785b53f")
    served = row.served()
    # The drag rename: the large-scale set takes the LS names, the small-
    # scale set keeps its own; nothing maps onto the WPS gwd_opt=1 names.
    assert served["VARLS"] == "VAR" and served["CONLS"] == "CON"
    assert served["OL4LS"] == "OL4" and served["VARSS"] == "VARSS"
    assert "VAR" not in served and "CON" not in served
    from woof.static.orographic import GSL_LS_FIELDS, GSL_SS_FIELDS
    assert set(GSL_LS_FIELDS + GSL_SS_FIELDS) <= set(served)
    for name in ("LANDUSEF", "LU_INDEX", "LANDMASK", "SCT_DOM", "SCB_DOM",
                 "SOILCTOP", "SOILCBOT", "HGT_M", "SLOPECAT", "GREENFRAC", "LAI12M",
                 "LAKE_DEPTH"):
        assert name in served
    assert row.grid_map["e_we"] == 1800 and row.grid_map["e_sn"] == 1060


#: An NCO production-tree URL under a versioned package folder
#: (``.../nwprod/hrrr.v4.1.21/...``).  NCO deletes the folder when the
#: package version moves on.
_NCO_VERSION_FOLDER = re.compile(r"/nwprod/(?:[^/]+/)*[A-Za-z0-9_-]+\.v\d+(?:\.\d+)+/")


def test_every_row_has_a_source_outside_an_nco_version_folder():
    """The breakage: row hrrr-conus-v4 had only NCO's hrrr.v4.1.21 folder
    (the v4.1.19 one already returned 404), and since 2.8.6 every HRRR go
    route and native chain stages that row, so a rotated folder would make
    every HRRR run on a fresh install refuse.  Each row keeps at least one
    URL that a version bump at the publisher cannot delete."""
    assert _NCO_VERSION_FOLDER.search(
        "https://www.nco.ncep.noaa.gov/pmb/codes/nwprod/hrrr.v4.1.21/fix/conus/hrrr_geo_em.d01.nc")
    for row in es.static_source_rows().values():
        durable = [url for url in (row.url, *row.mirrors) if not _NCO_VERSION_FOLDER.search(url)]
        assert durable, f"{row.id}: every source is an NCO version folder: {(row.url, *row.mirrors)}"
    row = es.static_source_row("hrrr-conus-v4")
    # The geography mirror does not carry this file (its soil categories are
    # HRRR's BNU-based texture, whose source states no licence; checked
    # 2026-12-18), so the release asset is its one durable copy.
    assert row.url == (
        "https://www.nco.ncep.noaa.gov/pmb/codes/nwprod/hrrr.v4.1.21/fix/conus/hrrr_geo_em.d01.nc")
    assert row.mirrors == (
        "https://github.com/recastsystems/arwen/releases/download/v2.8.7/"
        "hrrr-conus-v4-hrrr_geo_em.d01.nc",)


def test_fetch_takes_the_release_mirror_when_the_nco_folder_is_gone(tmp_path, monkeypatch):
    """The packaged row's own URLs, network stubbed: NCO answers 404 (the
    rotated folder), the fetch walks on to the release mirror, and the
    mirror's bytes are installed only after they verify against the pin."""
    from dataclasses import replace
    from io import BytesIO
    from urllib.error import HTTPError
    from woof import fetch_guard
    data = b"stand-in for the pinned geo_em bytes\n" * 64
    packaged = es.static_source_row("hrrr-conus-v4")
    row = replace(packaged, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(es, "static_source_row", lambda source_id: row)
    monkeypatch.setenv(fetch_guard.LOCK_ROOT_ENV, str(tmp_path / "locks"))
    attempted = []

    class Response(BytesIO):
        status = 200
        headers = {}

    def open_url(request):
        attempted.append(request.full_url)
        if request.full_url == packaged.url:
            raise HTTPError(request.full_url, 404, "Not Found", {}, None)
        return Response(data)

    lines = []
    final = es.fetch_static_source("hrrr-conus-v4", tmp_path / "geog",
                                    progress=lines.append, urlopen_fn=open_url)
    assert attempted == [packaged.url, packaged.mirrors[0]]
    assert final == tmp_path / "geog" / "static_sources" / "hrrr-conus-v4" / "hrrr_geo_em.d01.nc"
    assert final.read_bytes() == data
    es.verify_local_file(final, row)

    # Other bytes from the mirror are refused, naming both URLs.
    final.unlink()
    attempted.clear()
    row = replace(row, sha256="0" * 64)
    from woof import geog_assets
    with pytest.raises(geog_assets.GeogFetchError, match=f"could not be fetched from any of its {1 + len(row.mirrors)} URL"):
        es.fetch_static_source("hrrr-conus-v4", tmp_path / "geog",
                               progress=lines.append, urlopen_fn=open_url)
    assert attempted == [packaged.url, *packaged.mirrors]
    assert not final.exists()


def test_setting_groups_and_refusals():
    every = es.parse_static_source({"source": "hrrr-conus-v4"}, source="t")
    assert every.groups == ("all",)
    soil = es.parse_static_source(
        {"source": "hrrr-conus-v4", "source_fields": ["soil"]}, source="t")
    assert set(soil.engine_names()) == set(es.FIELD_GROUPS["soil"])
    land = es.parse_static_source(
        {"source": "hrrr-conus-v4", "source_fields": ["landuse", "drag"]},
        source="t")
    assert "LANDMASK" in land.engine_names() and "VARSS" in land.engine_names()
    assert "SCT_DOM" not in land.engine_names()
    assert es.parse_static_source({}, source="t") is None
    for bad, words in (
            ({"source": "no-such-row"}, "no static source"),
            ({"source": "hrrr-conus-v4", "source_fields": ["soils"]}, "unknown group"),
            ({"source": "hrrr-conus-v4", "source_fields": ["all", "soil"]}, "not both"),
            ({"source_fields": ["soil"]}, "without a source")):
        with pytest.raises(es.StaticSourceError, match=words):
            es.parse_static_source(bad, source="t")
    with pytest.raises(es.StaticSourceError, match="table now pins"):
        es.StaticSourceSetting(id="hrrr-conus-v4", sha256="0" * 64)
    echo = every.echo()
    for groups in (["bad-group"], [], ["all", "soil"], [42]):
        with pytest.raises(es.StaticSourceError, match="groups"):
            es.setting_from_echo({**echo, "fields": groups}, source="mutated seal")


def test_static_table_carrier_echo_and_seal(tmp_path):
    from woof.static.highres_production import (
        parse_sealed_static_highres, parse_static_table, resolve_static_highres,
        static_highres_identity)
    carrier = parse_static_table({"source": "hrrr-conus-v4"}, source="t",
                                 base_dir=tmp_path)
    assert carrier.enabled is False
    assert carrier.static_source.id == "hrrr-conus-v4"
    echo = static_highres_identity(carrier)
    assert echo["static_source"] == {
        "id": "hrrr-conus-v4", "sha256": es.static_source_row("hrrr-conus-v4").sha256,
        "fields": ["all"]}
    sealed = parse_sealed_static_highres(echo, source="t", base_dir=tmp_path)
    assert sealed.static_source == carrier.static_source
    # A whole configuration: the source rides; a 3 km root takes no
    # high-resolution default beside it.
    raw = {"static": {"source": "hrrr-conus-v4", "source_fields": ["soil"]},
           "domain": [{"dx": 3000.0}]}
    resolved = resolve_static_highres(raw, source="t", base_dir=tmp_path)
    assert resolved.static_source.groups == ("soil",)
    with pytest.raises(ValueError, match="does not have a key or table"):
        parse_static_table({"sauce": "x"}, source="t", base_dir=tmp_path)
    with pytest.raises(ValueError, match="declares nothing"):
        parse_static_table({}, source="t", base_dir=tmp_path)
    # Without a source nothing changes: no key in the echo.
    plain = parse_static_table({"highres": {"enabled": False,
                                            "cache_root": str(tmp_path)}},
                               source="t", base_dir=tmp_path)
    assert "static_source" not in static_highres_identity(plain)


def test_carrier_reaches_the_selection_only_when_named(tmp_path):
    from woof.static.build import GeogSelection
    from woof.static.highres_production import parse_static_table
    from woof.static.terrain_smoothing import selection_carrier
    wps = tmp_path / "namelist.wps"
    wps.write_text("&share\n max_dom = 1,\n/\n&geogrid\n geog_data_res = 'default',\n/\n")
    plain = GeogSelection.from_case_data(
        SimpleNamespace(wps_namelist=wps, geog_root=tmp_path), 1)
    assert plain.static_source is None
    assert plain == GeogSelection.fallback(tmp_path)
    carrier = parse_static_table({"source": "hrrr-conus-v4"}, source="t",
                                 base_dir=tmp_path)
    assert selection_carrier(carrier) is carrier
    named = GeogSelection.from_case_data(
        SimpleNamespace(wps_namelist=wps, geog_root=tmp_path,
                        static_highres=carrier), 1)
    assert named.static_source is carrier.static_source


def test_root_seam_requires_attestation(tmp_path):
    from woof.static.highres_production import parse_static_table
    carrier = parse_static_table({"source": "hrrr-conus-v4"}, source="t",
                                 base_dir=tmp_path)
    with pytest.raises(es.StaticSourceError, match="static-source root seam"):
        es.require_root_static_source(carrier, 1, None)
    es.require_root_static_source(
        carrier, 1, {"baseline": {"static_source": es.static_source_receipt(carrier)}})
    es.require_root_static_source(None, 1, None)


# ---------------------------------------------------------------------------
# A small synthetic geo_em and its own table row.
# ---------------------------------------------------------------------------

SRC = dict(map_proj="lambert", ref_lat=38.5, ref_lon=-97.5, truelat1=38.5,
           truelat2=38.5, stand_lon=-97.5, dx=3000.0, dy=3000.0,
           e_we=41, e_sn=31)
LEGEND = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "NUM_LAND_CAT": 21,
          "ISWATER": 17, "ISLAKE": 21, "ISICE": 15, "ISURBAN": 13,
          "ISOILWATER": 14}


def _lambert(e_we, e_sn, dx=3000.0, ref_lat=38.5, ref_lon=-97.5,
             truelat1=38.5, truelat2=38.5, stand_lon=-97.5):
    from woof.static.projection import projection_class
    return projection_class("lambert")(ref_lat, ref_lon, truelat1, truelat2,
                                       stand_lon, dx, dx, e_we, e_sn)


def _source_values():
    ny, nx = SRC["e_sn"] - 1, SRC["e_we"] - 1
    j, i = np.mgrid[0:ny, 0:nx].astype(np.float32)
    return {
        "LANDMASK": ((i + j) % 3 != 0).astype(np.float32),
        "LU_INDEX": (1 + (i * 7 + j) % 21).astype(np.float32),
        "LANDUSEF": np.stack([(i + k) / 100.0 for k in range(21)]).astype(np.float32),
        "SCT_DOM": (1 + (i + 2 * j) % 16).astype(np.float32),
        "SCB_DOM": (1 + (i + 3 * j) % 16).astype(np.float32),
        "SOILCTOP": np.stack([(j + k) / 50.0 for k in range(16)]).astype(np.float32),
        "SOILCBOT": np.stack([(i + k) / 50.0 for k in range(16)]).astype(np.float32),
        "HGT_M": (100.0 * i + j).astype(np.float32),
        "SLOPECAT": (1 + (i + j) % 9).astype(np.float32),
        "GREENFRAC": np.stack([(i + k) / 100.0 for k in range(12)]).astype(np.float32),
        "LAI12M": np.stack([(j + k) / 10.0 for k in range(12)]).astype(np.float32),
        "ALBEDO12M": np.stack([10.0 + (i + k) / 10.0 for k in range(12)]).astype(np.float32),
        "SNOALB": (20.0 + i).astype(np.float32),
        # A WPS land-only field: a 0 fill over water, as HRRR's file holds.
        "SOILTEMP": np.where((i + j) % 3 != 0, 280.0 + i / 10.0, 0.0).astype(np.float32),
        "LAKE_DEPTH": (2.0 + j).astype(np.float32),
        "VAR": (i * j).astype(np.float32),
        "VARSS": (i * j).astype(np.float32),
    }


def _write_geo_em(path: Path, values) -> None:
    from woof.io.nc_writer_bridge import ClassicSchema
    ny, nx = SRC["e_sn"] - 1, SRC["e_we"] - 1
    lat, lon = _lambert(SRC["e_we"], SRC["e_sn"]).latlon_mass()
    schema = ClassicSchema()
    t = schema.def_dim("Time", 1)
    sn = schema.def_dim("south_north", ny)
    we = schema.def_dim("west_east", nx)
    cat = schema.def_dim("land_cat", 21)
    soil = schema.def_dim("soil_cat", 16)
    month = schema.def_dim("month", 12)
    for key, value in {**LEGEND, "WEST-EAST_GRID_DIMENSION": SRC["e_we"],
                       "SOUTH-NORTH_GRID_DIMENSION": SRC["e_sn"]}.items():
        schema.put_global_attr(key, value, "i4" if isinstance(value, int) else None)
    for key, value in (("DX", 3000.0), ("DY", 3000.0), ("TRUELAT1", 38.5),
                       ("TRUELAT2", 38.5), ("STAND_LON", -97.5),
                       ("CEN_LAT", float(np.nextafter(np.float32(38.5),
                                                     np.float32(39.0)))),
                       ("CEN_LON", -97.5)):
        schema.put_global_attr(key, value, "f4")
    ids = {"XLAT_M": schema.def_var("XLAT_M", "f4", (t, sn, we)),
           "XLONG_M": schema.def_var("XLONG_M", "f4", (t, sn, we))}
    for name, array in values.items():
        dims = (t, {21: cat, 16: soil, 12: month}[array.shape[0]], sn, we) \
            if array.ndim == 3 else (t, sn, we)
        ids[name] = schema.def_var(name, "f4", dims)
    with schema.create(path) as writer:
        writer.write_var(ids["XLAT_M"], np.asarray(lat, np.float32)[None])
        writer.write_var(ids["XLONG_M"], np.asarray(lon, np.float32)[None])
        for name, array in values.items():
            writer.write_var(ids[name], np.ascontiguousarray(array[None]))


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    pytest.importorskip("woof.io.nc_writer_bridge")
    from woof.io import nc_writer_bridge
    if nc_writer_bridge.unavailable_reason() is not None:
        pytest.skip(nc_writer_bridge.unavailable_reason())
    from woof.netcdf_bridge import find_netcdf_bin
    if find_netcdf_bin() is None:
        pytest.skip("rw_netcdf is not built")
    values = _source_values()
    folder = tmp_path / "geog" / "static_sources" / "test-src"
    folder.mkdir(parents=True)
    path = folder / "geo_em.test.nc"
    _write_geo_em(path, values)
    data = path.read_bytes()
    grid_rows = "\n".join(f"{k} = {json.dumps(v)}" for k, v in SRC.items())
    legend_rows = "\n".join(f"{k} = {json.dumps(v)}" for k, v in LEGEND.items())
    table = tmp_path / "table.toml"
    table.write_text(f"""schema = "gpuwm-static-sources-v1"
[[source]]
id = "test-src"
describes = "synthetic"
format = "wps-geo_em"
filename = "geo_em.test.nc"
url = "https://example.invalid/geo_em.test.nc"
mirrors = []
sha256 = "{hashlib.sha256(data).hexdigest()}"
bytes = {len(data)}
fields = {json.dumps(list(values))}
[source.grid]
{grid_rows}
[source.attrs]
{legend_rows}
[source.rename]
VAR = "VARLS"
""", encoding="utf-8")
    monkeypatch.setattr(es, "TABLE_PATH", table)
    es._load_table.cache_clear()
    yield SimpleNamespace(values=values, geog=tmp_path / "geog", path=path)
    es._load_table.cache_clear()


def _base_fields(ny, nx):
    return {"LANDMASK": np.zeros((ny, nx)), "LU_INDEX": np.ones((ny, nx)),
            "LANDUSEF": np.zeros((21, ny, nx)), "SCT_DOM": np.ones((ny, nx)),
            "SOILCTOP": np.zeros((16, ny, nx)), "HGT_M": np.zeros((ny, nx)),
            "SOILTEMP": np.full((ny, nx), 270.0), "TMN": np.full((ny, nx), 270.0)}


def test_crop_window_is_computed_from_identity(synthetic):
    row = es.static_source_row("test-src")
    assert es.crop_window(row, _lambert(21, 11)) == (10, 10)
    assert es.crop_window(row, _lambert(21, 11, dx=1000.0)) is None
    with pytest.raises(es.StaticSourceError, match="off the source's mass points"):
        es.crop_window(row, _lambert(22, 11))
    with pytest.raises(es.StaticSourceError, match="leaves the source"):
        es.crop_window(row, _lambert(61, 11))


def test_overlay_groups_and_legend(synthetic):
    grid = _lambert(21, 11)
    base = _base_fields(10, 20)
    soil = es.StaticSourceSetting(id="test-src", groups=("soil",))
    fields = es.overlay_static_source(dict(base), grid, synthetic.geog, soil,
                                      landuse_attrs=LEGEND)
    assert np.array_equal(fields["LANDMASK"], base["LANDMASK"])
    assert np.array_equal(fields["HGT_M"], base["HGT_M"])
    assert not np.array_equal(fields["SCT_DOM"], base["SCT_DOM"])
    every = es.StaticSourceSetting(id="test-src")
    with pytest.raises(es.StaticSourceError, match="land-use legend"):
        es.overlay_static_source(dict(base), grid, synthetic.geog, every,
                                 landuse_attrs={**LEGEND, "ISLAKE": 28})


def test_missing_and_altered_file_are_refused(synthetic, tmp_path):
    row = es.static_source_row("test-src")
    with pytest.raises(FileNotFoundError, match="fetch-geog --static-source test-src"):
        es.resolve_local_file(row, tmp_path / "elsewhere")
    data = bytearray(synthetic.path.read_bytes())
    data[-1] ^= 1
    synthetic.path.write_bytes(bytes(data))
    with pytest.raises(es.StaticSourceError, match="sha256"):
        es.resolve_local_file(row, synthetic.geog)


def test_integrity_refuses_mutation_with_same_size_and_timestamp(synthetic):
    row = es.static_source_row("test-src")
    es.verify_local_file(synthetic.path, row)
    stat = synthetic.path.stat()
    # A stale stamp from an older reader must not attest different bytes.
    stamp = synthetic.path.with_name(synthetic.path.name + ".verified.json")
    stamp.write_text(json.dumps({"sha256": row.sha256, "bytes": stat.st_size,
                                 "mtime_ns": stat.st_mtime_ns}), encoding="utf-8")
    data = bytearray(synthetic.path.read_bytes())
    data[-1] ^= 1
    synthetic.path.write_bytes(bytes(data))
    os.utime(synthetic.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert synthetic.path.stat().st_size == stat.st_size
    assert synthetic.path.stat().st_mtime_ns == stat.st_mtime_ns
    with pytest.raises(es.StaticSourceError, match="sha256"):
        es.verify_local_file(synthetic.path, row)


def test_terrain_survey_reads_the_same_source_as_full_statics(synthetic):
    from woof.static.build import GeogSelection, build_terrain
    grid = _lambert(21, 11)
    setting = es.StaticSourceSetting(id="test-src")
    selection = GeogSelection.fallback(synthetic.geog)
    from dataclasses import replace
    selection = replace(selection, static_source=setting)
    terrain = build_terrain(grid, synthetic.geog, selection=selection)
    fields = es.overlay_static_source(
        _base_fields(10, 20), grid, synthetic.geog, setting,
        requested=("SLOPECAT",), landuse_attrs=LEGEND)
    assert np.array_equal(terrain, fields["HGT_M"])
    assert np.array_equal(terrain, synthetic.values["HGT_M"][10:20, 10:30])


def test_complete_source_build_reads_its_full_inventory(synthetic, monkeypatch):
    from dataclasses import replace
    from woof.static import build
    grid = _lambert(21, 11)
    selection = replace(build.GeogSelection.fallback(synthetic.geog),
                        static_source=es.StaticSourceSetting(id="test-src"))
    def refuse_baseline(*args, **kwargs):
        raise AssertionError("a complete static source must not build WPS fields")
    monkeypatch.setattr(build, "_build_static_routed", refuse_baseline)
    monkeypatch.setattr(build.GeogSelection, "landuse_global_attrs",
                        lambda self: LEGEND)
    report = {}
    fields = build.build_static(grid, synthetic.geog, selection=selection,
                                source_coverage_report=report)
    for name, file_name in selection.static_source.row.served().items():
        assert fields[name].dtype == np.float64
        assert np.array_equal(fields[name],
                              synthetic.values[file_name][..., 10:20, 10:30]), name
    land = fields["LANDMASK"] > 0.5
    tmn = np.where(land, fields["SOILTEMP"] - 0.0065 * fields["HGT_M"],
                   fields["SOILTEMP"])
    assert np.array_equal(fields["TMN"], tmn)
    assert report["static_source"]["window"] == {"i0": 10, "j0": 10, "ni": 20, "nj": 10}
    assert report["static_source"]["fields"]["VARLS"] == "VAR"
    assert report["static_source"]["status"] == "APPLIED"
    assert report["static_source"]["sha256"] == selection.static_source.sha256


@pytest.mark.parametrize("group", ["drag", "lake_depth", "terrain"])
def test_selected_optional_group_survives_inactive_physics_and_prepared_cache(
        synthetic, monkeypatch, tmp_path, group):
    from dataclasses import replace
    from woof.static import build
    from woof.native_wrf_contract import (
        load_native_static_cache, native_static_export_fields,
        verify_native_static_receipt, write_native_geometry_receipt,
        write_native_static_cache)
    from test_native_wrf_contract import _complete_native_static
    grid = _lambert(21, 11)
    setting = es.StaticSourceSetting(id="test-src", groups=(group,))
    selection = replace(build.GeogSelection.fallback(synthetic.geog),
                        static_source=setting)
    assert selection.orographic == () and not selection.lake_depth
    baseline = _complete_native_static(grid)
    monkeypatch.setattr(build, "_build_static_routed", lambda *a, **k: dict(baseline))
    monkeypatch.setattr(build.GeogSelection, "landuse_global_attrs",
                        lambda self: LEGEND)
    evidence = {}
    fields = build.build_static(grid, synthetic.geog, selection=selection,
                                source_coverage_report=evidence)
    wanted = set(setting.engine_names())
    assert set(evidence["static_source"]["fields"]) == wanted
    for name in wanted:
        file_name = setting.row.served()[name]
        np.testing.assert_array_equal(fields[name],
            synthetic.values[file_name][..., 10:20, 10:30])
    for name in set(baseline) - wanted - {"TMN"}:
        assert fields[name].tobytes() == baseline[name].tobytes()
    cache = tmp_path / "prepared-static.npz"
    cfg = SimpleNamespace(nx=20, ny=10, nz=2, dx=3000.0, dy=3000.0)
    write_native_static_cache(cache, native_static_export_fields(fields, grid))
    receipt = tmp_path / "geometry-receipt.json"
    write_native_geometry_receipt(receipt, grid, cfg, cache)
    verify_native_static_receipt(receipt, cache, grid, cfg)
    loaded = load_native_static_cache(cache, grid, cfg.ny, cfg.nx)
    for name in wanted:
        assert loaded[name].tobytes() == fields[name].tobytes()


def test_fetch_tries_pinned_mirror_after_wrong_origin_bytes(synthetic, tmp_path, monkeypatch):
    from dataclasses import replace
    from io import BytesIO
    from woof import fetch_guard
    row = replace(es.static_source_row("test-src"),
                  mirrors=("https://example.invalid/mirror.nc",))
    monkeypatch.setattr(es, "static_source_row", lambda source_id: row)
    monkeypatch.setenv(fetch_guard.LOCK_ROOT_ENV, str(tmp_path / "locks"))
    data = synthetic.path.read_bytes()
    wrong = bytearray(data)
    wrong[-1] ^= 1
    attempted = []

    class Response(BytesIO):
        status = 200
        headers = {}

    def open_url(request):
        attempted.append(request.full_url)
        return Response(bytes(wrong) if request.full_url == row.url else data)

    root = tmp_path / "downloaded"
    final = es.fetch_static_source("test-src", root, progress=lambda message: None,
                                    urlopen_fn=open_url)
    assert attempted == [row.url, row.mirrors[0]]
    assert final.read_bytes() == data
    es.verify_local_file(final, row)


def _declare_sampling(synthetic, masked=()):
    row = es.static_source_row("test-src")
    nearest = {"LANDMASK", "LU_INDEX", "SCT_DOM", "SCB_DOM", "SLOPECAT"}
    if masked:
        text = es.TABLE_PATH.read_text(encoding="utf-8")
        es.TABLE_PATH.write_text(text.replace(
            "[source.grid]", 'sampling_mask = "LANDMASK"\n[source.grid]', 1), encoding="utf-8")
    with es.TABLE_PATH.open("a", encoding="utf-8") as stream:
        stream.write("\n[source.field_sampling]\n")
        for name in row.fields:
            method = ("nearest" if name in nearest
                      else "bilinear-masked" if name in masked else "bilinear")
            stream.write(f'{name} = "{method}"\n')
    es._load_table.cache_clear()


def test_fractional_policy_keeps_strict_crop_and_samples_in_rust(synthetic):
    _declare_sampling(synthetic)
    row = es.static_source_row("test-src")
    # Quarter-cell origins keep categorical sampling away from a tie.
    center_lat, center_lon = es.source_grid(row).ij_to_latlon(20.25, 15.25)
    grid = _lambert(22, 12, ref_lat=float(center_lat), ref_lon=float(center_lon))
    with pytest.raises(es.StaticSourceError, match="off the source's mass points"):
        es.crop_window(row, grid)
    i0, j0 = es.sampling_window(row, grid)
    assert i0 == pytest.approx(9.25, abs=1e-10)
    assert j0 == pytest.approx(9.25, abs=1e-10)
    fields = es.overlay_static_source(_base_fields(11, 21), grid, synthetic.geog,
        es.StaticSourceSetting(id="test-src"), requested=("SLOPECAT",),
        landuse_attrs=LEGEND, report=(report := {}))
    for name in ("LANDMASK", "LU_INDEX", "SCT_DOM", "SLOPECAT"):
        np.testing.assert_array_equal(fields[name], synthetic.values[name][9:20, 9:30])
    expected = 100.0 * (9.25 + np.arange(21))[None, :] + (9.25 + np.arange(11))[:, None]
    np.testing.assert_allclose(fields["HGT_M"], expected, rtol=0, atol=1e-7)
    evidence = report["static_source"]
    assert evidence["sampling"]["mode"] == "fractional-same-spacing"
    assert evidence["sampling"]["methods"]["HGT_M"] == "bilinear"
    assert evidence["sampling"]["methods"]["SCT_DOM"] == "nearest"
    assert es.sampling_window(row, _lambert(21, 11, dx=1000.)) is None
    with pytest.raises(es.StaticSourceError, match="leaves the source"):
        es.sampling_window(row, _lambert(62, 12))


def test_masked_policy_keeps_coast_land_cells_off_the_water_fill(synthetic):
    """The breakage (2026-10-22): HRRR's SOILTEMP is 0 K over water, and
    sampled plain bilinear on a grid offset from HRRR's it pulled every
    land cell beside a lake or coast toward 0 K (TMN 180-238 K)."""
    land_only = ("SOILTEMP", "GREENFRAC", "LAI12M", "ALBEDO12M", "SNOALB")
    _declare_sampling(synthetic, masked=land_only)
    row = es.static_source_row("test-src")
    assert row.sampling_mask == "LANDMASK"
    center_lat, center_lon = es.source_grid(row).ij_to_latlon(20.25, 15.25)
    grid = _lambert(22, 12, ref_lat=float(center_lat), ref_lon=float(center_lon))
    fields = es.overlay_static_source(_base_fields(11, 21), grid, synthetic.geog,
        es.StaticSourceSetting(id="test-src"), requested=land_only, landuse_attrs=LEGEND,
        report=(report := {}))
    land = fields["LANDMASK"] == 1.0
    assert land.any() and (~land).any()
    # Independent reference: each point averages the source points of its
    # nearest point's class, with bilinear weights (origin 9.25, 9.25).
    mask = synthetic.values["LANDMASK"].astype(bool)
    src = synthetic.values["SOILTEMP"].astype(np.float64)
    expected = np.empty((11, 21))
    for j in range(11):
        for i in range(21):
            xx, yy = 9 + i, 9 + j
            own = mask[yy, xx]
            num = den = 0.0
            for cx, cy, w in ((xx, yy, .5625), (xx + 1, yy, .1875),
                              (xx, yy + 1, .1875), (xx + 1, yy + 1, .0625)):
                if mask[cy, cx] == own:
                    num += w * src[cy, cx]
                    den += w
            expected[j, i] = num / den
    np.testing.assert_allclose(fields["SOILTEMP"], expected, rtol=0, atol=1e-9)
    assert fields["SOILTEMP"][land].min() >= 280.0
    assert (fields["SOILTEMP"][~land] == 0.0).all()
    assert fields["TMN"][land].min() > 250.0
    # Plain bilinear over the same window is the defect this prevents.
    from woof.netcdf_bridge import Dataset
    plain = Dataset(synthetic.path).variables["SOILTEMP"].read_sample_window(
        i0=9.25, ni=21, j0=9.25, nj=11, method="bilinear")[0]
    assert plain[land].min() < 250.0
    evidence = report["static_source"]["sampling"]
    assert evidence["mask"] == "LANDMASK"
    assert {evidence["methods"][name] for name in land_only} == {"bilinear-masked"}
    assert evidence["methods"]["HGT_M"] == "bilinear"
    # The table refuses a masked field without its mask field.
    entry = {"id": "x", "describes": "x", "format": "wps-geo_em", "filename": "x",
             "url": "x", "mirrors": [], "sha256": "0" * 64, "bytes": 1,
             "grid": dict(SRC), "attrs": {}, "fields": ["LANDMASK", "SOILTEMP"],
             "field_sampling": {"LANDMASK": "nearest", "SOILTEMP": "bilinear-masked"}}
    with pytest.raises(es.StaticSourceError, match="sampling_mask"):
        es._row_from_table(entry, where="t")
    assert es._row_from_table({**entry, "sampling_mask": "LANDMASK"},
                              where="t").sampling_mask == "LANDMASK"


def test_native_sample_integer_origin_has_exact_crop_bytes(synthetic):
    from woof.netcdf_bridge import Dataset
    variable = Dataset(synthetic.path).variables["HGT_M"]
    exact = variable.read_window(i0=10, ni=20, j0=10, nj=10)
    for method in ("nearest", "bilinear"):
        sampled = variable.read_sample_window(i0=10., ni=20, j0=10., nj=10, method=method)
        assert sampled.tobytes() == exact.tobytes()
    fractional = variable.read_sample_window(i0=9.5, ni=21, j0=9.5, nj=11, method="bilinear")
    expected = 100.0 * (9.5 + np.arange(21))[None, :] + (9.5 + np.arange(11))[:, None]
    np.testing.assert_array_equal(fractional[0], expected)


def test_fractional_source_registration_mutation_is_refused(synthetic, monkeypatch):
    _declare_sampling(synthetic)
    from woof.netcdf_bridge import Variable
    original = Variable.read_window
    def shifted_coordinates(self, **window):
        if self.name == "XLONG_M":
            return original(self, **window) + 0.03
        return original(self, **window)
    monkeypatch.setattr(Variable, "read_window", shifted_coordinates)
    with pytest.raises(es.StaticSourceError, match="latitudes and longitudes"):
        es.overlay_static_source(_base_fields(11, 21), _lambert(22, 12), synthetic.geog,
            es.StaticSourceSetting(id="test-src"), landuse_attrs=LEGEND)


# ---------------------------------------------------------------------------
# The off-grid recipe: a named source on a grid it does not describe.
# The breakage it prevents (2026-10-05): 1 km HRRR-physics runs built WPS's
# default STATSGO soil texture under HRRR's BNU-made soil moisture and scored
# cold and moist against stations.
# ---------------------------------------------------------------------------

_RECIPE_DIRS = ("bnu_soiltype_top", "bnu_soiltype_bot", "lai_modis_30s")


def _hrrr_selection(root, **kwargs):
    from dataclasses import replace
    from woof.static.build import GeogSelection
    setting = es.parse_static_source({"source": "hrrr-conus-v4", **kwargs},
                                     source="t")
    return replace(GeogSelection.fallback(root), static_source=setting)


def _capture_baseline(monkeypatch):
    from woof.static import build
    seen = []

    def capture(grid, geog_root, halo=build.HALO, *, selection=None,
                source_coverage_report=None):
        seen.append(selection)
        return {}
    monkeypatch.setattr(build, "_build_static_routed", capture)
    return seen


def test_packaged_hrrr_row_names_its_off_grid_recipe():
    row = es.static_source_row("hrrr-conus-v4")
    assert row.off_grid_geog_data_res == "bnu_soil_30s+modis_lai"
    every = es.parse_static_source({"source": "hrrr-conus-v4"}, source="t")
    one_km = _lambert(1801, 1401, dx=1000.0)
    assert es.off_grid_tokens(every, one_km) == "bnu_soil_30s+modis_lai"
    # The file's own grid is overlaid as before: no recipe.
    assert es.off_grid_tokens(every, _lambert(1800, 1060)) is None
    # A setting that takes no soil from the source asked for none of it.
    drag = es.parse_static_source(
        {"source": "hrrr-conus-v4", "source_fields": ["drag"]}, source="t")
    assert es.off_grid_tokens(drag, one_km) is None
    assert es.off_grid_tokens(None, one_km) is None


def test_off_grid_row_tokens_are_validated(tmp_path, monkeypatch):
    row = es.static_source_row("hrrr-conus-v4")
    base = {"id": "x", "describes": "x", "format": "wps-geo_em",
            "filename": "x.nc", "url": "https://example.invalid/x.nc",
            "mirrors": [], "sha256": "0" * 64, "bytes": 1,
            "grid": row.grid_map, "attrs": row.attrs_map, "fields": ["HGT_M"]}
    assert es._row_from_table(base, where="t").off_grid_geog_data_res == ""
    with pytest.raises(es.StaticSourceError, match="off_grid_geog_data_res"):
        es._row_from_table({**base, "off_grid_geog_data_res": "bnu_soil_30s+nope"},
                           where="t")
    with pytest.raises(es.StaticSourceError, match="off_grid_geog_data_res"):
        es._row_from_table({**base, "off_grid_geog_data_res": 3}, where="t")


def test_off_grid_build_takes_the_sources_datasets(tmp_path, monkeypatch):
    from woof.static import build
    for name in _RECIPE_DIRS:
        (tmp_path / name).mkdir()
        (tmp_path / name / "index").write_text("type = categorical\n")
    seen = _capture_baseline(monkeypatch)
    report = {}
    build.build_static(_lambert(31, 21, dx=1000.0), tmp_path,
                       selection=_hrrr_selection(tmp_path),
                       source_coverage_report=report)
    (selection,) = seen
    assert selection.soil_top == "bnu_soiltype_top"
    assert selection.soil_bottom == "bnu_soiltype_bot"
    assert selection.lai == "lai_modis_30s"
    # Everything the recipe does not name stays on WPS's default.
    default = build.GeogSelection.fallback(tmp_path)
    for field in ("terrain", "landuse", "greenfrac", "albedo", "snow_albedo",
                  "soil_temperature"):
        assert getattr(selection, field) == getattr(default, field), field
    assert selection.resolution_tokens == ("bnu_soil_30s", "modis_lai")
    recipe = report["static_source_recipe"]
    assert recipe["status"] == "OFF_GRID_RECIPE" and recipe["id"] == "hrrr-conus-v4"
    assert recipe["fields"] == {"lai": "lai_modis_30s",
                                "soil_bottom": "bnu_soiltype_bot",
                                "soil_top": "bnu_soiltype_top"}
    # The source-grid receipt key is untouched: no overlay ran.
    assert "static_source" not in report


def test_off_grid_recipe_keeps_a_namelists_own_datasets(tmp_path, monkeypatch):
    from dataclasses import replace
    from woof.static import build
    seen = _capture_baseline(monkeypatch)
    chosen = replace(build.GeogSelection.from_tokens(tmp_path, "30s"),
                     static_source=_hrrr_selection(tmp_path).static_source)
    report = {}
    build.build_static(_lambert(31, 21, dx=1000.0), tmp_path,
                       selection=chosen, source_coverage_report=report)
    assert seen == [chosen]
    assert "static_source_recipe" not in report
    # No source named: the default inventory, exactly as before.
    seen.clear()
    plain = build.GeogSelection.fallback(tmp_path)
    build.build_static(_lambert(31, 21, dx=1000.0), tmp_path, selection=plain)
    assert seen == [plain]


def test_off_grid_recipe_refuses_unstaged_datasets_with_the_fetch(tmp_path,
                                                                  monkeypatch, capsys):
    """The leaf area is refused with its fetch.  The soil pair is not: no one
    states its licence, so a tree without it builds on the default texture.
    Breakage it prevents (3.0.16 cut, 2026-12-15): a 1 km nest of a default
    HRRR start stopped for data woof may not ship."""
    from woof.static import build
    seen = _capture_baseline(monkeypatch)
    (tmp_path / "bnu_soiltype_top").mkdir()
    (tmp_path / "bnu_soiltype_top" / "index").write_text("type = categorical\n")
    with pytest.raises(FileNotFoundError) as caught:
        build.build_static(_lambert(31, 21, dx=1000.0), tmp_path,
                           selection=_hrrr_selection(tmp_path))
    text = str(caught.value)
    assert "woof fetch-geog --datasets lai_modis_30s" in text
    assert "--source ncar" in text
    (tmp_path / "lai_modis_30s").mkdir()
    (tmp_path / "lai_modis_30s" / "index").write_text("type = continuous\n")
    report = {}
    capsys.readouterr()
    build.build_static(_lambert(31, 21, dx=1000.0), tmp_path,
                       selection=_hrrr_selection(tmp_path), source_coverage_report=report)
    (selection,), default = seen, build.GeogSelection.fallback(tmp_path)
    assert (selection.soil_top, selection.soil_bottom) == (default.soil_top, default.soil_bottom)
    assert selection.lai == "lai_modis_30s"
    recipe = report["static_source_recipe"]
    assert recipe["status"] == "OFF_GRID_RECIPE" and recipe["geog_data_res"] == "modis_lai"
    assert recipe["fields"] == {"lai": "lai_modis_30s"}
    assert recipe["missing"] == ["bnu_soiltype_bot"]
    said = capsys.readouterr()
    assert said.out.count("woof fetch-geog --datasets bnu_soiltype_bot --root") == 1
    assert "licence is not stated" in said.out
    # The line that names an opted-in licence does not speak for data not read.
    assert "bnu_soiltype" not in said.err


# ---------------------------------------------------------------------------
# The off-cone recipe: a DEFAULTED source on another map cone.
# The breakage it prevents (2026-12-15): every domain on a cone of its own
# (woof domain --point or --polygon with an HRRR source) ran HRRR's analysed
# soil moisture on SoilGrids texture, whose category differs from HRRR's on
# 58% of the land of a 2.5 km Midwest domain.
# ---------------------------------------------------------------------------

def test_off_cone_recipe_takes_no_field_and_binds_no_cone():
    row = es.static_source_row("hrrr-conus-v4")
    assert row.off_cone_geog_data_res == "bnu_soil_30s"
    setting = es.parse_static_source(
        {"source": "hrrr-conus-v4", "source_fields": ["recipe"]}, source="t")
    assert setting.recipe_only and setting.engine_names() == ()
    assert es.served_names(setting) == frozenset()
    # The file's own spacing on another cone: a setting that takes fields
    # refuses the grid by name, the recipe does not read the file at all.
    off_cone = _lambert(31, 21, truelat1=30.0, truelat2=60.0, stand_lon=-91.0)
    every = es.parse_static_source({"source": "hrrr-conus-v4"}, source="t")
    with pytest.raises(es.StaticSourceError, match="projection differs"):
        es.source_window(every, off_cone)
    assert es.source_window(setting, off_cone) is None
    assert es.off_grid_tokens(setting, off_cone) == "bnu_soil_30s"
    # A sealed identity records it and reads it back.
    assert es.setting_from_echo(setting.echo(), source="t") == setting
    # A root whose receipt attests no source (a bundle from before) passes.
    carrier = type("Carrier", (), {"static_source": setting})()
    es.require_root_static_source(carrier, 1, {}, grid=off_cone)
    with pytest.raises(es.StaticSourceError, match="use it alone"):
        es.parse_static_source({"source": "hrrr-conus-v4",
                                "source_fields": ["recipe", "soil"]}, source="t")


def test_off_cone_row_tokens_are_validated():
    row = es.static_source_row("hrrr-conus-v4")
    base = {"id": "x", "describes": "x", "format": "wps-geo_em",
            "filename": "x.nc", "url": "https://example.invalid/x.nc",
            "mirrors": [], "sha256": "0" * 64, "bytes": 1,
            "grid": row.grid_map, "attrs": row.attrs_map, "fields": ["HGT_M"]}
    assert es._row_from_table(base, where="t").off_cone_geog_data_res == ""
    with pytest.raises(es.StaticSourceError, match="off_cone_geog_data_res"):
        es._row_from_table({**base, "off_cone_geog_data_res": "nope"}, where="t")


def test_off_cone_build_takes_the_sources_soil_texture(tmp_path, monkeypatch):
    from woof.static import build
    for name in ("bnu_soiltype_top", "bnu_soiltype_bot"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "index").write_text("type = categorical\n")
    seen = _capture_baseline(monkeypatch)
    report = {}
    build.build_static(
        _lambert(31, 21, truelat1=30.0, truelat2=60.0, stand_lon=-91.0),
        tmp_path, selection=_hrrr_selection(tmp_path, source_fields=["recipe"]),
        source_coverage_report=report)
    (selection,) = seen
    assert selection.soil_top == "bnu_soiltype_top"
    assert selection.soil_bottom == "bnu_soiltype_bot"
    default = build.GeogSelection.fallback(tmp_path)
    for field in ("terrain", "landuse", "greenfrac", "lai", "albedo",
                  "snow_albedo", "soil_temperature"):
        assert getattr(selection, field) == getattr(default, field), field
    recipe = report["static_source_recipe"]
    assert recipe["fields"] == {"soil_bottom": "bnu_soiltype_bot",
                                "soil_top": "bnu_soiltype_top"}
    assert recipe["reason"] == "the grid's map cone is not the source's"
    assert "static_source" not in report


def _wrf_tree_of_3_0_15(root):
    """What 3.0.15's `woof fetch-geog --datasets wrf` staged: no BNU pair."""
    from woof.geog_assets import archive_for, datasets_required_by
    for name in datasets_required_by("wrf"):
        for child in archive_for(name).index_subdirs or ("",):
            directory = root / name / child
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "index").write_text("type = categorical\n")
    return root


def test_a_tree_without_the_recipes_datasets_builds_on_the_default_ones(
        tmp_path, monkeypatch, capsys):
    """Breakage it prevents: 3.0.16 asked every HRRR start on its own
    projection for the BNU pair, and a geography tree staged by 3.0.15's
    `fetch-geog --datasets wrf` stopped a run 3.0.15 made."""
    from woof.geog_assets import geography_for_run
    from woof.go_cli import geography_refusal
    from woof.static import build
    geog = _wrf_tree_of_3_0_15(tmp_path / "geog")
    config = Path(__file__).resolve().parents[1] / "configs" / "initdemo_bubble_off.toml"
    # go's preflight passes the tree and says it once, with the command.
    assert geography_refusal(geog, config=config) is None
    assert geography_refusal(geog, config=config) is None
    said = capsys.readouterr().err
    command = ("woof fetch-geog --datasets bnu_soiltype_bot,bnu_soiltype_top "
               f"--root {geog}")
    assert said.count(command) == 1 and "default ones" in said
    plan = geography_for_run(config, geog_root=geog)
    assert "soilgrids" in plan["datasets"]
    assert plan["unstaged_recipe"] == {
        "hrrr-conus-v4": ("bnu_soiltype_bot", "bnu_soiltype_top")}
    # fetch-geog --config never stages the pair: no one states its licence.
    assert not {"bnu_soiltype_top", "bnu_soiltype_bot"} & set(
        geography_for_run(config)["datasets"])
    # The build does the same and records it, and one of the two is not used
    # without the other.
    off_cone = _lambert(31, 21, truelat1=30.0, truelat2=60.0, stand_lon=-91.0)
    (geog / "bnu_soiltype_top").mkdir()
    (geog / "bnu_soiltype_top" / "index").write_text("type = categorical\n")
    seen, report = _capture_baseline(monkeypatch), {}
    build.build_static(off_cone, geog, selection=_hrrr_selection(
        geog, source_fields=["recipe"]), source_coverage_report=report)
    default = build.GeogSelection.fallback(geog)
    assert (seen[0].soil_top, seen[0].soil_bottom) == (default.soil_top, default.soil_bottom)
    recipe = report["static_source_recipe"]
    assert recipe["status"] == "NOT_STAGED" and recipe["missing"] == ["bnu_soiltype_bot"]
    assert recipe["geog_data_res"] == "default"
    assert "--datasets bnu_soiltype_bot" in capsys.readouterr().out
    # Datasets the user names are refused when they are missing.
    with pytest.raises(FileNotFoundError, match="bnu_soiltype_bot"):
        build.build_static(off_cone, geog, selection=_hrrr_selection(
            geog, source_fields=["recipe"], geog_data_res="bnu_soil_30s"))


def _nested_wps(tmp_path):
    wps = tmp_path / "namelist.wps"
    wps.write_text("&share\n max_dom = 2,\n/\n&geogrid\n parent_id = 1, 1,\n"
                   " geog_data_res = 'default', 'default',\n/\n")
    return wps


def test_a_nested_tree_names_the_recipes_datasets_on_every_domain(tmp_path):
    """Breakage it prevents: the catalog of a nested HRRR start named the
    default soil texture and its sealed root the source's, and every
    `woof domain --source hrrr --ladder 12-3` stopped at "WPS d01 GEOG
    selection differs from the sealed root static selection"."""
    from woof import hrrr_native_static as hns
    from woof.static.build import geog_selection_from_catalog
    from woof.static.highres_production import parse_static_table
    geog = _wrf_tree_of_3_0_15(tmp_path / "geog")
    wps = _nested_wps(tmp_path)
    carrier = parse_static_table(
        {"source": "hrrr-conus-v4", "source_fields": ["recipe"]},
        source="t", base_dir=tmp_path)
    _, before = hns.verified_static_catalog(wps, geog, (1, 2), static_highres=carrier)
    assert before["selections"]["d01"]["soil_top"].endswith("texture_top")
    for name in ("bnu_soiltype_top", "bnu_soiltype_bot"):
        (geog / name).mkdir()
        (geog / name / "index").write_text("type = categorical\n")
    catalog, receipt = hns.verified_static_catalog(wps, geog, (1, 2), static_highres=carrier)
    for domain in ("d01", "d02"):
        assert receipt["selections"][domain]["soil_top"].endswith("bnu_soiltype_top")
        assert receipt["selections"][domain]["soil_bottom"].endswith("bnu_soiltype_bot")
    assert not any("texture_top" in path for path in receipt["geog_index_sha256"])
    assert geog_selection_from_catalog(catalog, 2).soil_top == "bnu_soiltype_top"
    sealed = {"geog_selection": dict(receipt["selections"]["d01"])}
    hns.require_root_selection(receipt, sealed)
    with pytest.raises(ValueError, match="d01 GEOG selection differs"):
        hns.require_root_selection(before, sealed)


def test_a_root_built_from_its_rows_datasets_agrees_with_the_namelists_catalog(tmp_path):
    """The same seam for a root on the source's cone at another spacing,
    whose datasets the row names per grid."""
    from woof import hrrr_native_static as hns
    from woof.static.highres_production import parse_static_table
    geog = _wrf_tree_of_3_0_15(tmp_path / "geog")
    carrier = parse_static_table({"source": "hrrr-conus-v4"}, source="t", base_dir=tmp_path)
    _, receipt = hns.verified_static_catalog(
        _nested_wps(tmp_path), geog, (1, 2), static_highres=carrier)
    fields = {"soil_top": "bnu_soiltype_top", "lai": "lai_modis_30s"}
    sealed = {"geog_selection": {**receipt["selections"]["d01"], **{
                  role: str((geog / name).resolve()) for role, name in fields.items()}},
              "geog_source_coverage": {"static_source_recipe": {"fields": fields}}}
    hns.require_root_selection(receipt, sealed)
    with pytest.raises(ValueError, match="d01 GEOG selection differs"):
        hns.require_root_selection(receipt, {**sealed, "geog_source_coverage": {}})


def test_the_recipes_record_is_not_taken_for_a_dataset(tmp_path):
    """A root receipt carries one coverage record per dataset and the recipe
    beside them; counting the recipe refused every such root."""
    from woof import hrrr_native_static as hns
    datasets = {name: {} for name in hns._GEOG_FIELDS}

    def refusal(coverage):
        with pytest.raises(ValueError) as caught:
            hns.verify_geog_source_evidence({
                "geog_source_coverage": coverage, "geog_tile_sha256": {},
                "array_sha256": {}})
        return str(caught.value)
    assert "coverage fields mismatch" in refusal({**datasets, "other": {}})
    # Past the inventory: what is refused is the empty evidence above.
    assert "coverage fields mismatch" not in refusal(
        {**datasets, "static_source_recipe": {"status": "NOT_STAGED"}})


def test_named_recipe_datasets_still_stop_go_when_they_are_missing(tmp_path):
    from woof.go_cli import geography_refusal
    geog = _wrf_tree_of_3_0_15(tmp_path / "geog")
    text = (Path(__file__).resolve().parents[1] / "configs"
            / "initdemo_bubble_off.toml").read_text(encoding="utf-8")
    assert "[static]" not in text
    config = tmp_path / "named.toml"
    config.write_text(text + '\n[static]\nsource = "hrrr-conus-v4"\n'
                      'source_fields = ["recipe"]\ngeog_data_res = "bnu_soil_30s"\n',
                      encoding="utf-8")
    refusal = str(geography_refusal(geog, config=config))
    assert "bnu_soiltype_top/index" in refusal and "fetch-geog --config" in refusal


def test_an_hrrr_domain_on_its_own_cone_reads_the_bnu_soil_it_holds(tmp_path):
    """The same reading for the download plan, go's preflight and the build:
    a point domain with an HRRR source builds on the BNU pair only where the
    tree holds it (no one states its licence, so no plan stages it), a GFS one
    on the default texture, and an explicit [static] source keeps its own."""
    from woof.geog_assets import geography_for_run
    from woof.static.highres_production import resolve_static_highres
    from woof.static.source_defaults import with_source_static_defaults
    bnu = {"bnu_soiltype_top", "bnu_soiltype_bot"}
    configs = Path(__file__).resolve().parents[1] / "configs"
    config = configs / "initdemo_bubble_off.toml"
    plan = set(geography_for_run(config)["datasets"])
    assert "soilgrids" in plan and not bnu & plan
    geog = tmp_path / "geog"
    for name in bnu:
        (geog / name).mkdir(parents=True)
        (geog / name / "index").write_text("type = categorical\n")
    staged = set(geography_for_run(config, geog_root=geog)["datasets"])
    assert bnu <= staged and "soilgrids" not in staged
    assert "lai_modis_30s" not in plan
    raw = {"projection": {"map_proj": "lambert", "truelat1": 40.7, "truelat2": 45.7,
                          "stand_lon": -91.0, "ref_lat": 43.2, "ref_lon": -91.0},
           "fetch": {"source": "gfs"}, "domain": [{"dx": 2500.0}]}
    gfs = resolve_static_highres(raw, source="t", base_dir=tmp_path)
    assert getattr(gfs, "static_source", None) is None
    hrrr = resolve_static_highres({**raw, "fetch": {"source": "hrrr"}},
                                  source="t", base_dir=tmp_path)
    assert hrrr.static_source.recipe_only
    named = {**raw, "static": {"source": "hrrr-conus-v4", "source_fields": ["drag"]}}
    assert with_source_static_defaults(named, "hrrr") is named


def test_a_named_recipe_builds_the_sources_land_use_too(tmp_path, monkeypatch):
    """[static] geog_data_res on a recipe-only source: opt-in, read by the
    build and the download plan alike, recorded in the sealed identity."""
    from woof.static import build
    from woof.static.highres_production import parse_static_table
    table = {"source": "hrrr-conus-v4", "source_fields": ["recipe"],
             "geog_data_res": "bnu_soil_30s+modis_15s"}
    setting = parse_static_table(table, source="t", base_dir=tmp_path).static_source
    assert es.setting_from_echo(setting.echo(), source="t") == setting
    for name in ("bnu_soiltype_top", "bnu_soiltype_bot", "modis_landuse_20class_15s"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "index").write_text("type = categorical\n")
    seen = _capture_baseline(monkeypatch)
    build.build_static(_lambert(31, 21, truelat1=30.0, truelat2=60.0), tmp_path,
                       selection=_hrrr_selection(tmp_path, **{
                           key: value for key, value in table.items()
                           if key != "source"}))
    assert seen[0].landuse == "modis_landuse_20class_15s"
    assert seen[0].soil_top == "bnu_soiltype_top"
    for bad, word in (({"geog_data_res": "nope"}, "nope"),
                      ({"geog_data_res": ""}, "geog_data_res"),
                      ({"source_fields": ["all"]}, "recipe")):
        with pytest.raises(es.StaticSourceError, match=word):
            es.parse_static_source({**table, **bad}, source="t")
    with pytest.raises(es.StaticSourceError, match="without a source"):
        es.parse_static_source({"geog_data_res": "modis_15s"}, source="t")
