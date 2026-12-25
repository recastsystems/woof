"""Cloud and rain a source publishes for the whole column alone reach the start and every edge frame.

The breakage this prevents: ECMWF's open data has cloud cover and the column's cloud water, cloud ice and rain, and no
cloud by level.  A run from it started under a clear sky, took a third more sunshine at the ground than was measured,
and let neither cloud nor rain in through its edges.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.grid import make_vertical_coord
from woof.ingest import source_cloud
from woof.ingest.source_cloud import place_column_cloud, saturation


def _columns(relative_humidity, *, nz=40, ny=2, nx=3, surface_t=290.0):
    """Hydrostatic columns with ``relative_humidity`` (nz,), as a frame hands them over."""

    coord = make_vertical_coord(nz)
    dry_mass = np.full((ny, nx), 95000.0)
    pressure = (coord.c3h[:, None, None] * dry_mass + coord.c4h[:, None, None] + 5000.0) * 1.005
    temperature = np.maximum(surface_t * (pressure / 1.0e5) ** 0.19, 205.0)
    held, _ = saturation(temperature, pressure)
    qv = held * np.asarray(relative_humidity)[:, None, None]
    return dict(temperature=temperature, pressure=pressure, qv=qv, dry_mass=dry_mass, coord=coord)


def _layer_mass(columns):
    coord = columns["coord"]
    line = lambda values: np.asarray(values)[:, None, None]
    return -(line(coord.c1h) * columns["dry_mass"] + line(coord.c2h)) * line(coord.dnw) / 9.81


def test_column_cloud_goes_into_the_moist_layers_and_keeps_its_amount():
    humidity = np.full(40, 0.4)
    humidity[12:16] = 0.97
    columns = _columns(humidity)
    shape = columns["dry_mass"].shape
    fields = {"TQC": np.full(shape, 0.08), "TQI": np.full(shape, 0.0), "CLDL": np.full(shape, 0.0),
              "CLDM": np.full(shape, 1.0), "CLDH": np.full(shape, 0.0), "TQR": np.full(shape, 0.3)}
    for name in ("CLDL", "CLDM"):
        fields[name][0, 0] = 0.1  # broken cloud: no whole cell of it
    # The layers' band is read off their own pressure, so the test does not assume one.
    level = columns["pressure"][12:16, 1, 1] / columns["pressure"][0, 1, 1]
    if level.max() > 0.8:
        fields["CLDL"], fields["CLDM"] = fields["CLDM"], fields["CLDL"]
        fields["CLDL"][0, 0] = 0.1
    placed, vapour, receipt = place_column_cloud(fields, **columns)
    mass = _layer_mass(columns)
    water = (placed["QC"] * mass).sum(axis=0)
    assert water[0, 0] == 0.0
    assert np.allclose(water.ravel()[1:], 0.08, rtol=0.35) and (water.ravel()[1:] > 0.04).all()
    assert not placed["QC"][:12].any() and not placed["QC"][16:].any()
    held, _ = saturation(columns["temperature"], columns["pressure"])
    cloudy = placed["QC"] + placed["QI"] > 0
    assert np.allclose(vapour[cloudy], np.maximum(columns["qv"], held)[cloudy])
    assert (vapour[~cloudy] == columns["qv"][~cloudy]).all()
    # Rain falls from the cloud to the ground at one mixing ratio, and none of it is lost.
    rain = placed["QR"]
    assert np.allclose((rain * mass).sum(axis=0), 0.3, rtol=1.0e-5)
    assert (rain[0] > 0).all() and not rain[16:, 1, 1].any()
    assert receipt["columns_given_cloud"] == 5


def test_a_dry_column_keeps_its_rain_and_gets_no_cloud():
    columns = _columns(np.full(40, 0.5))
    shape = columns["dry_mass"].shape
    fields = {"TQW": np.full(shape, 20.2), "TQV": np.full(shape, 20.0), "CLDT": np.ones(shape),
              "TQR": np.full(shape, 0.1), "TQS": np.full(shape, 0.2)}
    placed, vapour, receipt = place_column_cloud(fields, **columns)
    assert not placed["QC"].any() and not placed["QI"].any() and (vapour == columns["qv"]).all()
    mass, cold = _layer_mass(columns), columns["temperature"] <= 273.15
    assert np.allclose((placed["QR"] * mass).sum(axis=0), 0.1, rtol=1.0e-5) and not placed["QR"][cold].any()
    assert np.allclose((placed["QS"] * mass).sum(axis=0), 0.2, rtol=1.0e-5) and not placed["QS"][~cold].any()
    assert receipt["mean_cloud_g_m2"]["source"] == pytest.approx(200.0, rel=1.0e-3)
    assert place_column_cloud({"CLDT": np.ones(shape)}, **columns) is None


@pytest.mark.parametrize("moistest", [0.95, 0.7])
def test_snow_of_a_column_without_cloud_stays_out_of_the_dry_air_above_it(moistest):
    """It filled every cold layer up to the model top: over the Alps on 21 December 2026 28 % of the snow of such columns
    lay above 300 hPa, in air at 3 to 12 % humidity over ice."""
    humidity = np.full(40, 0.05)
    humidity[:20] = np.linspace(moistest - 0.1, moistest, 20)
    columns = _columns(humidity, surface_t=268.0)
    shape = columns["dry_mass"].shape
    fields = {"TQC": np.zeros(shape), "TQI": np.zeros(shape), "CLDT": np.zeros(shape), "TQS": np.full(shape, 0.1)}
    snow = place_column_cloud(fields, **columns)[0]["QS"]
    assert not snow[20:].any() and (snow[:20] > 0.0).all()
    assert np.allclose((snow * _layer_mass(columns)).sum(axis=0), 0.1, rtol=1.0e-5)


def test_a_source_without_a_cloud_cover_has_cloud_where_the_column_holds_some():
    """ECMWF's cycles before 2026 publish the column's water and vapour and no cloud cover."""
    humidity = np.full(40, 0.4)
    humidity[12:16] = 0.97
    columns = _columns(humidity)
    vapour, cloud = np.full((2, 3), 20.0), np.full((2, 3), 0.1)
    cloud[0, 0] = 0.01
    placed, _, receipt = place_column_cloud({"TQW": vapour + cloud, "TQV": vapour}, **columns)
    amount = ((placed["QC"] + placed["QI"]) * _layer_mass(columns)).sum(axis=0)
    assert amount[0, 0] == 0.0 and np.allclose(amount.ravel()[1:], 0.1, rtol=0.35)
    assert receipt["columns_given_cloud"] == 5


def test_rows_at_once_change_nothing(monkeypatch):
    humidity = np.linspace(1.0, 0.6, 40)
    columns = _columns(humidity, ny=7)
    shape = columns["dry_mass"].shape
    amounts = np.linspace(0.0, 0.5, shape[0] * shape[1]).reshape(shape)
    fields = {"TQC": amounts, "TQI": 0.3 * amounts, "CLDT": np.ones(shape), "TQR": amounts}
    whole = place_column_cloud(fields, **columns)
    monkeypatch.setattr(source_cloud, "_CELLS_AT_ONCE", 40 * 3 * 2)
    parts = place_column_cloud(fields, **columns)
    assert all(np.array_equal(whole[0][name], parts[0][name]) for name in whole[0])
    assert np.array_equal(whole[1], parts[1]) and whole[2] == parts[2]


def test_the_mapping_says_what_the_edges_carry():
    path = {"fields": dict.fromkeys(("cloud_liquid_water_path", "cloud_ice_path", "rain_water_path"), {}),
            "name": "ecmwf-open-data-ifs-oper-0p25-grib2-native"}
    from woof.boundary_fields import source_boundary_species

    assert source_cloud.edge_species(path, "source") == ("qc", "qr", "qi")
    assert source_cloud.edge_species(path, "wrf") == ()
    assert source_cloud.column_masses({"total_water_path", "water_vapour_path"}) == ("QC", "QI")
    assert source_cloud.column_masses({"total_water_path"}) == ()
    for source in ("ecmwf-open-data", "ecmwf-open-data-0p1", "ecmwf-ens"):
        assert source_boundary_species(source) == ("qc", "qr", "qi", "qs"), source


def test_an_ecmwf_column_s_snow_is_the_rest_of_its_water():
    """ECMWF publishes the column's water, vapour, cloud and rain and no snow: a start had rain that nothing fed, and the
    area above 10 dBZ over Europe went from 34 % to 4 % in the first 15 minutes (19 December 2026)."""
    rows, columns = np.mgrid[0:60, 0:90]
    snow = 0.8 * np.exp(-((rows - 30.0) ** 2 + (columns - 40.0) ** 2) / 150.0)
    vapour = 12.0 + 0.11 * rows + 0.07 * columns
    water, ice, rain = 0.1 + 0.0 * rows, 0.03 + 0.0 * rows, 0.05 + 0.0 * rows
    packed = lambda values: SimpleNamespace(values=(0.25 * np.floor(values / 0.25)).astype(np.float32))
    exact = lambda values: SimpleNamespace(values=values.astype(np.float32))
    canonical = {"total_water_path": packed(vapour + water + ice + rain + snow), "water_vapour_path": packed(vapour),
                 "cloud_liquid_water_path": exact(water), "cloud_ice_path": exact(ice), "rain_water_path": exact(rain)}
    fields = dict(source_cloud.column_field_items(canonical, "ecmwf-open-data-ifs-oper-0p25-grib2-native"))
    assert "TQS" in fields
    found = fields["TQS"]
    assert found.shape == snow.shape and (found >= 0.0).all()
    assert np.corrcoef(found.ravel(), snow.ravel())[0, 1] > 0.9
    assert abs(found.mean() / snow.mean() - 1.0) < 0.3
    # A source that publishes its snow keeps its own; one that lacks a part of the balance gets none.
    own = dict(source_cloud.column_field_items({**canonical, "snow_water_path": exact(snow)}))
    assert np.allclose(own["TQS"], snow)
    canonical.pop("rain_water_path")
    assert "TQS" not in dict(source_cloud.column_field_items(canonical))


def test_a_frame_hands_its_column_amounts_on_unless_the_run_asks_for_wrf():
    from woof.ingest.source_cloud import column_field_items, left_out

    canonical = {"cloud_ice_path": SimpleNamespace(values=np.ones((2, 2), np.float32)), "terrain_height": None}
    assert [(name, values.dtype) for name, values in column_field_items(canonical)] == [("TQI", np.float64)]
    assert left_out("ecmwf-open-data-ifs-oper-0p25-grib2-native", "wrf")
    assert not left_out("ecmwf-open-data-ifs-oper-0p25-grib2-native", "source")
    assert not left_out("ncep-gdas-pgrb2-0p25-grib2-native", "wrf")


#: The keys ECMWF writes on these records (read from the oper and enfo files of 20 Dec 2026 12Z; tcw, tcwv and tcc are
#: the same back to 10 Dec 2024): canonical field, category, parameter, second surface, local table.  Surface 8 is the
#: top of the atmosphere, whose value is all ones; the decoder gives it as this number.
_TOP = (8, 4.294967295e136)
_PUBLISHED = (
    ("cloud_liquid_water_path", 1, 69, _TOP, 0), ("cloud_ice_path", 1, 70, _TOP, 0), ("rain_water_path", 1, 45, _TOP, 0),
    ("total_water_path", 1, 51, _TOP, 0), ("water_vapour_path", 1, 64, _TOP, 0), ("total_cloud_cover", 6, 192, _TOP, 1),
    ("low_cloud_cover", 6, 193, (255, 0.0), 1), ("medium_cloud_cover", 6, 194, (255, 0.0), 1),
    ("high_cloud_cover", 6, 195, (255, 0.0), 1),
)


@pytest.mark.parametrize("name, pdt", [("ecmwf-open-data-oper", 0), ("ecmwf-ens-open", 1)])
def test_ecmwf_s_records_as_published_are_read(name, pdt):
    """A selector without a second surface admits only records that have none, so the start of a real ECMWF run stayed
    clear: every amount was passed over, and an optional field that is passed over is not an error."""
    import dataclasses, json
    from pathlib import Path

    import woof
    from woof import mapped_source

    mapping = json.loads((Path(woof.__file__).parent / "authorities" / f"rw-wps-{name}-grib2.mapping.json").read_text())
    for canonical, category, parameter, (kind, value), local in _PUBLISHED:
        record = dataclasses.replace(
            mapped_source._alias_probe({"discipline": 0, "category": category, "parameter": parameter, "level_type": 1,
                                        "second_level_type": kind, "second_level_value": value, "pdt": pdt}),
            center=98, subcenter=0, master_table_version=32, local_table_version=local)
        record, _renamed = mapped_source._alias_record(record, mapping["record_aliases"])
        readers = [field for field, spec in mapping["fields"].items()
                   if any(mapped_source._selector_matches_record(selector, record, "grib2")
                          for selector in spec.get("selectors", []))]
        assert readers == [canonical]


def test_an_ecmwf_file_without_cloud_is_said_once(monkeypatch):
    said = []
    monkeypatch.setattr(source_cloud, "_say", lambda key, text: said.append(text))
    ecmwf = "ecmwf-open-data-ifs-oper-0p25-grib2-native"
    assert list(source_cloud.column_field_items({}, ecmwf)) == [] and "clear sky" in said[0]
    column = {"total_water_path": SimpleNamespace(values=np.ones((2, 2)))}
    assert [name for name, _ in source_cloud.column_field_items(column, ecmwf)] == ["TQW"]
    assert list(source_cloud.column_field_items({}, "ncep-rap")) == [] and len(said) == 1


@pytest.mark.parametrize("boundary_only", [False, True])
@pytest.mark.parametrize("block_rows", [9, 4])
def test_the_column_s_cloud_reaches_a_whole_start_and_an_edge_frame(block_rows, boundary_only):
    """Through initialize_real, whole and in row blocks: the start copied only the fields it requires, so the amounts
    never came to the step that places them, and a real ECMWF run began with a clear sky."""
    from datetime import datetime

    import test_real_init_column_blocks as blocks
    from woof.config import RunConfig
    from woof.ingest.horiz import HorizontalSnapshot
    from woof.ingest.preprocess_backend import resolve_preprocess_backend
    from woof.ingest.real import initialize_real

    try:
        resolve_preprocess_backend("cpu", workers=1)._native.prepare_vertical_geometry
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"native CPU bridge is not built: {exc}")
    levels = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 850.0, 925.0, 1000.0])
    fields = blocks._column_varying(levels, terrain=blocks._terrain(), seed=2)
    held, _ = saturation(fields["TT"].astype(np.float64), fields["PRES"].astype(np.float64))
    fields["SPFH"] = (held * np.where(np.isin(levels, (200.0, 300.0, 600.0, 700.0)), 0.97, 0.4)[:, None, None]).astype(np.float32)
    for name in ("QC", "QR", "QI", "QS", "QG"):  # absent from the source: the declared zeros
        fields[name] = np.zeros_like(fields["TT"])
    plane = (blocks.NY, blocks.NX)
    fields.update(TQC=np.full(plane, 0.1, np.float32), TQI=np.full(plane, 0.02, np.float32),
                  TQR=np.full(plane, 0.2, np.float32), CLDT=np.ones(plane, np.float32))
    result = initialize_real(
        HorizontalSnapshot(valid_time=datetime(2026, 7, 20, 6), levels_hpa=levels, fields=fields),
        RunConfig(nx=blocks.NX, ny=blocks.NY, nz=blocks.NZ, dx=3000.0, dy=3000.0, ztop=18000.0, dt=15.0, run_seconds=60.0,
                  hybrid_opt=2, etac=0.2, moist=True, terrain_opt=1, mp_physics=8),
        make_vertical_coord(blocks.NZ, hybrid_opt=2, etac=0.2, eta_levels=np.linspace(1.0, 0.0, blocks.NZ + 1)),
        blocks._terrain(), p_top=10000.0, use_sh_qv=True, sfcp_to_sfcp=True, preprocess_backend="cpu",
        preprocess_workers=2, state_backend="preprocess", landmask=np.ones(plane, np.float32),
        boundary_only=boundary_only, column_block_rows=block_rows)
    for name in ("qc", "qi", "qr"):
        assert (getattr(result.state, name).max(axis=0) > 0.0).all(), name
    if not boundary_only:
        receipt = result.hydrometeor_initialization["column_cloud"]
        assert receipt["columns_given_cloud"] == receipt["columns"] == blocks.NY * blocks.NX
        assert receipt["read"] == ["TQC", "TQI", "CLDT", "TQR"]
