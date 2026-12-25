"""A start's soil water is moved from the soils of the source's land model to those of the model it starts."""
import argparse
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex.cycle import soil_wetness as W

ECMWF = ("TT", "SM000007", "SM007028", "SM028100", "SM100289", "ST000007")
AIFS = ("TT", "SM000007", "SM007028", "ST000007")
NOAH = ("TT", "SM000010", "SM010040", "SM040100", "SM100200", "ST000010")
NODES = ("TT", "SOILM000", "SOILM001", "SOILT000")
RUC = ("TT", *(f"SOILM{depth:03d}" for depth in (0, 1, 4, 10, 30, 60, 100, 160, 300)))
ICON = ("TT", *(f"SOILM{depth:03d}" for depth in (1, 2, 6, 18, 54, 162, 486, 999)))


def init_file(path, water, texture, *, latitude=None, longitude=None, landmask=None):
    water = np.asarray(water, dtype="f4")
    cells, levels = water.shape
    depths = {4: [0.05, 0.25, 0.7, 1.5], 9: [0.0, 0.01, 0.04, 0.1, 0.3, 0.6, 1.0, 1.6, 3.0]}[levels]
    with Dataset(path, "w") as d:
        for name, size in (("Time", None), ("nCells", cells), ("nSoilLevels", levels)):
            d.createDimension(name, size)
        for name, values in (("smois", water), ("sh2o", 0.5 * water), ("zs", np.tile(depths, (cells, 1))),
                             ("tslb", np.full(water.shape, 290.0))):
            d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[0] = values
        d.createVariable("isltyp", "i4", ("nCells",))[:] = texture
        d.createVariable("landmask", "i4", ("nCells",))[:] = [1] * cells if landmask is None else landmask
        # the middle of the Pacific: no class map has soil there, so the texture gives the class with any woof
        d.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(latitude or [-30.0] * cells)
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(longitude or [230.0] * cells)
    return path


def soil(path, name="smois"):
    with Dataset(path) as d:
        return np.asarray(d[name][0], dtype=np.float64)


def noah_points(texture):
    from woof.core.noah import load_tables
    table = load_tables(mminsl="STAS")
    return (float(np.asarray(table.wltsmc)[texture - 1]), float(np.asarray(table.refsmc)[texture - 1]),
            float(np.asarray(table.maxsmc)[texture - 1]))


@pytest.fixture
def remapped_on_noah(monkeypatch):
    """The remap's own formula on Noah's soils, as a start would run it without the copy pair."""
    monkeypatch.setattr(W, "copied_pair", lambda source, target: False)


@pytest.mark.parametrize("land_surface", ["noah", "noahmp"])
@pytest.mark.parametrize("fields", [ECMWF, AIFS])
def test_ecmwf_water_on_noahs_soils_is_copied_as_published(tmp_path, land_surface, fields):
    """real.exe and native MPAS-A copy it; moved, IFS starts on Noah were worse against stations."""
    path = init_file(tmp_path / "init.nc", [[0.151] * 4, [0.3] * 4], [6, 3])
    before = path.read_bytes()
    receipt = W.convert_source_soil(path, fields=fields, land_surface=land_surface)
    assert path.read_bytes() == before and receipt["source_soil_model"] == "htessel"
    assert receipt["moisture"] == "as published: htessel water on noah soils is copied, as real.exe does"
    assert W.copied_pair("htessel", "noah") and not W.copied_pair("htessel", "ruc") and not W.copied_pair("noah", "ruc")


def test_ecmwf_water_over_noahs_saturation_starts_at_saturation(tmp_path, monkeypatch):
    """Copied as published it stood over what Noah's soil can hold, and the first hour shed it."""
    from woof.hex import numerics

    full = noah_points(6)[2]
    path = init_file(tmp_path / "init.nc", [[0.55, 0.5, 0.40, 0.3], [0.3] * 4, [0.9] * 4], [6, 6, 14], landmask=[1, 1, 0])
    before = path.read_bytes()
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert "held_at_saturation" not in W.convert_source_soil(path, fields=ECMWF, land_surface="noah")
    monkeypatch.setattr(numerics, "_mode", "fast")
    assert "held_at_saturation" not in W.convert_source_soil(path, fields=ECMWF, land_surface="noah", enabled=False)
    assert path.read_bytes() == before
    receipt = W.convert_source_soil(path, fields=ECMWF, land_surface="noah")
    assert receipt["held_at_saturation"] == {"cells_per_level": [1, 1, 0, 0]}
    water, liquid = soil(path), soil(path, "sh2o")
    assert np.allclose(water[0], [full, full, 0.40, 0.3], atol=1e-6) and np.allclose(liquid, 0.5 * water, atol=1e-6)
    assert np.allclose(water[1], 0.3) and np.allclose(water[2], 0.9)   # room to spare; water


@pytest.mark.parametrize("fields, model", [(ECMWF, "htessel"), (AIFS, "htessel"), (NOAH, "noah"), (NOAH[:2], "noah"),
                                           (NODES, None), (("SM000003", "SM003009"), None), ((), None), (RUC, "ruc")])
def test_the_files_own_layers_name_the_soil_model(fields, model):
    assert W.source_soil_model(fields)[0] == model


def test_hrrrs_four_layers_beside_its_nodes_are_known_and_warn_of_nothing(tmp_path, capsys):
    """Every plain region from HRRR printed that its soil water may sit wrongly, because the file keeps the nodes too."""
    fields = NOAH + tuple(f"SM{cm:03d}{cm:03d}" for cm in (0, 1, 4, 10, 30, 60, 100, 160, 300))
    path = init_file(tmp_path / "init.nc", [[0.3] * 4], [6])
    before = path.read_bytes()
    receipt = W.convert_source_soil(path, fields=fields, land_surface="noah")
    assert receipt["source_soil_model"] == "noah" and receipt["moisture"] == "as published"
    assert receipt["source_layers_cm"] == [[0, 10], [10, 40], [40, 100], [100, 200]]
    assert path.read_bytes() == before and capsys.readouterr().err == ""


def test_soil_water_of_a_soil_no_row_names_is_copied_with_a_warning(tmp_path, capsys):
    path = init_file(tmp_path / "init.nc", [[0.3] * 4], [6])
    before = path.read_bytes()
    receipt = W.convert_source_soil(path, fields=("SM000003", "SM003009"), land_surface="noah")
    assert path.read_bytes() == before and receipt["moisture"] == "as published"
    assert "copied without conversion: the source's layers [[0, 3], [3, 9]] cm" in capsys.readouterr().err
    W.convert_source_soil(path, fields=NOAH, land_surface="noah")
    assert capsys.readouterr().err == ""


def test_icons_water_moves_to_rucs_soils_and_is_copied_onto_noahs(tmp_path, capsys):
    """ICON's eight nodes named no soil model, so its water reached RUC's soils as published and nothing said so."""
    from woof.ingest.land_state import load_rules
    if "terra" not in load_rules()["soil_models"]:
        pytest.skip("this woof's land-state table has no row for ICON's soils (3.0.20 has it)")
    path = init_file(tmp_path / "ruc.nc", [[0.05] * 9, [0.225] * 9, [0.34] * 9], [6, 6, 6])
    receipt = W.convert_source_soil(path, fields=ICON, land_surface="ruc")
    assert receipt["source_soil_model"] == "terra" and receipt["moisture"] == "soil-moisture index remap"
    from woof.core.noah import load_tables
    table = load_tables(mminsl="STAS-RUC")
    wilt, field = float(np.asarray(table.wltsmc)[5]), float(np.asarray(table.refsmc)[5])
    np.testing.assert_allclose(soil(path)[1:], [[0.5 * (wilt + field)] * 9, [field] * 9], atol=1e-5)
    path = init_file(tmp_path / "noah.nc", [[0.225] * 4], [6])
    receipt = W.convert_source_soil(path, fields=ICON, land_surface="noah")
    np.testing.assert_allclose(soil(path), 0.225, atol=1e-6)
    assert receipt["moisture"].startswith("as published: terra water on noah soils is copied")
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("land_surface", ["noah", "noahmp"])
def test_ecmwf_water_keeps_its_place_between_wilting_point_and_field_capacity(tmp_path, land_surface, remapped_on_noah):
    """A loam at ECMWF's wilting point, half way and at field capacity is at Noah's same three points."""
    wilt, field = 0.151, 0.347                                 # HTESSEL's medium class, the one of a loam
    path = init_file(tmp_path / "init.nc", [[w] * 4 for w in (wilt, 0.5 * (wilt + field), field)], [6, 6, 6])
    receipt = W.convert_source_soil(path, fields=ECMWF, land_surface=land_surface)
    low, high, _ = noah_points(6)
    got = soil(path)
    np.testing.assert_allclose(got[:, 0], [low, 0.5 * (low + high), high], atol=2e-6)
    np.testing.assert_allclose(soil(path, "sh2o"), 0.5 * got, atol=2e-6)
    assert receipt["source_soil_model"] == "htessel" and receipt["target_soil_model"] == "noah"
    assert receipt["cells_converted"] == 3 and receipt["source_soil_class"]


def test_a_class_that_cannot_hold_the_water_is_not_used(tmp_path, remapped_on_noah):
    """A sandy loam under 0.50 of water: ECMWF's coarse class holds 0.403 at most, so the water is read in its fine
    class (0.520) and stays below saturation. Read as coarse it started saturated."""
    path = init_file(tmp_path / "init.nc", [[0.50] * 4, [0.20] * 4], [3, 3])
    receipt = W.convert_source_soil(path, fields=ECMWF, land_surface="noah")
    _, high, full = noah_points(3)
    got = soil(path)
    assert receipt["cells_class_could_not_hold_the_water"] == 1
    np.testing.assert_allclose(got[0], high + (0.50 - 0.448) / (0.520 - 0.448) * (full - high), atol=2e-6)
    assert np.all(got[0] < full)


@pytest.mark.parametrize("fields", [NOAH, NODES])
def test_a_start_from_noah_or_ruc_water_is_byte_for_byte_the_same(tmp_path, fields):
    path = init_file(tmp_path / "init.nc", [[0.3] * 4, [0.2] * 4], [6, 3])
    before = path.read_bytes()
    receipt = W.convert_source_soil(path, fields=fields, land_surface="noah")
    assert path.read_bytes() == before and receipt["moisture"] == "as published"


def test_soil_remap_off_keeps_the_sources_water_and_says_so(tmp_path, remapped_on_noah):
    path = init_file(tmp_path / "init.nc", [[0.3] * 4], [6])
    before = path.read_bytes()
    receipt = W.convert_source_soil(path, fields=ECMWF, land_surface="noah", enabled=False)
    assert path.read_bytes() == before and "--soil-remap off" in receipt["moisture"]


def test_water_cells_and_temperature_stay(tmp_path, remapped_on_noah):
    path = init_file(tmp_path / "init.nc", [[1.0] * 4, [0.3] * 4, [1.0] * 4], [14, 6, 14], landmask=[0, 1, 1])
    W.convert_source_soil(path, fields=ECMWF, land_surface="noah")
    got = soil(path)
    assert np.all(got[[0, 2]] == 1.0) and np.all(got[1] != np.float32(0.3))
    assert np.all(soil(path, "tslb") == 290.0)


def test_both_gpuwm_functions_are_one_formula(monkeypatch):
    """woof before 3.0.19 has no class map: where 3.0.19 has none either (no position), the two agree."""
    import inspect
    from woof.ingest.land_state import soil_moisture_index_remap
    if "latitude" not in inspect.signature(soil_moisture_index_remap).parameters:
        pytest.skip("this woof has no position arguments")
    theta = np.random.default_rng(5).uniform(0.03, 0.6, (4, 400))
    texture = np.random.default_rng(6).integers(1, 14, 400)
    land = np.ones(400, dtype=bool)
    for target in ("noah", "ruc"):
        new, _ = soil_moisture_index_remap(theta, texture, source_model="htessel", target_model=target, land=land)
        old, _ = W._remap_by_texture(theta, texture, source_model="htessel", target_model=target, land=land)
        np.testing.assert_allclose(old, new, atol=1e-12)


@pytest.mark.parametrize("fields, converted", [(ECMWF, True), (NOAH, False)])
def test_the_init_door_converts_and_records_it(tmp_path, capsys, monkeypatch, fields, converted):
    from woof.hex import init_door
    monkeypatch.setattr(W, "copied_pair", lambda source, target: False)
    path = init_file(tmp_path / "init.nc", [[0.3] * 4], [6])
    receipt = init_door._source_soil(argparse.Namespace(soil_remap="auto"), path, "noah", fields, (0.25, 0.25))
    said = capsys.readouterr().err
    assert ("soil water moved from htessel's soils to noah's at 1 land cells" in said) is converted
    assert bool(receipt.get("cells_converted")) is converted
    assert receipt["source_soil_model"] == ("htessel" if converted else "noah")
    json.dumps(receipt, allow_nan=False)


def test_soil_remap_on_is_not_refused_where_the_water_is_converted():
    from woof.hex.init_door import InitDoorRefusal, prepare_soil_remap
    on = argparse.Namespace(soil_remap="on", soil_contract=None, land_surface="noah", soil_donor=None)
    assert prepare_soil_remap(on, ("ECMWF",), ECMWF) is None
    with pytest.raises(InitDoorRefusal, match="no cold soil contract"):
        prepare_soil_remap(on, ("DWD",), NODES)


def test_noahs_rrfs_suites_copy_ecmwf_water_too(tmp_path, monkeypatch):
    """rrfs_mesoscale_reference and rrfs_convection_permitting run Noah on a start the RRFS producer makes."""
    from woof.hex import init_door
    from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs
    from test_soil_handover import write_met

    out, met = tmp_path / "init.nc", tmp_path / "met"
    write_met(met, np.full((4, 2, 2), 280.0, np.float32), np.full((4, 2, 2), 0.2, np.float32), nodes=False)
    names, spacing = init_door.first_guess_soil(met)
    assert "SM000010" in names and spacing == pytest.approx((0.025, 0.025))
    monkeypatch.setattr(init_door, "first_guess_soil", lambda path: (ECMWF, spacing))
    monkeypatch.setattr(init_door, "resolve_met_source", lambda path: path)

    def producer(arguments, row):
        init_file(out, [[0.249] * 4], [6])
        out.with_name("init.nc.provenance.json").write_text("{}")
        return 0

    monkeypatch.setattr(cs, "run_rrfs_init", producer)
    parser = argparse.ArgumentParser()
    init_door.add_init_parser(parser.add_subparsers())
    arguments = parser.parse_args(["init", "--physics-suite", "rrfs_mesoscale_reference", "--met", str(met), "--out", str(out)])
    assert init_door.run_init_command(arguments) == 0
    assert np.all(soil(out)[0] == np.float32(0.249))
    receipt = json.loads(out.with_name("init.nc.provenance.json").read_text())
    assert receipt["source_soil"]["source_soil_model"] == "htessel" and receipt["output"]["bytes"] == out.stat().st_size
    assert receipt["source_soil"]["moisture"].startswith("as published: htessel water on noah soils")


# ------------------------------------------------------------------------------------------------ ERA5's own soils
def _where_the_two_maps_differ():
    """A land point whose soil is another class in ERA5's map than in the 9 km IFS's, and the water between their points."""
    from woof.ingest import land_state
    rows = {row["id"]: row for row in land_state.load_rules()["soil_models"]["htessel"]["soil_class_maps"]}
    maps = [land_state._class_map(rows[name]) for name in ("ifs-9km", "era5")]
    for latitude in np.arange(30.0, 60.0, 1.0):
        for longitude in np.arange(5.0, 60.0, 1.0):
            place = [maps[k][int(round((90 - latitude) / step)), int(round(longitude / step))]
                     for k, step in enumerate((0.1, 0.25))]
            if place in ([1, 4], [4, 1], [2, 4], [4, 2]):
                return latitude, longitude
    raise AssertionError("the maps agree everywhere")


def test_an_era5_file_says_so_and_its_water_is_read_against_era5s_soils(tmp_path, monkeypatch):
    """The reader names ERA5's file ECMWF, as the 9 km IFS's, and its water was read against the IFS's map of soils."""
    import inspect
    from woof.ingest.land_state import soil_moisture_index_remap
    from woof.hex import hrrr_intermediate as hi, init_door, init_sources as src
    from woof.hex.frozen_soil import soil_label
    from test_init_inland_water import TARGET
    if "soil_source" not in inspect.signature(soil_moisture_index_remap).parameters:
        pytest.skip("woof before 3.1 has one map for every ECMWF source")
    met = tmp_path / "MET"
    values = np.arange(TARGET.ny * TARGET.nx, dtype=np.float32).reshape(TARGET.ny, TARGET.nx)
    met.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2026-07-28_12:00:00", xfcst=0.0, map_source="ECMWF", field_name=name, units="-",
                            description=name, level=level, values=values, target=TARGET)
        for name, level in (("TT", 50000.0), ("ST000007", 200100.0), ("SM000007", 200100.0))))
    before = met.read_bytes()
    table = src.load_table()
    label = lambda name: src.resolve_source(table, name)["decode"].get("file_label")
    src.name_source(met, label("ifs"))
    assert met.read_bytes() == before and soil_label(met) == "ECMWF"                 # IFS's file stays as it was
    for name in ("era5", "era5-cds"):
        met.write_bytes(before)
        src.name_source(met, label(name))
        assert soil_label(met) == "ECMWF ERA5"
        assert met.read_bytes().replace(b"ECMWF ERA5", b"ECMWF     ") == before      # the names, and nothing else
    monkeypatch.setattr(init_door, "_REQUIRED_MET_FIELDS", ())
    monkeypatch.setattr(init_door, "_PROFILE_FIELDS", ("TT",))
    monkeypatch.setattr(init_door, "SURFACE_LEVEL_TAG", 50000.0)
    assert init_door.scan_met_file(met, nfglevels=1, start_time="2026-07-28_12:00:00").soil_source == "ECMWF ERA5"
    latitude, longitude = _where_the_two_maps_differ()
    water = {}
    for label in (None, "ECMWF", soil_label(met)):
        path = init_file(tmp_path / f"{label}.nc", [[0.3] * 9], [6], latitude=[latitude], longitude=[longitude])
        receipt = W.convert_source_soil(path, fields=ECMWF, land_surface="ruc", spacing_deg=(0.25, 0.25), soil_source=label)
        water[label] = soil(path)[0, 0], receipt["source_soil_class"]
    assert water[None] == water["ECMWF"] and water["ECMWF"][1].startswith("map ifs-9km")
    assert water["ECMWF ERA5"][1] == "map era5" and abs(water["ECMWF ERA5"][0] - water["ECMWF"][0]) > 0.01


@pytest.mark.parametrize("donor, label", [("era5-arco", "ECMWF ERA5"), ("ifs", "ECMWF")])
def test_a_generated_forecasts_file_names_the_analysis_its_soil_comes_from(tmp_path, monkeypatch, donor, label):
    """A generated forecast has no soil of its own: it is the soil of the analysis beside it, ERA5's or the IFS's."""
    from pathlib import Path
    from types import SimpleNamespace
    from woof.hex import hrrr_intermediate as hi, init_sources as src
    from woof.hex.frozen_soil import soil_label
    from test_init_inland_water import TARGET

    def export(argv, **_):
        met = Path(argv[argv.index("--out") + 1])
        met.write_bytes(hi.wps_record_bytes(hdate="2026-12-08_06:00:00", xfcst=0.0, map_source="ECMWF", field_name="ST000007",
                                            units="-", description="-", level=200100.0, target=TARGET,
                                            values=np.zeros((TARGET.ny, TARGET.nx), dtype=np.float32)))
        met.with_name(met.name + ".receipt.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(src.subprocess, "run", export)
    generated = {"profile": "p", "forecast": [], "donor": {"id": donor, "supplements": {}}}
    row = src.resolve_source(src.load_table(), "earth2-weathernext2")
    receipt = src.decode_generated(row, generated, src.Cycle.parse("2026-12-08T06"), tmp_path, 1)
    assert soil_label(Path(receipt["met"])) == label
