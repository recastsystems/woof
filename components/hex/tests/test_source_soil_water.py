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


@pytest.mark.parametrize("fields, model", [(ECMWF, "htessel"), (AIFS, "htessel"), (NOAH, "noah"), (NOAH[:2], "noah"),
                                           (NODES, None), (("SM000003", "SM003009"), None), ((), None)])
def test_the_files_own_layers_name_the_soil_model(fields, model):
    assert W.source_soil_model(fields)[0] == model


@pytest.mark.parametrize("land_surface", ["noah", "noahmp"])
def test_ecmwf_water_keeps_its_place_between_wilting_point_and_field_capacity(tmp_path, land_surface):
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


def test_a_class_that_cannot_hold_the_water_is_not_used(tmp_path):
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


def test_soil_remap_off_keeps_the_sources_water_and_says_so(tmp_path):
    path = init_file(tmp_path / "init.nc", [[0.3] * 4], [6])
    before = path.read_bytes()
    receipt = W.convert_source_soil(path, fields=ECMWF, land_surface="noah", enabled=False)
    assert path.read_bytes() == before and "--soil-remap off" in receipt["moisture"]


def test_water_cells_and_temperature_stay(tmp_path):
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
def test_the_init_door_converts_and_records_it(tmp_path, capsys, fields, converted):
    from woof.hex import init_door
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


def test_noahs_rrfs_suites_convert_too(tmp_path, monkeypatch):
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
    low, high, _ = noah_points(6)
    np.testing.assert_allclose(soil(out)[0], 0.5 * (low + high), atol=2e-6)
    receipt = json.loads(out.with_name("init.nc.provenance.json").read_text())
    assert receipt["source_soil"]["source_soil_model"] == "htessel" and receipt["output"]["bytes"] == out.stat().st_size
