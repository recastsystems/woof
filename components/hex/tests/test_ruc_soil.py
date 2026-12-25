"""RUC's nine soil levels from a source's four layers: the default step, and the start program's own by name."""
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import ruc_soil as R
from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs
from test_rrfs_init_door import _door, _row
from test_soil_handover import read_soil, write_met

#: Four land columns of a GFS start (28 July 2026 12Z, 3 km, 41.5 N 92 W): the driest, the wettest and two between.
#: Each holds the skin, the deep-soil temperature, the four layers' temperature and water, and the nine levels of both
#: that the start program made of them.
COLUMNS = [tuple([float.fromhex(v) for v in part.split()] for part in column.split(";")) for column in """
0x1.2465f8p+8 0x1.182912p+8; 0x1.2929bp+8 0x1.20fc88p+8 0x1.1e596ap+8 0x1.1a21c6p+8; 0x1.22555ep-5 0x1.28a222p-5 0x1.1767p-5 0x1.46e89cp-3; 0x1.2465f8p+8 0x1.24dffp+8 0x1.264ddap+8 0x1.2929bp+8 0x1.23b64p+8 0x1.20c89ap+8 0x1.2060bep+8 0x1.1fc4f2p+8 0x1.1e596ap+8; 0x1.96a244p-6 0x1.b20f0ep-6 0x1.ce31dap-6 0x1.eb8404p-6 0x1.0729e6p-5 0x1.15be2cp-5 0x1.133fe4p-5 0x1.0f827cp-5 0x1.1767p-5
0x1.259c28p+8 0x1.1b5d6ep+8; 0x1.27a0c6p+8 0x1.2657cap+8 0x1.2457c2p+8 0x1.21a10ap+8; 0x1.37fedcp-2 0x1.3268acp-2 0x1.23b4d4p-2 0x1.37dfd8p-2; 0x1.259c28p+8 0x1.25cfd2p+8 0x1.266acep+8 0x1.27a0c6p+8 0x1.26c572p+8 0x1.263068p+8 0x1.25e1a2p+8 0x1.256b78p+8 0x1.2457c2p+8; 0x1.d35b3p-3 0x1.d31436p-3 0x1.d23f3ap-3 0x1.d0954ep-3 0x1.cb098ap-3 0x1.c6948ep-3 0x1.c3364ap-3 0x1.be28eap-3 0x1.23b4d4p-2
0x1.2704a8p+8 0x1.1bdf5p+8; 0x1.28b182p+8 0x1.219062p+8 0x1.1ff2c2p+8 0x1.1dc5ap+8; 0x1.824344p-3 0x1.763692p-3 0x1.6cc7a2p-3 0x1.1d90cap-2; 0x1.2704a8p+8 0x1.272f8ap+8 0x1.27b032p+8 0x1.28b182p+8 0x1.23f0c2p+8 0x1.217092p+8 0x1.2130fp+8 0x1.20d17ap+8 0x1.1ff2c2p+8; 0x1.37314ap-3 0x1.36df4cp-3 0x1.35e956p-3 0x1.33fd6cp-3 0x1.2d95acp-3 0x1.29cdbp-3 0x1.28a572p-3 0x1.26e916p-3 0x1.6cc7a2p-3
0x1.24681cp+8 0x1.1a23cp+8; 0x1.2877dap+8 0x1.21ae5ep+8 0x1.200602p+8 0x1.1da178p+8; 0x1.293f18p-3 0x1.2709a4p-3 0x1.162a74p-3 0x1.151e08p-2; 0x1.24681cp+8 0x1.24d016p+8 0x1.260802p+8 0x1.2877dap+8 0x1.23f188p+8 0x1.218dbap+8 0x1.214c72p+8 0x1.20ea84p+8 0x1.200602p+8; 0x1.ed1888p-4 0x1.ecf95ap-4 0x1.ec9bc6p-4 0x1.ebe0a2p-4 0x1.e970d6p-4 0x1.e61326p-4 0x1.e1c792p-4 0x1.db563p-4 0x1.162a74p-3
""".strip().splitlines()]
ENDS, LAYER_T, LAYER_W, NATIVE_T, NATIVE_W = (np.array(part, dtype=np.float32).T for part in zip(*COLUMNS))
#: Metres of the 0-1 m column each level and each layer stands for.
LEVEL_M = np.diff(np.minimum([0, .005, .025, .07, .2, .45, .8, 1.3, 2.3, 3.0], 1.0))
LAYER_M = np.array([0.1, 0.3, 0.6, 0.0])
_EDGES = np.array([0, .005, .025, .07, .2, .45, .8, 1.3, 2.3])
#: Share of each level in Noah's four layers.
LAYER_SHARE = np.array([[max(0.0, min(b, hi) - max(a, lo)) / (b - a) for lo, hi in zip(_EDGES, [*_EDGES[1:], 3.0])]
                        for a, b in ((0, .1), (.1, .4), (.4, 1), (1, 2))])
#: (STAS class, water at RUC's nine levels, skin): means of HRRR columns of 15 June 2025 18Z and 20 August 2026 16Z.
HRRR_COLUMNS = [(6, (0.0619, 0.1389, 0.1401, 0.1407, 0.1414, 0.1483, 0.1864, 0.1953, 0.2059), 310.2),
                (3, (0.0965, 0.1629, 0.1678, 0.1689, 0.1657, 0.1596, 0.1802, 0.1806, 0.1886), 304.5),
                (4, (0.2950, 0.2998, 0.2989, 0.2890, 0.2516, 0.2132, 0.2459, 0.2459, 0.2443), 299.3)]


def test_the_named_old_step_is_the_start_programs_word_for_word():
    temperature, water = R.nine_levels(ENDS[0], ENDS[1], LAYER_T, LAYER_W, step="1d6e370e")
    assert temperature.tobytes() == NATIVE_T.tobytes() and water.tobytes() == NATIVE_W.tobytes()


def test_the_two_steps_differ_and_the_default_holds_the_sources_water():
    temperature, water = R.nine_levels(ENDS[0], ENDS[1], LAYER_T, LAYER_W)
    assert (water != NATIVE_W).all() and (temperature[4:] != NATIVE_T[4:]).any(axis=0).all()
    source, new, old = LAYER_M @ LAYER_W, LEVEL_M @ water, LEVEL_M @ NATIVE_W
    # the three columns that are not bone dry: the old step took 13 to 23 % of the top metre's water
    assert (old[1:] < 0.88 * source[1:]).all() and (np.abs(new[1:] / source[1:] - 1) < 0.2).all()
    np.testing.assert_array_equal(temperature[8], ENDS[1])             # the 3 m level holds the deep-soil temperature


@pytest.mark.parametrize("step", R.STEPS)
def test_every_level_lies_between_two_depths(step):
    """No level is left at zero: a uniform column stays uniform in temperature, and water stays above its floor."""
    ones = np.ones(3, np.float32)
    temperature, water = R.nine_levels(280 * ones, 280 * ones, np.full((4, 3), 280.0), np.full((4, 3), 0.2), step=step)
    np.testing.assert_allclose(temperature, 280.0, rtol=1e-6)
    assert (water >= 0.02).all()


def test_a_column_averaged_to_four_layers_comes_back_at_its_own_depths():
    """A column that is a straight line in depth has its layers' means at the layers' middles: 290 K at the surface and
    2 K less per metre comes back as itself. Held at the lower edges, as NOAA's step does, it was half a layer too deep:
    0.4 K too warm at 60 cm and 0.8 K at 1.6 m, and a uniform 0.300 of water came back as 0.290."""
    middles, nodes = np.array([0.05, 0.25, 0.7, 1.5]), R.RUC_DEPTHS_M
    layers = (290 - 2 * middles)[:, None]
    for step in ("corrected", "top-kept"):
        temperature, water = R.nine_levels([290.0], [284.0], layers, np.full((4, 1), 0.3), step=step)
        np.testing.assert_allclose(temperature[:, 0], 290 - 2 * nodes, atol=1e-4)
        np.testing.assert_allclose(water[:, 0], 0.3, rtol=1e-5)
    temperature, water = R.nine_levels([290.0], [284.0], layers, np.full((4, 1), 0.3), step="pull-332")
    np.testing.assert_allclose((temperature[:, 0] - (290 - 2 * nodes))[[5, 7]], [0.4, 0.84], atol=0.01)
    np.testing.assert_allclose(water[:8, 0], 0.2899, atol=1e-4)


def test_strict_numerics_takes_the_step_it_always_took(monkeypatch):
    from woof.hex import numerics
    monkeypatch.delenv(R.STEP_ENV, raising=False)
    row = {"soil": {"four_layer_step": "corrected"}}
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert R.step_choice(row) == ("corrected", "the producer row")
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert R.step_choice(row) == ("pull-332", "strict numerics")
    assert R.step_choice(row, "corrected") == ("corrected", "--ruc-soil-step")


def test_ecmwf_layers_move_to_noahs_depths_with_their_water():
    ecmwf = [(0, 7), (7, 28), (28, 100), (100, 289)]
    water, temperature = np.array([[0.1], [0.2], [0.3], [0.4]]), np.array([[300.0], [295.0], [290.0], [285.0]])
    new_t, new_w = R.on_noah_layers(temperature, water, ecmwf)
    assert float((np.array([0.1, 0.3, 0.6, 1.0]) @ new_w)[0]) == pytest.approx(0.007 + 0.042 + 0.216 + 0.4)
    assert 295.0 < new_t[0, 0] < 300.0 and (np.diff(new_t[:, 0]) < 0).all()
    same_t, same_w = R.on_noah_layers(temperature, water, R.NOAH_LAYERS_CM)
    assert same_t is temperature and same_w is water


def test_the_layers_are_carried_under_rucs_level_names(tmp_path):
    t = np.arange(16, dtype=np.float32).reshape(4, 2, 2) + 280
    q = np.arange(16, dtype=np.float32).reshape(4, 2, 2) / 100 + 0.1
    atmosphere = write_met(tmp_path / "met", t, q, nodes=False, source="NCEP GFS")
    assert R.carry_layers(tmp_path / "met", tmp_path / "out") == list(R.NOAH_LAYERS_CM)
    got_t, got_q, fields = read_soil(tmp_path / "out")
    want_t, want_q, _ = (np.stack([f[f"{k}{a:03d}{b:03d}"].values for a, b in R.NOAH_LAYERS_CM]) if k else None
                         for f in [read_layers(tmp_path / "met")] for k in ("ST", "SM", ""))
    np.testing.assert_array_equal(got_t[:4], want_t)
    np.testing.assert_array_equal(got_q[:4], want_q)
    assert (got_t[4:] == want_t[3]).all() and len(fields) == 19
    assert (tmp_path / "out").read_bytes().startswith(atmosphere)


def test_a_column_drier_upward_is_dried_at_its_surface_only():
    """``top-kept`` holds the four layers' water; the default dries the surface, whose half centimetre holds less than a
    millimetre, and NOAA's step the top five levels: 7 mm of this column's 45 cm, which HRRR's own columns do not lack."""
    water = np.array([[0.2], [0.25], [0.3], [0.3]], "f4")
    given = [[300.0], [296.0], [292.0], [288.0]]
    edges = 0.5 * (R.RUC_DEPTHS_M[1:] + R.RUC_DEPTHS_M[:-1])
    thick = np.diff(np.minimum(np.concatenate([[0.0], edges]), 2.0))
    _, kept = R.nine_levels([303.0], [284.0], given, water, step="top-kept")
    assert (kept[:8, 0] * thick).sum() == pytest.approx((water[:, 0] * [0.1, 0.3, 0.6, 1.0]).sum(), rel=1e-5)
    _, dried = R.nine_levels([303.0], [284.0], given, water, soil=[6])
    np.testing.assert_array_equal(dried[1:], kept[1:])
    assert 0.5 < dried[0, 0] / kept[1, 0] < 0.9 and 0 < ((kept - dried)[:8, 0] * thick).sum() * 1000 < 0.5
    even, tilted = np.full((4, 1), 0.3, "f4"), np.array([[0.2999], [0.3], [0.3001], [0.3001]], "f4")
    for step, factors in (("corrected", [1, 1, 1, 1, 1]), ("pull-332", [0.75, 0.8, 0.85, 0.9, 0.95])):       # no jump in ours
        given_even, given_tilted = (R.nine_levels([303.0], [284.0], given, w, step=step, soil=[6])[1][:, 0] for w in (even, tilted))
        np.testing.assert_allclose((given_tilted / given_even)[:8], [*factors, 1, 1, 1], rtol=2e-3, err_msg=step)


@pytest.mark.parametrize("texture", [1, 3, 4, 6, 8, 12])
def test_the_surface_holds_hrrrs_share_of_the_water_a_centimetre_down(texture):
    """Half of it in dry soil, all of it near field capacity, by the soil's own limits, in frozen ground as in warm."""
    from woof.ingest.land_state import _hydraulics, load_rules
    _, field, least, _ = (float(v[0]) for v in _hydraulics(load_rules(), "ruc", np.array([texture])))
    given, warm = np.full((4, 1), 295.0), [300.0]
    share = lambda place, skin=warm, soil=texture: (lambda w: float(w[0, 0] / w[1, 0]))(
        R.nine_levels(skin, [290.0], given, np.full((4, 1), least + place * (field - least)), soil=[soil])[1])
    assert share(0.3) == pytest.approx(max(0.5, least / (least + 0.3 * (field - least))), abs=1e-3)
    assert share(0.6) == pytest.approx(0.75, abs=1e-3) and share(0.9) == pytest.approx(1.0, abs=1e-6) and share(1.1) == 1.0
    assert share(0.6, [263.0]) == share(0.6)
    if least > 0.02:                                                      # sand's lies under the step's own floor
        assert share(0.0) == pytest.approx(1.0, abs=2e-3)                 # the soil's least water is the floor
    assert share(0.6, soil=14) == 1.0                                     # a class without soil


def test_hrrrs_own_columns_come_back():
    """Mean columns of HRRR's own nine levels (three soils, dry to moist, summer) through four layers and back: from 1 to 30 cm
    within 5 %, at the surface within 30 %. A quarter off the surface left the dry loam 68 % too wet there."""
    for soil, column, skin in HRRR_COLUMNS:
        own = np.array(column, "f4"); layers = LAYER_SHARE @ own
        _, back = R.nine_levels([skin], [290.0], np.full((4, 1), 295.0), layers[:, None], soil=[soil])
        np.testing.assert_allclose(back[1:5, 0] / own[1:5], 1.0, atol=0.05, err_msg=f"soil {soil}")
        assert back[0, 0] / own[0] == pytest.approx(1.0, abs=0.3), soil


def read_layers(path):
    from woof.hex.wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(path) as reader:
        return {field.field: field for field in reader.iter_fields()}


def start(path, water, *, ice=0.0, land=1, texture=6):
    """A start as the start program leaves it: the four layers on the first four levels, the deepest on the rest."""
    column = np.array([*water, *[water[3]] * 5], dtype="f4")
    with Dataset(path, "w") as d:
        for name, size in (("Time", None), ("nCells", 1), ("nSoilLevels", 9)):
            d.createDimension(name, size)
        for name, values in (("smois", column), ("tslb", np.array([300, 296, 292, 288] + [288] * 5, "f4"))):
            d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[0] = values[None]
        for name, value in (("skintemp", 303.0), ("tmn", 284.0), ("seaice", ice)):
            d.createVariable(name, "f4", ("Time", "nCells"))[0] = value
        for name, value in (("isltyp", texture), ("landmask", land)):
            d.createVariable(name, "i4", ("nCells",))[:] = value
        for name, value in (("latCell", -30.0), ("lonCell", 230.0)):          # open sea: no class map has soil there
            d.createVariable(name, "f8", ("nCells",))[:] = np.radians(value)
    return path


def soil(path, name="smois"):
    with Dataset(path) as d:
        return np.asarray(d[name][0, 0])


def test_the_start_takes_the_step_on_land_and_keeps_water_and_ice(tmp_path):
    water = (0.2, 0.22, 0.25, 0.3)
    record = R.build_levels(start(tmp_path / "land.nc", water), R.NOAH_LAYERS_CM, source_model="noah", convert=False)
    want_t, want_w = R.nine_levels([303.0], [284.0], [[300], [296], [292], [288]], [[v] for v in water], soil=[6])
    np.testing.assert_array_equal(soil(tmp_path / "land.nc"), want_w[:, 0])
    np.testing.assert_array_equal(soil(tmp_path / "land.nc", "tslb"), want_t[:, 0])
    assert record["land_cells"] == 1 and "conversion" not in record
    for name, options in (("ice.nc", {"ice": 1.0}), ("sea.nc", {"land": 0})):
        before = soil(start(tmp_path / name, water, **options))
        assert R.build_levels(tmp_path / name, R.NOAH_LAYERS_CM, source_model="noah")["land_cells"] == 0
        np.testing.assert_array_equal(soil(tmp_path / name), before)


def ruc_points(texture):
    from woof.ingest.land_state import _hydraulics, load_rules
    return [float(v[0]) for v in _hydraulics(load_rules(), "ruc", np.array([texture]))[:2]]


def test_ecmwf_water_is_moved_to_rucs_own_soils_before_the_step(tmp_path):
    """A loam half way between ECMWF's two points takes the step from half way between RUC's, not Noah's."""
    low, high = ruc_points(6)
    assert (round(low, 3), round(high, 3)) == (0.137, 0.314)            # SOILPARM.TBL, STAS-RUC; Noah's are 0.066, 0.329
    ecmwf = [(0, 7), (7, 28), (28, 100), (100, 289)]
    record = R.build_levels(start(tmp_path / "a.nc", [0.249] * 4), ecmwf, source_model="htessel")
    R.build_levels(start(tmp_path / "b.nc", [0.5 * (low + high)] * 4), R.NOAH_LAYERS_CM, source_model="noah", convert=False)
    np.testing.assert_allclose(soil(tmp_path / "a.nc"), soil(tmp_path / "b.nc"), atol=2e-6)
    assert record["conversion"]["target_soil_model"] == "ruc" and record["conversion"]["cells_converted"] == 1
    record = R.build_levels(start(tmp_path / "c.nc", [0.249] * 4), ecmwf, source_model="htessel", convert=False)
    assert record["moisture"] == "as published: --soil-remap off" and (soil(tmp_path / "c.nc") != soil(tmp_path / "a.nc")).all()


def test_gfs_water_is_moved_to_rucs_own_soils_before_the_step(tmp_path):
    """A silty clay loam at Noah's wilting point, half way and at field capacity starts RUC at RUC's same three points."""
    from test_source_soil_water import noah_points
    (wilt, field, _), (low, high) = noah_points(8), ruc_points(8)
    assert (round(wilt, 3), round(low, 3)) == (0.120, 0.170)
    for name, place in (("dry", 0.0), ("half", 0.5), ("full", 1.0)):
        record = R.build_levels(start(tmp_path / f"{name}-a.nc", [wilt + place * (field - wilt)] * 4, texture=8), R.NOAH_LAYERS_CM, source_model="noah")
        R.build_levels(start(tmp_path / f"{name}-b.nc", [low + place * (high - low)] * 4, texture=8), R.NOAH_LAYERS_CM, source_model="noah", convert=False)
        np.testing.assert_allclose(soil(tmp_path / f"{name}-a.nc"), soil(tmp_path / f"{name}-b.nc"), atol=2e-6)
    assert record["conversion"]["moisture"] == "soil-moisture index remap" and record["conversion"]["source_soil_model"] == "noah"
    water = (0.2, 0.22, 0.25, 0.3)
    record = R.build_levels(start(tmp_path / "off.nc", water), R.NOAH_LAYERS_CM, source_model="noah", convert=False)
    assert record["moisture"] == "as published: --soil-remap off"


def test_a_cell_of_several_soils_starts_on_their_mean_as_ruc_mixes_them(tmp_path):
    # RUC runs mosaic_soil = 1: a cell of 60 % silt loam and 40 % sand has the mean wilting point and field capacity.
    import netCDF4
    from woof.hex.cycle.soil_wetness import on_the_soils_of_the_cell
    from woof.ingest.land_state import _hydraulics, load_rules
    silt, sand = (np.array([v[0] for v in _hydraulics(load_rules(), "ruc", np.array([k]))]) for k in (4, 1))
    mean = 0.6 * silt + 0.4 * sand
    shares = np.zeros((3, 16))
    shares[0, 3], shares[0, 0] = 0.6, 0.4
    shares[1, 3] = 1.0
    shares[2, 3], shares[2, 13] = 0.7, 0.3                              # the lake in a cell is no soil
    for place in (-0.3, 0.0, 0.5, 1.0):
        theta = np.full((4, 3), silt[0] + place * (silt[1] - silt[0]))
        moved, mixed = on_the_soils_of_the_cell(theta, np.array([4, 4, 4]), shares)
        np.testing.assert_allclose(moved[:, 0], max(mean[0] + place * (mean[1] - mean[0]), mean[2]), rtol=1e-12)
        np.testing.assert_array_equal(moved[:, 1:], theta[:, 1:])       # one soil: word for word
        assert mixed == 1
    full, _ = on_the_soils_of_the_cell(np.full((1, 3), silt[3]), np.array([4, 4, 4]), shares)
    np.testing.assert_allclose(full[0, 0], mean[3], rtol=1e-12)

    def built(name, shares):
        path = start(tmp_path / name, [0.249] * 4, texture=4)
        if shares is not None:
            with netCDF4.Dataset(path, "a") as opened:
                opened.createDimension("nscat", 16)
                cells = len(opened.dimensions["nCells"])
                opened.createVariable("soilf", "f4", ("nCells", "nscat"))[:] = np.tile(shares, (cells, 1))
        return R.build_levels(path, R.NOAH_LAYERS_CM, source_model="noah")["conversion"], soil(path)
    (plain, before), (record, after) = built("plain.nc", None), built("mixed.nc", shares[0])
    assert "cells_on_the_mean_of_their_soils" not in plain and record["cells_on_the_mean_of_their_soils"] > 0
    assert (after < before - 0.02).any()                                # the sand holds less
    np.testing.assert_array_equal(built("one.nc", shares[1])[1], before)


def run_door(tmp_path, monkeypatch, *words, remap="auto"):
    """The init door with a stand-in start program: its job for the start, and the receipt."""
    from woof.hex.init_door import run_init_command
    arguments = _door(tmp_path, monkeypatch)
    arguments.ruc_soil_step = words[0] if words else None
    arguments.soil_remap = remap
    monkeypatch.setattr(R, "build_levels", lambda init, layers, **k: {"layers": [list(v) for v in layers], "model": k["source_model"],
                                                                    "convert": k["convert"], "step": k["step"]})
    assert run_init_command(arguments) == 0
    job = [json.loads(line) for line in (tmp_path / "jobs.jsonl").read_text().splitlines()][1]["config"]
    return job, json.loads((tmp_path / "init.nc.provenance.json").read_text())["source_soil"]


def test_the_surfaces_share_is_read_on_the_soils_the_water_lies_on():
    """THE BREAKAGE: the water of a cell of 60 % silt loam and 40 % sand lies on the mean of the two, and the share of its
    surface was read on silt loam alone, so ground at field capacity began half dry at its surface."""
    from woof.ingest.land_state import _hydraulics, load_rules
    from woof.hex.ruc_soil import surface_share
    silt, sand = (np.array([v[0] for v in _hydraulics(load_rules(), "ruc", np.array([k]))]) for k in (4, 1))
    mean = 0.6 * silt + 0.4 * sand
    shares = np.zeros((2, 16))
    shares[0, 3], shares[0, 0], shares[1, 3] = 0.6, 0.4, 1.0
    for wet, share in ((0.95, 1.0), (0.6, 0.75), (0.3, 0.5)):
        below = np.array([soil[2] + wet * (soil[1] - soil[2]) for soil in (mean, silt)])
        got = surface_share(below, np.array([4, 4]), shares)
        np.testing.assert_allclose(got, np.maximum(share, [mean[2] / below[0], silt[2] / below[1]]), rtol=1e-5)
        assert got[1] == surface_share(below, np.array([4, 4]))[1]
        assert abs(surface_share(below, np.array([4, 4]))[0] - got[0]) > 0.02 or wet == 0.3


def test_a_gfs_start_takes_the_step_and_the_receipt_says_so(tmp_path, monkeypatch):
    job, receipt = run_door(tmp_path, monkeypatch)
    assert job["n_fg_soil_levels"] == 9 and job["met_path"].endswith("ruc-layers.met")
    # The suite runs strict numerics; test_strict_numerics_takes_the_step_it_always_took has both choices.
    assert receipt["ruc_soil_step"] == "pull-332" and receipt["chosen_by"] == "strict numerics"
    assert receipt["model"] == "noah" and receipt["layers"] == [list(v) for v in R.NOAH_LAYERS_CM]
    assert receipt["step"] == "pull-332" and not list(tmp_path.rglob("ruc-layers.met"))


@pytest.mark.parametrize("remap, moved", [("auto", True), ("on", True), ("off", False)])
def test_a_gfs_start_without_a_soil_donor_still_moves_its_water(tmp_path, monkeypatch, remap, moved):
    """The move onto RUC's soils needs no donor; only the caller's own "off" keeps the published water."""
    _, receipt = run_door(tmp_path, monkeypatch, remap=remap)
    assert receipt["model"] == "noah" and receipt["convert"] is moved


@pytest.mark.parametrize("by", ["option", "environment"])
def test_top_kept_by_name_reaches_the_step(tmp_path, monkeypatch, by):
    if by == "environment":
        monkeypatch.setenv(R.STEP_ENV, "top-kept")
    job, receipt = run_door(tmp_path, monkeypatch, *(["top-kept"] if by == "option" else []))
    assert job["n_fg_soil_levels"] == 9 and receipt["ruc_soil_step"] == receipt["step"] == "top-kept"


@pytest.mark.parametrize("by", ["option", "environment"])
def test_the_old_step_by_name_gives_the_start_program_the_source_as_it_is(tmp_path, monkeypatch, by):
    if by == "environment":
        monkeypatch.setenv(R.STEP_ENV, "1d6e370e")
    job, receipt = run_door(tmp_path, monkeypatch, *(["1d6e370e"] if by == "option" else []))
    assert job["n_fg_soil_levels"] == 4 and job["met_path"].endswith("GFS:2023-07-08_12")
    assert receipt["ruc_soil_step"] == "1d6e370e" and "layers" not in receipt


def test_an_unknown_step_is_refused(monkeypatch):
    monkeypatch.setenv(R.STEP_ENV, "native")
    with pytest.raises(ValueError, match="native.*corrected, top-kept, pull-332, 1d6e370e"):
        R.step_choice(_row())


def test_every_ruc_producer_row_takes_the_default_step():
    rows = [cs.producer_for_suite(suite)[1] for suite in cs.producer_suites()]
    assert {row["soil"].get("four_layer_step") for row in rows if row["soil"]["recipe"] == "fork-ruc9"} == {"corrected"}
