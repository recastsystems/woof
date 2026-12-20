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
    record = R.build_levels(start(tmp_path / "land.nc", water), R.NOAH_LAYERS_CM, source_model="noah")
    want_t, want_w = R.nine_levels([303.0], [284.0], [[300], [296], [292], [288]], [[v] for v in water])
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
    R.build_levels(start(tmp_path / "b.nc", [0.5 * (low + high)] * 4), R.NOAH_LAYERS_CM, source_model="noah")
    np.testing.assert_allclose(soil(tmp_path / "a.nc"), soil(tmp_path / "b.nc"), atol=2e-6)
    assert record["conversion"]["target_soil_model"] == "ruc" and record["conversion"]["cells_converted"] == 1
    record = R.build_levels(start(tmp_path / "c.nc", [0.249] * 4), ecmwf, source_model="htessel", convert=False)
    assert record["moisture"] == "as published: --soil-remap off" and (soil(tmp_path / "c.nc") != soil(tmp_path / "a.nc")).all()


def run_door(tmp_path, monkeypatch, *words):
    """The init door with a stand-in start program: its job for the start, and the receipt."""
    from woof.hex.init_door import run_init_command
    arguments = _door(tmp_path, monkeypatch)
    arguments.ruc_soil_step = words[0] if words else None
    monkeypatch.setattr(R, "build_levels", lambda init, layers, **k: {"layers": [list(v) for v in layers], "model": k["source_model"]})
    assert run_init_command(arguments) == 0
    job = [json.loads(line) for line in (tmp_path / "jobs.jsonl").read_text().splitlines()][1]["config"]
    return job, json.loads((tmp_path / "init.nc.provenance.json").read_text())["source_soil"]


def test_a_gfs_start_takes_the_default_step_and_the_receipt_says_so(tmp_path, monkeypatch):
    job, receipt = run_door(tmp_path, monkeypatch)
    assert job["n_fg_soil_levels"] == 9 and job["met_path"].endswith("ruc-layers.met")
    assert receipt["ruc_soil_step"] == "corrected" and receipt["chosen_by"] == "the producer row"
    assert receipt["model"] == "noah" and receipt["layers"] == [list(v) for v in R.NOAH_LAYERS_CM]
    assert not list(tmp_path.rglob("ruc-layers.met"))


@pytest.mark.parametrize("by", ["option", "environment"])
def test_the_old_step_by_name_gives_the_start_program_the_source_as_it_is(tmp_path, monkeypatch, by):
    if by == "environment":
        monkeypatch.setenv(R.STEP_ENV, "1d6e370e")
    job, receipt = run_door(tmp_path, monkeypatch, *(["1d6e370e"] if by == "option" else []))
    assert job["n_fg_soil_levels"] == 4 and job["met_path"].endswith("GFS:2023-07-08_12")
    assert receipt["ruc_soil_step"] == "1d6e370e" and "layers" not in receipt


def test_an_unknown_step_is_refused(monkeypatch):
    monkeypatch.setenv(R.STEP_ENV, "native")
    with pytest.raises(ValueError, match="native.*corrected, 1d6e370e"):
        R.step_choice(_row())


def test_every_ruc_producer_row_takes_the_default_step():
    rows = [cs.producer_for_suite(suite)[1] for suite in cs.producer_suites()]
    assert {row["soil"].get("four_layer_step") for row in rows if row["soil"]["recipe"] == "fork-ruc9"} == {"corrected"}
