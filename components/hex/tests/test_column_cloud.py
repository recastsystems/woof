"""A start from a source that publishes cloud for the whole column gets that cloud, in the layers its air can hold it."""
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import column_cloud as C, hrrr_intermediate as hi
from woof.hex.init_balance import CP, P0, RD, RV, cold_pressure

FACES = np.linspace(0.0, 12000.0, 25)
MIDDLE = 0.5 * (FACES[1:] + FACES[:-1])
PRESSURE = 100000.0 * np.exp(-MIDDLE / 8000.0)
TEMPERATURE = 298.15 - 0.0065 * MIDDLE
LOW, HIGH = int(np.argmin(abs(MIDDLE - 1750))), int(np.argmin(abs(MIDDLE - 9750)))


def column(**moist):
    """(qv, dry density, theta) of a column 50 % saturated but for the layers given as level=share."""
    held, _ = C.saturation(TEMPERATURE, PRESSURE)
    share = np.full(MIDDLE.size, 0.5)
    for level, value in moist.items():
        share[int(level[1:])] = value
    qv = share * held
    theta = TEMPERATURE * (P0 / PRESSURE) ** (RD / CP)
    return qv, PRESSURE / (RD * TEMPERATURE * (1 + RV / RD * qv)), theta


def layers(amount, cover, **moist):
    qv, rho, _ = column(**moist)
    mass = rho * np.diff(FACES)
    water, ice, vapour = (v[0] for v in C.cloud_by_layer(
        amount=np.asarray(amount, float)[..., None], cover=np.asarray(cover, float)[:, None], temperature=TEMPERATURE[None],
        pressure=PRESSURE[None], qv=qv[None], mass=mass[None], height=MIDDLE[None], surface_pressure=np.array([100000.0])))
    return water, ice, vapour, qv, mass


def test_the_columns_water_lands_in_its_moist_layer_which_becomes_saturated():
    water, ice, vapour, qv, mass = layers(0.1, [1.0], **{f"l{LOW}": 0.9})
    assert (water * mass).sum() == pytest.approx(0.1) and np.count_nonzero(water) == 1 and not ice.any()
    assert vapour[LOW] == pytest.approx(C.saturation(TEMPERATURE, PRESSURE)[0][LOW])
    assert np.array_equal(np.delete(vapour, LOW), np.delete(qv, LOW))


@pytest.mark.parametrize("cover, share", [(0.4, 0.9), (1.0, 0.7)], ids=["less than half covered", "no layer near saturation"])
def test_nothing_is_placed(cover, share):
    water, ice, vapour, qv, _ = layers(0.1, [cover], **{f"l{LOW}": share})
    assert not water.any() and not ice.any() and np.array_equal(vapour, qv)


def test_a_moist_band_without_cover_stays_clear():
    water, ice, _, _, mass = layers([0.05, 0.02], [0.0, 0.0, 0.9], **{f"l{LOW}": 0.95, f"l{HIGH}": 0.95})
    assert not water.any() and np.flatnonzero(ice).tolist() == [HIGH]
    assert (ice * mass).sum() == pytest.approx(0.02 / 0.9)


def test_water_and_ice_published_apart_fill_the_layers_of_their_kind():
    water, ice, _, _, mass = layers([0.05, 0.02], [0.9, 0.0, 0.9], **{f"l{LOW}": 0.95, f"l{HIGH}": 0.95})
    assert np.flatnonzero(water).tolist() == [LOW] and np.flatnonzero(ice).tolist() == [HIGH]
    assert (water * mass).sum() == pytest.approx(0.05 / 0.9) and (ice * mass).sum() == pytest.approx(0.02 / 0.9)


def test_a_cold_layer_takes_less_than_a_warm_one_of_the_same_humidity():
    """By humidity alone two layers at 95 % took the same mixing ratio at 13 C and at -38 C (0.7.15)."""
    water, ice, _, _, mass = layers(0.1, [1.0], **{f"l{LOW}": 0.95, f"l{HIGH}": 0.95})
    held, _ = C.saturation(TEMPERATURE, PRESSURE)
    assert ((water + ice) * mass).sum() == pytest.approx(0.1)
    assert ice[HIGH] / water[LOW] == pytest.approx(np.sqrt(held[HIGH] / held[LOW])) and ice[HIGH] < 0.2 * water[LOW]


def test_a_layer_takes_no_more_than_the_most():
    water, _, _, _, _ = layers(5.0, [1.0], **{f"l{LOW}": 0.9})
    assert water.max() == pytest.approx(C.MOST)


def first_guess(path, **fields):
    """A global 10 degree source (the first row at the pole, the first column at 180 E), as ECMWF's files lie."""
    target = hi.LatLonTarget(south=-90.0, west=-180.0, dlat=10.0, dlon=10.0, nx=36, ny=19)
    path.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2026-07-28_12:00:00", xfcst=0.0, map_source="ECMWF", field_name=name, units="-",
                            description="column cloud fixture", level=200100.0, target=target,
                            values=np.full((19, 36), value, dtype=np.float32))
        for name, value in fields.items()))
    return path


def start(path, cells=3, cloud=0.0, without=()):
    qv, rho, theta = column(**{f"l{LOW}": 0.9})
    with Dataset(path, "w") as d:
        for name, size in (("Time", None), ("nCells", cells), ("nVertLevels", MIDDLE.size), ("nVertLevelsP1", FACES.size)):
            d.createDimension(name, size)
        for name, values in (("qc", np.full(MIDDLE.size, cloud)), ("qi", 0 * qv), ("nc", 0 * qv), ("ni", 0 * qv),
                             ("qv", qv), ("rho", rho), ("theta", theta)):
            if name in without:
                continue
            d.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[0] = np.tile(values, (cells, 1))
        d.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = np.tile(FACES, (cells, 1))
        for name, values in (("latCell", [41.5, -33.0, 89.9]), ("lonCell", [268.0, 179.9, 0.0])):
            d.createVariable(name, "f8", ("nCells",))[:] = np.radians(values[:cells])
    return path


CLOUD = {"TCW": 40.1, "TCWV": 40.0, "TCC": 1.0}


@pytest.mark.parametrize("block", [1, 2, 64])
def test_a_start_gets_the_cloud_and_keeps_its_pressure(tmp_path, block):
    path = start(tmp_path / "init.nc")
    record = C.place_cloud(path, first_guess(tmp_path / "met", **CLOUD), block=block)
    with Dataset(path) as d:
        got = {name: np.asarray(d[name][0]) for name in ("qc", "qi", "qv", "rho", "theta", "nc")}
    old_qv, old_rho, theta = column(**{f"l{LOW}": 0.9})
    np.testing.assert_allclose((got["qc"] * old_rho * np.diff(FACES)).sum(axis=1), 0.1, rtol=1e-4)
    np.testing.assert_allclose(cold_pressure(got["rho"], got["theta"], got["qv"]),
                               np.tile(cold_pressure(old_rho, theta, old_qv), (3, 1)), rtol=1e-12)
    np.testing.assert_allclose(got["nc"], C.DROPLETS * got["qc"])
    assert record["applied"] and record["cells_given_cloud"] == 3 and record["read"]["amount"] == ["TCW", "TCWV"]
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("fields, kwargs, start_cloud, word", [
    ({"TCC": 1.0}, {}, 0.0, "no column cloud"),
    (CLOUD, {"wanted": False}, 0.0, "strict"), (CLOUD, {}, 1e-4, "already has cloud")],
    ids=["no amount", "switched off", "cloud by level"])
def test_a_start_is_left_alone(tmp_path, fields, kwargs, start_cloud, word):
    path = start(tmp_path / "init.nc", cloud=start_cloud)
    with Dataset(path) as d:
        before = {name: np.array(d[name][...]) for name in d.variables}
    record = C.place_cloud(path, first_guess(tmp_path / "met", **fields), **kwargs)
    with Dataset(path) as d:
        assert all(np.array_equal(before[name], d[name][...]) for name in before)
    assert not record["applied"] and word in record["reason"]


def test_a_source_without_a_cover_gives_cloud_where_its_column_holds_enough(tmp_path):
    """ECMWF's runs before 20 November 2025 12Z publish the column amounts and no cover."""
    for amount, given in ((40.1, 3), (40.02, 0)):
        path = start(tmp_path / f"init-{amount}.nc")
        record = C.place_cloud(path, first_guess(tmp_path / "met", TCW=amount, TCWV=40.0))
        assert record["applied"] and record["cells_given_cloud"] == given


def test_a_start_without_cloud_ice_is_given_the_variable(tmp_path):
    """rw_mpas_init writes qi and the numbers only for a source with cloud by level: an IFS start on an MPAS suite
    stayed clear, "the start has no qi"."""
    path = start(tmp_path / "init.nc", without=("qi", "nc", "ni"))
    record = C.place_cloud(path, first_guess(tmp_path / "met", TCLW=0.1, TCIW=0.05, LCC=1.0, MCC=1.0, HCC=1.0))
    assert record["applied"] and record["cells_given_cloud"] == 3
    with Dataset(path) as d:
        assert d["qi"].dimensions == d["qv"].dimensions and d["qi"].units == "kg kg^{-1}"
        np.testing.assert_allclose(d["ni"][0], C.CRYSTALS * d["qi"][0])
        assert (d["qc"][0].max(axis=1) > 0).all()


def test_the_columns_rain_falls_below_its_cloud(tmp_path):
    path = start(tmp_path / "init.nc", without=("qi", "nc", "ni"))
    record = C.place_cloud(path, first_guess(tmp_path / "met", TCLW=0.1, TCIW=0.0, TCC=1.0, TCRW=0.4))
    rho = column(**{f"l{LOW}": 0.9})[1]
    with Dataset(path) as d:
        rain, number = np.asarray(d["qr"][0]), np.asarray(d["nr"][0])
    np.testing.assert_allclose((rain * rho * np.diff(FACES)).sum(axis=1), 0.4, rtol=1e-6)
    assert (rain[:, :LOW + 1] > 0).all() and not rain[:, LOW + 1:].any() and ((number > 0) == (rain > 0)).all()
    assert record["read"]["falling"] == ["TCRW"]


@pytest.mark.parametrize("fields, answer", [
    ({"TCLW": 0.1, "TCIW": 0.1, "TCC": 1.0}, True), ({"TCRW": 0.1}, True), ({"TCC": 1.0, "TCW": 1.0}, False),
    ({"TCLW": 0.1, "TCIW": 0.1, "QC": 0.0}, False)])
def test_whether_a_first_guess_has_cloud_for_the_column_only(tmp_path, fields, answer):
    assert C.column_only(first_guess(tmp_path / "met", **fields)) is answer
    assert C.column_only(tmp_path / "no-such-file") is False


def test_the_environment_switch(tmp_path, monkeypatch):
    monkeypatch.setenv(C.ENV, "off")
    assert C.ENV in C.place_cloud(start(tmp_path / "init.nc"), first_guess(tmp_path / "met", **CLOUD))["reason"]


def test_ifs_rows_ask_for_the_cloud_and_the_decoder_reads_it():
    from woof.hex import init_sources as isrc
    table = json.loads((isrc.VTABLE_ROOT / "init-sources.v1.json").read_text(encoding="utf-8"))
    names = {"tcw", "tcwv", "tcc", "tclw", "tciw", "tcrw", "lcc", "mcc", "hcc"}
    rows = {row["id"]: row for row in table["sources"]}
    # The 0.1 degree set is two files a time, and the second one holds the cloud.
    for name, files in (("ifs", 1), ("ifs-gfs-top", 1), ("ifs-0p1", 2)):
        for products in (rows[name]["products"], rows[name]["forecast"]["products"]):
            for product in products[:files]:
                assert names <= {p for clause in product["index"]["select"] for p in clause["param"]}
    assert names <= set(rows["ifs-ens"]["members"]["perturbed"]["index_select"]["param"])
    decoder = (isrc.VTABLE_ROOT / "vtables/Vtable.ECMWF-OD.rw").read_text(encoding="utf-8")
    assert all(f"| {name.upper():<8s} |" in decoder for name in names)
