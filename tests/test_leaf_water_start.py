"""The source's own water on the leaves starts the land model (woof.ingest.leaf_water)."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest import leaf_water
from woof.ingest.leaf_water import FIELDS, SOURCE_FIELD, WPS_FIELD

SOURCE = np.array([[0.2, 5.0, 0.3, 0.3], [0.0, 0.2, 0.2, 0.2]])


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(leaf_water, "_exact", lambda: False)


def _driver(scheme):
    """Forest, forest, bare ground, sea / forest, sea ice, 0.5 % cover, forest at 263 K."""
    from woof.core.noah import GEN

    gen = np.zeros(len(GEN))
    gen[GEN["cmcmax"]] = 5.0e-4
    fields = {
        "canwat": np.zeros((2, 4), np.float32), "canliqxy": np.zeros((2, 4), np.float32),
        "canicexy": np.zeros((2, 4), np.float32),
        "vegfra": np.array([[80.0, 80.0, 0.0, 80.0], [80.0, 80.0, 0.5, 80.0]]),
        "shdmax": np.array([[90.0, 90.0, 0.0, 90.0], [90.0, 90.0, 0.5, 90.0]]),
        "lai": np.full((2, 4), 4.0), "xsaixy": np.array([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, -1.0e36]]),
        "xland": np.array([[1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0]]),
        "xice": np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "tvxy": np.array([[290.0, 290.0, 290.0, 290.0], [290.0, 290.0, 290.0, 263.0]]),
        "ivgtyp": np.full((2, 4), 4),
    }
    return SimpleNamespace(
        fields=fields, noah_params=SimpleNamespace(gen=gen),
        noahmp_params=SimpleNamespace(land_options={"dveg": 4}, veg_value=lambda name, kind: 0.1))


def _seed(scheme, fields=None):
    driver = _driver(scheme)
    receipt = leaf_water.seed(driver, SimpleNamespace(sf_surface_physics=scheme),
                              {SOURCE_FIELD: SOURCE} if fields is None else fields)
    return driver.fields, receipt


@pytest.mark.parametrize("scheme, most, thin", [
    (2, 0.5, 0.2),              # Noah: CMCMAX
    (3, 0.5, 0.0),              # RUC: 0.5 mm where plants cover more than 1 %
    (4, 0.9 * 0.1 * 5.0, None),  # Noah-MP: the year's largest cover x CH2OP x (LAI + SAI)
    (7, 0.2 * 4.0, None),       # Pleim-Xiu: 0.2 mm a unit of leaf
    (8, 0.1 * 4.0, 0.2),        # SSiB: 0.1 mm a unit of leaf
])
def test_the_leaves_take_the_sources_water_up_to_the_schemes_largest_store(scheme, most, thin):
    fields, receipt = _seed(scheme)
    water = fields["canwat"]
    assert water[0, 0] == pytest.approx(0.2) and water[0, 1] == pytest.approx(most)
    assert water[0, 3] == 0.0 and water[1, 1] == 0.0, "none over the sea and on sea ice"
    assert water[0, 2] == 0.0, "none where nothing grows"
    if thin is not None:
        assert water[1, 2] == pytest.approx(thin)
    assert receipt["field"] == SOURCE_FIELD and receipt["cells_held"] >= 1


def test_noahmp_splits_the_water_by_the_leaves_temperature():
    fields, _ = _seed(4)
    assert fields["canicexy"][1, 3] == pytest.approx(0.2) and fields["canliqxy"][1, 3] == 0.0
    assert fields["canliqxy"][0, 0] == pytest.approx(0.2) and fields["canicexy"][0, 0] == 0.0
    np.testing.assert_allclose(fields["canliqxy"] + fields["canicexy"], fields["canwat"])


def test_a_source_without_it_starts_dry_and_slab_has_no_store():
    fields, receipt = _seed(2, fields={"SNOW": SOURCE})
    assert receipt is None and not fields["canwat"].any()
    fields, receipt = _seed(1)
    assert receipt is None and not fields["canwat"].any()


@pytest.mark.parametrize("scheme, name, taken", [
    (3, WPS_FIELD, True), (2, WPS_FIELD, False), (4, WPS_FIELD, False), (7, WPS_FIELD, False), (3, SOURCE_FIELD, False)])
def test_exact_runs_keep_what_wrf_keeps(monkeypatch, scheme, name, taken):
    """WRF: Noah, Pleim-Xiu and Noah-MP zero it in their start, RUC keeps the one WPS makes, unbounded."""
    monkeypatch.setattr(leaf_water, "_exact", lambda: True)
    fields, receipt = _seed(scheme, fields={name: SOURCE})
    assert (receipt is not None) is taken
    assert fields["canwat"][0, 1] == (5.0 if taken else 0.0)


@pytest.mark.parametrize("values", [np.full((2, 4), 250.0), np.full((2, 4), -1.0)])
def test_a_record_that_is_no_leaf_water_is_refused(values):
    with pytest.raises(ValueError, match="not water on leaves"):
        _seed(2, fields={SOURCE_FIELD: values})
    with pytest.raises(ValueError, match="shape"):
        _seed(2, fields={SOURCE_FIELD: values[:1]})


def test_every_route_carries_the_field():
    """The bridges, the subsets, the mapped rows and the prepared cache all name it."""
    from woof.fetch import IDX_ASKED_WITH, NCEP_IDX_NAMES
    from woof.ingest.horiz import _LAND_FIELDS
    from woof.ingest.native_supplements import OPTIONAL_SURFACE_FIELDS, gate_leaf_water
    from woof.ingest.prepared_cache import _MET_OPTIONAL
    from woof.mapped_source import REGULAR_SNAPSHOT_LEGACY_NAMES
    from tools import download_gfs_native_subset as gfs, download_hrrr_native_subset as hrrr

    assert set(FIELDS) <= _MET_OPTIONAL and set(FIELDS) <= _LAND_FIELDS
    assert (REGULAR_SNAPSHOT_LEGACY_NAMES["canopy_water"], REGULAR_SNAPSHOT_LEGACY_NAMES["canopy_water_wps"]) == (
        SOURCE_FIELD, WPS_FIELD)
    assert gate_leaf_water({"leaf_water": "CNWAT=kg m-2"}) == (SOURCE_FIELD,) and gate_leaf_water({}) == ()
    assert SOURCE_FIELD not in OPTIONAL_SURFACE_FIELDS, "those are counted at every hour"
    with pytest.raises(ValueError, match="CNWAT in kg m-2"):
        gate_leaf_water({"leaf_water": "CNWAT=mm"})
    assert ("CNWAT", "surface") in hrrr.OPTIONAL_SURFACE_FIELDS
    assert gfs.companion_record_levels()["CNWAT"] == {"surface"} and "var_CNWAT" in gfs.nomads_variables()
    assert NCEP_IDX_NAMES[(2, 0, 13)] == NCEP_IDX_NAMES[(2, 0, 196)] == "CNWAT" and "CNWAT" in IDX_ASKED_WITH


def test_the_mapped_sources_that_publish_it_bind_it():
    import json
    from pathlib import Path

    import woof
    from woof.mapped_source import load_mapping

    root = Path(woof.__file__).parent / "authorities"
    held = {}
    for path in root.glob("rw-wps-*.mapping.json"):
        for role in ("canopy_water", "canopy_water_wps"):
            row = json.loads(path.read_text(encoding="utf-8")).get("fields", {}).get(role)
            if row is not None:
                assert row["units"] == {"source": "kg m-2", "target": "kg m-2"}
                # The decoder's own reading: 2/0/196 is NCEP's local code and has to name its table.
                assert role in load_mapping(path)["fields"]
                held[path.name.split(".")[0][len("rw-wps-"):]] = role
    assert {name for name, role in held.items() if role == "canopy_water_wps"} == {
        "nam218-analysis-grib2", "nam218-forecast-grib2", "narr-221-grib1"}, "the ones WPS's own tables find"
    assert {"gfs-pressure-grib2", "gdas-pgrb2-0p25-grib2", "gefs-ensemble-grib2", "hrrr-prs-grib2", "hrrr-ak-prs-grib2",
            "hrrr-native-grib2", "rap-native-grib2", "rap-wrfnat-grib2", "rrfs-prslev-2dfld-grib2"} <= set(held)


@pytest.mark.parametrize("mode", ("fast", "strict"))
def test_a_coastal_cell_takes_it_from_the_land_alone(monkeypatch, mode):
    """The water beside a coast has none to give and does not thin the land's; under strict, WPS's own CANWAT row."""
    from datetime import datetime

    from woof.ingest.grib import Era5Snapshot
    from woof.ingest.horiz import interpolate_era5_to_lambert
    from woof.static.lambert import LambertGrid

    monkeypatch.setattr("woof.numerics.peek", lambda: mode)
    latitude, longitude = np.arange(61.0, 64.0, 0.25), np.arange(-92.0, -88.0, 0.25)
    shape = (latitude.size, longitude.size)
    land = np.zeros(shape, bool)
    land[:, :8] = True
    wet = np.where(land, 0.4, 0.0)
    snapshot = Era5Snapshot(
        valid_time=datetime(2026, 1, 24, 12), levels_hpa=np.array([1000.0]), latitude=latitude, longitude=longitude,
        fields={"T": np.full((1, *shape), 260.0), "LANDSEA": land.astype(float), "SKINTEMP": np.full(shape, 262.0),
                SOURCE_FIELD: wet, WPS_FIELD: wet})
    grid = LambertGrid(ref_lat=62.4, ref_lon=-90.1, truelat1=62.4, truelat2=62.4, stand_lon=-90.1, dx=9000.0, dy=9000.0,
                       e_we=19, e_sn=19)
    out = interpolate_era5_to_lambert(snapshot, grid, backend="cpu").fields
    on_land = np.asarray(out["LANDSEA"]) > 0.5
    assert 50 < on_land.sum() < on_land.size - 50
    for name in FIELDS:
        water = np.asarray(out[name])
        if mode == "strict" and name == WPS_FIELD:
            assert ((water > 0.01) & (water < 0.39)).any(), "four_pt runs across the coast"
        else:
            np.testing.assert_allclose(water[on_land], 0.4, rtol=1e-6)
            assert not water[~on_land].any()


def test_a_met_em_files_own_water_reaches_the_start(monkeypatch):
    """metgrid's CANWAT was read past, so RUC's leaves started dry where WRF's keep it."""
    from woof.ingest import metem, ruc_soil
    from woof.metem_forecast import metgrid_soil

    assert WPS_FIELD in metem._OPTIONAL_2D
    shape = (4, 4)
    ones = np.ones(shape, np.float32)
    names = ("000007", "007028", "028100", "100289")
    soil = {"SOIL_LAYERS": np.array([7.0, 28.0, 100.0, 289.0]), "ST": np.full((4,) + shape, 285.0, np.float32),
            "SM": np.full((4,) + shape, 0.3, np.float32)}
    for k, name in enumerate(names):
        soil["ST" + name], soil["SM" + name] = soil["ST"][k], soil["SM"][k]
    statics = {"LANDSEA": ones, "SKINTEMP": 285.0 * ones, "LANDMASK": ones, "LU_INDEX": ones, "SCT_DOM": 3.0 * ones,
               "SOILTEMP": 288.0 * ones, "HGT_M": 0.0 * ones, "SNOALB": 50.0 * ones,
               "GREENFRAC": np.ones((12,) + shape, np.float32), "CANWAT": 0.25 * ones}
    case = SimpleNamespace(statics=statics, shape=shape, attributes={f"FLAG_{n}": 1 for n in soil if n[2:].isdigit()},
                           source_orography=None, soil=soil, variable_units={name: "" for name in soil},
                           path=SimpleNamespace(name="met_em.d01.nc"), snapshot=SimpleNamespace(fields={}))
    seen = {}

    def keep(fields, **_options):
        seen.update(fields)
        raise InterruptedError

    monkeypatch.setattr(ruc_soil, "preprocess_land_surface_soil", keep)
    with pytest.raises(InterruptedError):
        metgrid_soil(case, SimpleNamespace(sf_surface_physics=3, num_soil_layers=9, rdlai2d=False),
                     fractional_seaice=False)
    assert np.all(seen["CANWAT"] == np.float32(0.25))


def _hour(root, hour):
    return root / f"atmosphere-f{hour:02d}" / "CNWAT.f32le"


@pytest.mark.parametrize("held", [(0,), (0, 1), (1,)])
def test_an_hrrr_hour_after_the_start_may_lack_the_leaves_water(tmp_path, monkeypatch, held):
    """It stopped a run already streaming: "selected inventory does not exactly equal the first series frame"."""
    import sys

    from woof.ingest.hrrr import load_hrrr_native_window
    from tests.test_initial_pblh_from_source import _bridge_with_pblh, _hash, _seal_root
    from tools import seal_hrrr_native_bridge as seal

    def declare(root):
        with (root / "gate.txt").open("a") as gate:
            gate.write("leaf_water\tCNWAT=kg m-2\n")
        for hour in held:
            np.full((1, 1), 0.3 + hour, "<f4").tofile(_hour(root, hour))

    root = tmp_path / "loaded"
    _bridge_with_pblh(root)
    declare(root)
    sums = root / "SHA256SUMS"
    sums.write_text("".join(f"{_hash(path)}  ./{path.relative_to(root).as_posix()}\n" for path in sorted(
        path for path in root.rglob("*") if path.is_file() and path != sums)))
    (tmp_path / "seal").mkdir()
    sealed, args = _seal_root(tmp_path / "seal", with_pblh=True)
    declare(sealed)
    monkeypatch.setattr(sys, "argv", ["seal_hrrr_native_bridge.py", *args])
    if 0 not in held:       # declared, and the start's own is not there
        with pytest.raises(ValueError, match="atmosphere-f00 has 23 payloads, expected 24"):
            seal.main()
        with pytest.raises(ValueError, match="leaf water payload is not bound"):
            load_hrrr_native_window(root, 0, expected_manifest_sha256=_hash(sums))
        return
    seal.main()
    for hour in (0, 1):
        fields = load_hrrr_native_window(root, hour, expected_manifest_sha256=_hash(sums)).fields
        assert (SOURCE_FIELD in fields) == (hour in held)
    assert float(load_hrrr_native_window(root, 0, expected_manifest_sha256=_hash(sums)).fields[SOURCE_FIELD][0, 0]
                 ) == pytest.approx(0.3)


@pytest.mark.parametrize("held", [True, False])
def test_an_hour_added_to_a_bridge_may_have_the_leaves_water_or_not(tmp_path, held):
    from tests.test_prepare_hrrr_wrf import _fake_sealed_bridge
    from tools import prepare_hrrr_wrf as prepare

    roots = {}
    for name, hours in (("prior", [0, 1]), ("suffix", [1, 2])):
        root = roots[name] = _fake_sealed_bridge(tmp_path / name, hours)
        with (root / "gate.txt").open("a") as gate:
            gate.write("leaf_water\tCNWAT=kg m-2\n")
        for hour in (hours if held else hours[:1]):
            _hour(root, hour).write_bytes(b"water")
        sums = root / "SHA256SUMS"
        sums.write_text("".join(f"{prepare._sha256(path)}  ./{path.relative_to(root).as_posix()}\n" for path in sorted(
            path for path in root.rglob("*") if path.is_file() and path != sums)))
    merged = tmp_path / "merged"
    prepare._bridge_manifest_extension(predecessor=roots["prior"], suffix=roots["suffix"], output=merged,
                                       old_hours=[0, 1], new_hours=[0, 1, 2])
    assert _hour(merged, 0).is_file() and _hour(merged, 2).is_file() == held
