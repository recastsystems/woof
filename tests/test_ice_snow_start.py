"""A start's sea ice and lake ice carry the snow the source has on its ice, at the source's density, and none of the land's;
and the sea ice is as thick as the source's."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from woof.ingest import ice_snow
from woof.ingest.cpu_backend import masked_fields_cpu_backend

CHAIN = ("four_pt", "average_4pt")


def _coast():
    """12 x 16 source points: land under 40 mm in the west, ice under 131 mm of snow (330 kg/m3), open water in the east."""
    land = np.zeros((12, 16), dtype=bool)
    land[:, :5] = True
    ice = np.zeros(land.shape)
    ice[:, 5:11] = 0.9
    water = np.where(land, 40.0, np.where(ice > 0, 131.0, 0.0))
    return land, {"SEAICE": np.where(land, np.nan, ice), "SNOW": water, "SNOWH": water / np.where(land, 200.0, 330.0)}


def _target():
    y, x = np.meshgrid(np.arange(1.25, 10.0, 0.5), np.arange(0.4, 14.5, 0.3), indexing="ij")
    land = x < 5.3   # the model's coast runs a third of a source cell farther out than the source's
    ice = np.where(~land & (x < 11.0), 0.8, 0.0)
    return y, x, land, {"XICE": ice, "SNOW": np.where(land, 40.0, 0.0), "SNOWH": np.where(land, 0.2, 0.0)}


def test_ice_takes_the_snow_of_the_ice_and_nothing_else_changes(monkeypatch):
    monkeypatch.setattr("woof.numerics.peek", lambda: "fast")
    source_land, source = _coast()
    y, x, land, mapped = _target()
    call = dict(source_land=source_land, target_land=land, target_y=y, target_x=x, chain=CHAIN,
                native=masked_fields_cpu_backend())
    out = ice_snow.taken(source, mapped, **call)
    on_ice = mapped["XICE"] > 0
    # Beside the coast too: 131 mm at 330 kg/m3, not a mean with the land's 40 mm at 200.
    np.testing.assert_allclose(out["SNOW"][on_ice], 131.0, rtol=1e-6)
    np.testing.assert_allclose(out["SNOW"][on_ice] / out["SNOWH"][on_ice], 330.0, rtol=1e-6)
    for name in ("SNOW", "SNOWH"):
        np.testing.assert_array_equal(out[name][~on_ice], mapped[name][~on_ice].astype(np.float32))
    assert ice_snow.taken({k: v for k, v in source.items() if k != "SEAICE"}, mapped, **call) == {}
    assert ice_snow.taken(source, mapped, **call, policy="wrf_compat") == {}
    monkeypatch.setattr("woof.numerics.peek", lambda: "strict")
    assert ice_snow.taken(source, mapped, **call) == {}


@pytest.mark.parametrize("mode", ("fast", "strict"))
def test_a_start_from_a_latitude_longitude_source(monkeypatch, mode):
    from woof.ingest.grib import Era5Snapshot
    from woof.ingest.horiz import interpolate_era5_to_lambert
    from woof.static.lambert import LambertGrid

    monkeypatch.setattr("woof.numerics.peek", lambda: mode)
    source_land, source = _coast()
    latitude, longitude = np.linspace(60.0, 65.5, 12), np.linspace(266.0, 273.5, 16)
    flat = np.ones((1, 12, 16))
    def snapshot(**more):
        return Era5Snapshot(
            valid_time=datetime(2025, 12, 10, 12), levels_hpa=np.array([1000.0]), latitude=latitude, longitude=longitude,
            fields={"T": 260.0 * flat, "LANDSEA": source_land.astype(float), "SKINTEMP": np.full((12, 16), 262.0), **source, **more})

    grid = LambertGrid(ref_lat=62.7, ref_lon=-90.3, truelat1=62.7, truelat2=62.7, stand_lon=-90.3, dx=9000.0, dy=9000.0,
                       e_we=37, e_sn=37)
    mapped = interpolate_era5_to_lambert(snapshot(), grid, backend="cpu").fields
    ice = (np.asarray(mapped["XICE"]) > 0.0) & (np.asarray(mapped["LANDSEA"]) == 0.0)
    assert ice.sum() > 100
    np.testing.assert_allclose(np.asarray(mapped["SNOW"])[ice], 131.0 if mode == "fast" else 0.0, rtol=1e-6)
    assert "ICETK" not in mapped
    thick = np.where(source_land, 1.5, np.where(source["SEAICE"] > 0, 0.25, 0.0))
    mapped = interpolate_era5_to_lambert(snapshot(ICETK=thick), grid, backend="cpu").fields
    if mode == "strict":   # WRF's ice has no thickness of its own
        assert "ICETK" not in mapped
        return
    # The ice of the source alone gives it: neither the 0 of open water nor the lake ice under "land" is in the mean.
    np.testing.assert_allclose(np.asarray(mapped["ICETK"])[ice], 0.25, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(mapped["ICETK"])[~ice], 0.0)


def test_every_source_that_publishes_the_thickness_is_read_for_it():
    """Sea ice from a GFS analysis has the thickness of that analysis, whichever model the start is from."""
    import json
    from pathlib import Path

    from woof import fetch_routes, mapped_source

    folder = Path(mapped_source.__file__).with_name("authorities")
    lent, own = set(), set()
    for path in folder.glob("rw-wps-*.mapping.json"):
        fields = json.loads(path.read_text(encoding="utf-8"))["fields"]
        field = fields.get("sea_ice_thickness")
        if field is None:
            continue
        name = path.name[len("rw-wps-"):-len(".mapping.json")]
        assert field["units"] == {"source": "m", "target": "m"}
        assert field["missing"] == fields["sea_ice_fraction"]["missing"], name
        if field.get("provider") == "composition_bound":
            lent.add(name)
            bound = json.loads((folder / f"rw-wps-{name}.composition.json").read_text(encoding="utf-8"))["field_sources"]
            assert any({"sea_ice_fraction", "sea_ice_thickness"} <= set(row["fields"]) for row in bound.values()), name
        else:
            own.add(name)
            (selector,) = field["selectors"]
            assert (selector["discipline"], selector["category"], selector["parameter"]) == (10, 2, 1)
            assert field["optional"] is True   # a file from before the record still starts, at 1 m
    assert own == {"gdas-pgrb2-0p25-grib2", "gfs-pressure-grib2", "gefs-ensemble-grib2", "icon-global-grib2",
                   "icon-d2-grib2", "gdas-pgrb2-donor", "earth2-gdas-donor"}
    assert lent == {"ecmwf-open-data-oper-grib2", "ecmwf-ens-open-grib2", "aifs-single-grib2", "aigfs-gdas-hybrid-grib2",
                    "aigefs-member-hybrid-grib2", "hafs-pressure-grib2", "icon-eu-regular-grib2"}
    for source in fetch_routes.route_ids():
        for donor in fetch_routes.route_for(source).donors:
            select = (donor.records or {}).get("select", ())
            if any("ICEC" in names for names, _level in select):
                assert ["ICEC|ICETK", "surface"] in [list(clause) for clause in select], source


@pytest.mark.parametrize("mode,left", (("fast", 0.0), ("strict", 9.0)))
def test_ice_under_the_models_threshold_leaves_no_snow_on_the_water(monkeypatch, mode, left):
    from woof.ingest.soil import preprocess_noah_soil

    monkeypatch.setattr("woof.numerics.peek", lambda: mode)
    shape = (2, 3)
    layers = {name: np.full(shape, 270.0) for name in ("ST000007", "ST007028", "ST028100", "ST100289")}
    layers.update({name: np.full(shape, 0.3) for name in ("SM000007", "SM007028", "SM028100", "SM100289")})
    state = preprocess_noah_soil(
        {**layers, "LANDSEA": np.array([[1.0, 0.0, 0.0]] * 2), "SKINTEMP": np.full(shape, 265.0), "XICE": np.array([[0.0, 0.3, 0.9]] * 2),
         "SNOW": np.full(shape, 9.0), "SNOWH": np.full(shape, 0.03)},
        soil_type=np.full(shape, 6), landmask=np.array([[1.0, 0.0, 0.0]] * 2), deep_soil_temperature=np.full(shape, 275.0),
        water_temperature=np.full(shape, 272.0))
    np.testing.assert_array_equal(state.snow_water, [[9.0, left, 9.0]] * 2)


def _with_column(source, land):
    """RUC's ice column under the ice; warm ground of a lake another model holds at one ice point; 285 K on land."""
    depth = ice_snow.COLUMN_DEPTHS_M[:, None, None]
    ice = 262.0 + (271.4 - 262.0) * (depth / 3.0) ** 0.5
    column = np.where(land, 285.0, np.where(source["SEAICE"] > 0, ice, 275.0))
    column[:, 6, 8] = 290.0
    return {**source, "SOILT": column}


@pytest.mark.parametrize("mode", ("fast", "strict"))
def test_ice_starts_with_the_temperatures_of_the_sources_ice(monkeypatch, mode):
    monkeypatch.setattr("woof.numerics.peek", lambda: mode)
    source_land, source = _coast()
    source = _with_column(source, source_land)
    y, x, land, mapped = _target()
    call = dict(source_land=source_land, target_land=land, target_y=y, target_x=x, chain=CHAIN,
                native=masked_fields_cpu_backend())
    out = ice_snow.column(source, mapped, temperature="SOILT", **call)
    if mode == "strict":
        assert out == {}
        return
    column, on_ice = out[ice_snow.COLUMN], mapped["XICE"] > 0
    want = source["SOILT"][:, 2, 7]
    # The stale lake column gives nothing: its cells take the ice round it.
    np.testing.assert_allclose(column[:, on_ice], np.broadcast_to(want[:, None], column[:, on_ice].shape), atol=2e-4)
    assert not column[:, ~on_ice].any()
    # GFS's four layers are no depths of its ice, and a source with none gives none.
    assert ice_snow.column({**source, "SOILT": source["SOILT"][:4]}, mapped, temperature="SOILT", **call) == {}
    assert ice_snow.column({**source, "SOILT": np.full((9, 12, 16), 290.0)}, mapped, temperature="SOILT", **call) == {}


@pytest.mark.parametrize("scheme, layers", ((3, 9), (2, 4), (4, 4), (1, 5)))
def test_each_land_model_takes_them_at_its_own_depths(scheme, layers):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class State:
        soil_temperature: np.ndarray
        sea_ice_cells: np.ndarray
        level_depths: np.ndarray

    start = np.full((layers, 2, 2), 250.0, np.float32)
    ice = np.array([[True, True], [False, True]])
    given = np.zeros((9, 2, 2), np.float32)
    given[:, 0, 0] = given[:, 1, 0] = 262.0 + 3.0 * ice_snow.COLUMN_DEPTHS_M     # a line in depth
    out = ice_snow.with_column(State(start, ice, ice_snow.COLUMN_DEPTHS_M), {ice_snow.COLUMN: given}, scheme).soil_temperature
    depths = {3: ice_snow.COLUMN_DEPTHS_M, 1: None}.get(scheme, (np.arange(layers) + 0.5) * 3.0 / layers)
    want = 250.0 if depths is None else 262.0 + 3.0 * depths
    np.testing.assert_allclose(out[:, 0, 0], want, atol=1e-4)
    assert (out[:, [0, 1, 1], [1, 0, 1]] == 250.0).all()     # no temperatures there, or no ice


def test_only_a_source_on_rucs_own_levels_gives_its_ice_temperatures():
    """ICON has nine levels too: other depths, and over ice the water under it."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import woof

    def contracts(value):
        if isinstance(value, dict):
            if "source_nodes" in value:
                yield value
            for inner in value.values():
                yield from contracts(inner)

    given = np.broadcast_to(np.linspace(262.0, 271.0, 9, dtype=np.float32)[:, None, None], (9, 2, 2))
    took = {}
    for path in sorted((Path(woof.__file__).parent / "authorities").glob("*.composition.json")):
        for contract in contracts(json.loads(path.read_text(encoding="utf-8"))):
            state = SimpleNamespace(soil_temperature=np.full((9, 2, 2), 250.0, np.float32))
            took[path.name] = ice_snow._on_ruc_levels(contract)
            if not took[path.name]:
                assert ice_snow.with_column(state, {ice_snow.COLUMN: given}, 3, contract) is state
    assert {name for name, ruc in took.items() if not ruc} == {
        "rw-wps-icon-d2-grib2.composition.json", "rw-wps-icon-eu-regular-grib2.composition.json",
        "rw-wps-icon-global-grib2.composition.json"}
    assert took["rw-wps-hrrr-prs-grib2.composition.json"] and took["rw-wps-rap-native-grib2.composition.json"]
    assert ice_snow._on_ruc_levels(None) and not ice_snow._on_ruc_levels({"source_layers": []})
