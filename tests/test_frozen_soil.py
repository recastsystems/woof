"""A source's frozen soil, repaired at the start (woof/ingest/frozen_soil.py)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import woof
from woof.ingest import frozen_soil
from woof.ingest.ruc_soil import preprocess_land_surface_soil

NODES_M = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.00, 1.60, 3.00])
#: Manhattan, Kansas, HRRR 15 Dec 2025 00Z (C); the thermometers had +1.6, +3.6 and +4.3 at 5, 10 and 20 cm.
KANSAS_C = np.array([-7.0, -6.6, -4.4, -3.5, 1.9, 6.0, 8.9, 11.0, 11.8])


@pytest.fixture(autouse=True)
def asked(monkeypatch):
    monkeypatch.setenv(frozen_soil.ENV, "repaired")
    monkeypatch.setattr("woof.numerics.is_strict", lambda: False)  # the suite runs strict


def _hrrr(columns_c, snow_m=0.0):
    """HRRR's native fields on one row of cells, a soil column (C) each."""
    soil = np.stack([np.asarray(c, dtype=np.float32) for c in columns_c], axis=1)[:, None, :] + np.float32(273.15)
    shape = soil.shape[1:]
    snow = np.broadcast_to(np.asarray(snow_m, dtype=np.float64), shape)
    return {"SOILT": soil, "SOILW": np.full(soil.shape, 0.25, dtype=np.float32), "SKINTEMP": soil[0].copy(),
            "LANDSEA": np.ones(shape), "SEAICE": np.zeros(shape), "SNOW": 100.0 * snow, "SNOWH": snow.copy()}


def _repaired(columns_c, **kwargs):
    fields = _hrrr(columns_c, kwargs.pop("snow_m", 0.0))
    out, receipt = frozen_soil.repair_source_frozen_soil(fields, **kwargs)
    return fields, out, receipt


def test_frozen_soil_comes_nearer_to_freezing_and_the_surface_gets_no_more_heat():
    snow = [0.0, 0.05]
    fields, out, receipt = _repaired([KANSAS_C, KANSAS_C - 3.0], snow_m=snow)
    old, new = fields["SOILT"][:, 0] - 273.15, out["SOILT"][:, 0] - 273.15
    assert receipt["row"] == "hrrr" and receipt["cells"] == 2
    line = old[0] + 50.0 * NODES_M[:, None]                              # 0.5 C for each cm under the published surface
    np.testing.assert_array_equal(out["SOILT"][0], fields["SOILT"][0])   # with and without snow
    np.testing.assert_allclose(new, np.where(old < 0.0, np.maximum(old, np.minimum(0.2 * old, line)), old), atol=1e-4)
    assert new[3, 0] == pytest.approx(-2.0, abs=1e-4) and new[4, 1] == pytest.approx(0.2 * old[4, 1], abs=1e-4)
    # No level under the surface is colder than published, unfrozen levels keep their bits, and so does the water.
    assert np.all(out["SOILT"] >= fields["SOILT"]) and out["SOILT"].dtype == fields["SOILT"].dtype
    np.testing.assert_array_equal(out["SOILT"][5:], fields["SOILT"][5:])
    assert out["SOILW"] is fields["SOILW"]


def test_a_start_with_no_frozen_soil_is_the_start_it_was():
    warm = np.array([4.0, 4.1, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
    fields, out, receipt = _repaired([warm])
    assert out is fields and receipt["cells"] == 0


def test_water_sea_ice_and_land_ice_keep_their_temperature():
    fields = _hrrr([KANSAS_C] * 4)
    fields["SEAICE"][0, 1] = 1.0
    out, receipt = frozen_soil.repair_source_frozen_soil(
        fields, landmask=np.array([[1, 1, 0, 1]]), soil_type=np.array([[6, 6, 14, 16]]))
    np.testing.assert_array_equal(out["SOILT"][:, 0, 1:], fields["SOILT"][:, 0, 1:])
    assert receipt["cells"] == 1


def test_only_the_switch_repairs_and_strict_never_does(monkeypatch):
    monkeypatch.setattr("woof.numerics.is_strict", lambda: True)
    fields, out, receipt = _repaired([KANSAS_C])
    assert out is fields and "strict" in receipt["soil_temperature"]
    monkeypatch.delenv(frozen_soil.ENV)
    for strict in (True, False):
        monkeypatch.setattr("woof.numerics.is_strict", lambda strict=strict: strict)
        fields, out, receipt = _repaired([KANSAS_C])
        assert out is fields and receipt is None  # a plain start and its receipt are what they were
    monkeypatch.setenv(frozen_soil.ENV, "published")
    fields, out, receipt = _repaired([KANSAS_C])
    assert out is fields and "as published" in receipt["soil_temperature"]
    monkeypatch.setenv(frozen_soil.ENV, "warm")
    with pytest.raises(ValueError, match="warm"):
        frozen_soil.choice()


def test_the_rows_name_packaged_mappings_and_leave_the_unmeasured_out():
    names = {json.loads(path.read_text(encoding="utf-8"))["name"]
             for path in (Path(woof.__file__).parent / "authorities").glob("*.mapping.json")}
    named = [name for row in frozen_soil.rows() for name in row["mappings"]]
    assert set(named) <= names and len(named) == len(set(named))
    for name in ("ncep-gfs-pgrb2-0p25-canonical-pressure", "noaa-hrrr-alaska-pressure-grib2-native",
                 "noaa-rrfs-ak-pressure-plus-surface-grib2-native", None):
        assert frozen_soil.repair_row(name) is None
    fields = {"SM000007": np.zeros((1, 1)), "ST000007": np.full((1, 1), 260.0)}
    assert frozen_soil.repair_source_frozen_soil(fields) == (fields, None)


def test_a_mapped_source_is_repaired_inside_the_box_measured():
    from woof.ingest.soil_contract import MAPPED_SOIL_TEMPERATURE
    native = _hrrr([KANSAS_C] * 2)
    fields = {MAPPED_SOIL_TEMPERATURE: native["SOILT"], "LANDSEA": native["LANDSEA"]}
    contract = json.loads((Path(woof.__file__).parent / "authorities" / "rw-wps-rap-awip32-grib2.composition.json")
                          .read_text(encoding="utf-8"))["soil_layers"]
    here = SimpleNamespace(latitude=np.array([[40.0, 65.0]]), longitude=np.array([[-95.0, 210.0]]))
    out, receipt = frozen_soil.repair_source_frozen_soil(
        fields, soil_source="noaa-rap-north-america-pressure-grib2-native", soil_layer_contract=contract, context=here)
    assert receipt["row"] == "rap" and receipt["land_cells"] == 1
    np.testing.assert_array_equal(out[MAPPED_SOIL_TEMPERATURE][:, 0, 1], fields[MAPPED_SOIL_TEMPERATURE][:, 0, 1])
    assert out[MAPPED_SOIL_TEMPERATURE][3, 0, 0] > fields[MAPPED_SOIL_TEMPERATURE][3, 0, 0] + 1.0


@pytest.mark.parametrize("scheme", (3, 2, 4))
def test_every_land_model_starts_on_the_repaired_soil(monkeypatch, scheme):
    fields = _hrrr([KANSAS_C, KANSAS_C + 20.0])
    shape = fields["LANDSEA"].shape
    static = dict(soil_type=np.full(shape, 8), landmask=np.ones(shape),
                  deep_soil_temperature=np.full(shape, 285.0))
    new = preprocess_land_surface_soil(fields, sf_surface_physics=scheme, **static)
    monkeypatch.setenv(frozen_soil.ENV, "published")
    old = preprocess_land_surface_soil(fields, sf_surface_physics=scheme, **static)
    warmer = np.asarray(new.soil_temperature) - np.asarray(old.soil_temperature)
    assert new.land_state["frozen_soil"]["cells"] == 1
    at = 3 if scheme == 3 else 0   # RUC's 10 cm, Noah's 5 cm
    assert warmer[at, 0, 0] > (1.0 if scheme == 3 else 0.2) and np.all(warmer[:, 0, 0] >= 0.0)
    for name in ("soil_temperature", "soil_moisture", "liquid_moisture"):
        np.testing.assert_array_equal(np.asarray(getattr(new, name))[..., 1], np.asarray(getattr(old, name))[..., 1])
    np.testing.assert_array_equal(np.asarray(new.soil_moisture), np.asarray(old.soil_moisture))
    np.testing.assert_array_equal(np.asarray(new.tsk), np.asarray(old.tsk))
