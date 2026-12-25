"""A roster member's anomaly on mapped fields: zero in zero out, the pair's mean, caps, humidity, times."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pytest

from woof.ensemble import roster as R
from woof.ensemble.roster_anomaly import MemberAnomaly


@dataclass(frozen=True)
class Met:
    valid_time: datetime
    levels_hpa: np.ndarray
    fields: dict = field(default_factory=dict)
    source_levels: str | None = None


NY, NX = 12, 15
LAT = np.linspace(26.0, 32.0, NY)[:, None] * np.ones((1, NX))
LON = np.linspace(-84.0, -76.0, NX)[None, :] * np.ones((NY, 1))


def _store(tmp_path, delta):
    """Two members around a mean; member p02 = mean + delta(plane) for every plane, p01 = mean - delta."""
    lat = np.arange(20.0, 40.01, 0.5)
    lon = np.arange(-92.0, -66.99, 0.5)
    planes = R.plane_index()
    count = max(value.stop for value in planes.values())
    base = np.zeros((count, lat.size, lon.size), dtype=np.float32)
    base[planes["SPFH"]] = 0.008
    files = {}
    leads = (6, 12)
    for member, sign in (("p01", -1.0), ("p02", 1.0), ("mean", 0.0)):
        for lead in leads:
            array = base.copy()
            for key, value in delta.items():
                array[planes[key]] += sign * value * (lead / 6.0)
            path = tmp_path / member / f"f{lead:03d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
            files[f"{member}/f{lead:03d}.npy"] = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {"schema": R.DONOR_SCHEMA, "source": "gefs", "cycle": "2026-10-15T06", "members": ["p01", "p02"],
                "leads": list(leads), "grid": {"latitude": lat.tolist(), "longitude": lon.tolist()},
                "levels_hpa": list(R.GEFS_LEVELS_HPA),
                "planes": {key: [value.start, value.stop] for key, value in planes.items()},
                "units": R.UNITS, "files": files}
    (tmp_path / "donor.json").write_text(json.dumps(document), encoding="utf-8")
    return tmp_path / "donor.json"


def _met(hour=12, *, hybrid=False, humidity="SPFH"):
    levels = np.array([2001.0, 1000.0, 850.0, 500.0, 250.0, 70.0])
    k = levels.size
    rng = np.random.default_rng(hour)
    fields = {"TT": (280.0 + rng.normal(size=(k, NY, NX))).astype(np.float32),
              "UU": rng.normal(size=(k, NY, NX + 1)).astype(np.float32),
              "VV": rng.normal(size=(k, NY + 1, NX)).astype(np.float32),
              "GHT": (np.arange(k)[:, None, None] * 1000.0 + np.zeros((k, NY, NX))).astype(np.float32),
              "PSFC": np.full((NY, NX), 100500.0, dtype=np.float32),
              "T2": np.full((NY, NX), 290.0, dtype=np.float32),
              "U10": np.zeros((NY, NX + 1), dtype=np.float32), "V10": np.zeros((NY + 1, NX), dtype=np.float32),
              "QC": rng.random(size=(k, NY, NX)).astype(np.float32),
              "SOILM": rng.random(size=(4, NY, NX)).astype(np.float32),
              "SKINTEMP": np.full((NY, NX), 299.0, dtype=np.float32)}
    if humidity == "SPFH":
        fields["SPFH"] = np.full((k, NY, NX), 0.004, dtype=np.float32)
        fields["Q2"] = np.full((NY, NX), 0.01, dtype=np.float32)
    else:
        fields["RH"] = np.full((k, NY, NX), 50.0, dtype=np.float32)
        fields["RH2"] = np.full((NY, NX), 60.0, dtype=np.float32)
    if hybrid:
        fields["PRES"] = (np.linspace(100000.0, 20000.0, k)[:, None, None] * np.ones((1, NY, NX))).astype(np.float32)
    return Met(datetime(2026, 10, 15, hour, tzinfo=timezone.utc), levels, fields)


START = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
DELTA = {"TT": 1.0, "UU": 2.0, "VV": -1.5, "GHT": 10.0, "SPFH": 0.0005, "PSFC": 150.0, "T2": 0.5,
         "Q2": 0.0004, "U10": 1.0, "V10": 0.5}


def _anomaly(tmp_path, sign=1, scale=1.0, at=("start", "boundaries"), delta=DELTA, name="a"):
    donor = _store(tmp_path / f"donor-{name}", delta)
    return MemberAnomaly(R.write_member_anomaly(donor, "p02", sign, scale, tmp_path / name / "anomaly.json", at=at))


def test_scale_zero_gives_the_mapped_fields_untouched(tmp_path):
    met = _met()
    assert _anomaly(tmp_path, scale=0.0).apply(met, LAT, LON, start_time=START) is met


def test_the_pair_mean_is_the_centre_and_untouched_fields_stay_byte_equal(tmp_path):
    met = _met(hybrid=True)
    plus = _anomaly(tmp_path, 1, name="plus").apply(met, LAT, LON, start_time=START)
    minus = _anomaly(tmp_path, -1, name="minus").apply(met, LAT, LON, start_time=START)
    for key in ("TT", "UU", "VV", "GHT", "PSFC", "T2", "SPFH", "U10", "V10"):
        centre = met.fields[key].astype(np.float64)
        mean = (plus.fields[key].astype(np.float64) + minus.fields[key].astype(np.float64)) / 2
        scale = max(1.0, float(np.abs(centre).max()))
        assert np.max(np.abs(mean - centre)) / scale < 1e-6, key
        assert not np.array_equal(plus.fields[key], met.fields[key]), key
    for key in ("QC", "SOILM", "SKINTEMP"):
        assert plus.fields[key] is met.fields[key] and minus.fields[key] is met.fields[key]
    # The start (12Z) is the donor's f006 knot: +1 K below 100 hPa, the surface level included.
    assert np.allclose(plus.fields["TT"][1] - met.fields["TT"][1], 1.0, atol=1e-4)
    assert np.allclose(plus.fields["TT"][0] - met.fields["TT"][0], 1.0, atol=1e-4)
    # On isobaric levels the 70 hPa level is inside the 100-50 hPa taper.
    isobaric = _met()
    tapered = _anomaly(tmp_path, 1, name="iso").apply(isobaric, LAT, LON, start_time=START)
    taper = np.log(7000.0 / 5000.0) / np.log(2.0)
    assert np.allclose(tapered.fields["TT"][-1] - isobaric.fields["TT"][-1], 1.0 * taper, atol=1e-3)
    # a terrain-following column follows its surface pressure
    assert np.allclose(plus.fields["PRES"][0] / met.fields["PRES"][0], (100500.0 + 150.0) / 100500.0, rtol=1e-6)


def test_a_pressure_level_source_stays_isobaric_through_the_anomaly(tmp_path):
    """RRFS and HRRR pressure levels carry a flat PRES.  Scaled with a surface
    that varies it is flat no longer, so the member's snapshot says it is
    isobaric and the initializer keeps real.exe's column assembly
    (woof.ingest.real.source_column_assembly; read off the scaled PRES, a
    real RRFS member's start was refused).  The member's fields are as before."""
    met = _met(hybrid=True)
    psfc = (100500.0 - 400.0 * np.arange(NX)[None, :] + np.zeros((NY, 1))).astype(np.float32)
    met = Met(met.valid_time, met.levels_hpa, {**met.fields, "PSFC": psfc})
    plus = _anomaly(tmp_path, 1, name="iso").apply(met, LAT, LON, start_time=START)
    assert plus.source_levels == "isobaric"
    assert max(float(plane.max() - plane.min()) for plane in plus.fields["PRES"]) > 1.0
    assert np.allclose(plus.fields["PRES"] / met.fields["PRES"], (psfc + 150.0) / psfc, rtol=1e-6)
    # A terrain-following PRES is left for the initializer to read.
    sigma = np.linspace(1.0, 0.2, met.levels_hpa.size)[:, None, None]
    terrain = Met(met.valid_time, met.levels_hpa,
                  {**met.fields, "PRES": (sigma * psfc[None]).astype(np.float32)})
    assert _anomaly(tmp_path, 1, name="tf").apply(terrain, LAT, LON, start_time=START).source_levels is None


def test_the_increment_is_linear_in_time_between_donor_knots(tmp_path):
    anomaly = _anomaly(tmp_path)
    planes = R.plane_index()
    at_15 = anomaly.donor_increment(datetime(2026, 10, 15, 15, tzinfo=timezone.utc))
    assert at_15[planes["TT"]].max() == pytest.approx(1.5)
    for hour in (9, 19):
        with pytest.raises(ValueError, match="do not hold"):
            anomaly.donor_increment(datetime(2026, 10, 15, hour, tzinfo=timezone.utc))


def test_a_start_only_row_leaves_the_boundaries_alone(tmp_path):
    anomaly = _anomaly(tmp_path, at=("start",))
    base = _met()
    edge = Met(datetime(2026, 10, 15, 13, tzinfo=timezone.utc), base.levels_hpa, base.fields)
    assert anomaly.apply(edge, LAT, LON, start_time=START) is edge
    assert anomaly.apply(base, LAT, LON, start_time=START) is not base
    boundaries = _anomaly(tmp_path, at=("boundaries",), name="b")
    start = _met()
    assert boundaries.apply(start, LAT, LON, start_time=START) is start


def test_a_field_capped_at_too_many_points_refuses_the_member(tmp_path):
    anomaly = _anomaly(tmp_path, delta={**DELTA, "UU": 16.0}, name="cap")   # 16 m/s at the start > 15 m/s
    with pytest.raises(ValueError, match="UU is capped"):
        anomaly.apply(_met(), LAT, LON, start_time=START)


def test_moisture_stays_within_zero_and_saturation_and_a_wet_donor_is_refused(tmp_path):
    dry = _anomaly(tmp_path, -1, delta={**DELTA, "SPFH": 0.0045}, name="dry")      # -4.5 g/kg on 4 g/kg
    with pytest.raises(ValueError, match="humidity clipped"):
        dry.apply(_met(), LAT, LON, start_time=START)
    refused = json.loads(dry.receipt_path().read_text())["times"][-1]
    assert refused["refused"] and refused["moisture_clipped_share_max_level"] == 1.0
    assert refused["moisture_detail"][0]["levels"][1]["clipped_at_zero"] == 1.0
    gentle = _anomaly(tmp_path, -1, delta={**DELTA, "SPFH": 0.0001}, name="gentle")
    out = gentle.apply(_met(), LAT, LON, start_time=START)
    assert float(out.fields["SPFH"].min()) >= 0.0
    row = gentle.receipt["times"][-1]
    assert row["applied"] and row["moisture_clipped_share_max_level"] == 0.0


def test_a_relative_humidity_source_is_perturbed_through_specific_humidity(tmp_path):
    met = _met(humidity="RH")
    out = _anomaly(tmp_path).apply(met, LAT, LON, start_time=START)
    assert out.fields["RH"].dtype == np.float32
    assert 0.0 <= float(out.fields["RH"].min()) and float(out.fields["RH"].max()) <= 100.0
    assert not np.array_equal(out.fields["RH"], met.fields["RH"])
    assert not np.array_equal(out.fields["RH2"], met.fields["RH2"])


def test_a_grid_outside_the_donor_box_is_refused(tmp_path):
    with pytest.raises(ValueError, match="outside the member anomaly's donor box"):
        _anomaly(tmp_path).apply(_met(), LAT + 30.0, LON, start_time=START)


def test_the_receipt_names_the_identity_and_each_field(tmp_path):
    anomaly = _anomaly(tmp_path)
    anomaly.apply(_met(), LAT, LON, start_time=START)
    path = anomaly.write_receipt()
    document = json.loads(path.read_text())
    assert document["identity"]["member"] == "p02" and document["identity"]["sign"] == 1
    assert set(document["times"][0]["fields"]) >= {"TT", "UU", "VV", "GHT", "PSFC", "SPFH", "T2", "Q2"}


def test_clipping_at_saturation_is_reported_and_refused_only_past_the_fault_share(tmp_path):
    level = 4                                  # 250 hPa
    met = _met()
    met.fields["TT"][level] = 213.0            # ice saturation about 2.5e-5 kg/kg at 250 hPa
    met.fields["SPFH"][level] = 1e-6
    met.fields["SPFH"][level, :2] = 2.4e-5     # 2 of 12 rows sit just under it
    wet = _anomaly(tmp_path, 1, delta={**DELTA, "SPFH": 1e-5}, name="wet")
    out = wet.apply(met, LAT, LON, start_time=START)
    row = wet.receipt["times"][-1]
    clipped = row["moisture_detail"][0]["levels"][level]
    assert clipped["clipped_at_saturation"] == pytest.approx(2 / 12, abs=1e-6) and clipped["clipped_at_zero"] == 0.0
    assert not row.get("refused") and row["moisture_clipped_share_max_level"] == pytest.approx(2 / 12, abs=1e-6)
    assert float(out.fields["SPFH"][level, :2].max()) < 2.4e-5 + 1e-5
    met = _met()
    met.fields["TT"][level] = 213.0
    met.fields["SPFH"][level] = 2.4e-5         # every point of one level clips: reported, a perturbation
    one = _anomaly(tmp_path, 1, delta={**DELTA, "SPFH": 1e-5}, name="one")
    one.apply(met, LAT, LON, start_time=START)
    row = one.receipt["times"][-1]
    assert row["moisture_clipped_share_max_level"] == 1.0 and row["moisture_clipped_share_median_level"] == 0.0
    # A donor whose humidity is off by its units or sign: every point of every level leaves [0, saturation],
    # a fault, refused (real members clipped at most 24.9 % of their median level on 2026-11-18, roster.py).
    with pytest.raises(ValueError, match="unit or donor fault"):
        _anomaly(tmp_path, 1, delta={**DELTA, "SPFH": -4.9e-3}, name="units").apply(_met(), LAT, LON,
                                                                                    start_time=START)


def test_an_edge_time_takes_the_wider_cap_share_and_the_start_the_strict_one(tmp_path):
    # 16 m/s of u everywhere at 18Z (f012: twice the f006 value): capped at every point -> refused at an edge too.
    anomaly = _anomaly(tmp_path, delta={**DELTA, "UU": 8.0}, name="edge")
    edge = _met(18)
    with pytest.raises(ValueError, match="above 5.0%"):
        anomaly.apply(edge, LAT, LON, start_time=START)
    start = _anomaly(tmp_path, delta={**DELTA, "UU": 16.0}, name="start")
    with pytest.raises(ValueError, match="above 0.5%"):
        start.apply(_met(), LAT, LON, start_time=START)
    document = json.loads(start.path.read_text())
    assert document["refuse_share"] == 0.005 and document["boundary_refuse_share"] == 0.05


def test_each_time_judges_its_moisture_on_its_own_levels_when_times_interleave(tmp_path):
    # Forcing times are built on several threads (mapped_direct forcing_time_workers). A time whose
    # build is interleaved with another's must judge its moisture refusal on its own levels only:
    # 2026-12-10's card run filed one time with 3 humidity details and the next with 1.
    anomaly = _anomaly(tmp_path, 1, name="interleave")
    original = MemberAnomaly._humidity
    nested = {"done": False}

    def interleaved(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not nested["done"]:
            nested["done"] = True
            self.apply(_met(15), LAT, LON, start_time=START)   # another time's build, mid-way
        return result

    MemberAnomaly._humidity = interleaved
    try:
        anomaly.apply(_met(12), LAT, LON, start_time=START)
    finally:
        MemberAnomaly._humidity = original
    rows = [row for row in anomaly.receipt["times"] if row["applied"]]
    assert len(rows) == 2
    for row in rows:
        assert [entry["field"] for entry in row["moisture_detail"]] == ["SPFH", "Q2"], row["valid_time"]
    written = json.loads(anomaly.write_receipt().read_text(encoding="utf-8"))
    assert [row["valid_time"] for row in written["times"]] == sorted(row["valid_time"] for row in written["times"])


def test_the_pattern_wind_is_turned_to_the_grid_as_the_starts_own_winds_are(tmp_path):
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): the donor's eastward and northward wind was added to winds along the
    grid without turning it, 6 degrees off at the corners of a 1500 km domain and 23 degrees over the lower 48."""
    from woof.static.lambert import LambertGrid
    grid = LambertGrid(33.0, -80.0, 28.0, 38.0, -80.0, 100000.0, 100000.0, NX + 1, NY + 1)
    lat, lon = (np.asarray(value, dtype=np.float64) for value in grid.latlon_mass())
    member, met = _anomaly(tmp_path), _met()
    out = member.apply(met, lat, lon, start_time=START, rotation=grid.rotation_m())
    # The true east and north of one step along the grid's rows, from the map's own latitudes and longitudes.
    east = np.cos(np.radians(lat)) * np.gradient(lon, axis=1)
    north = np.gradient(lat, axis=1)
    length = np.hypot(east, north)
    along = (DELTA["UU"] * east + DELTA["VV"] * north) / length
    across = (DELTA["VV"] * east - DELTA["UU"] * north) / length
    assert np.degrees(np.abs(np.arctan2(north, east))).max() > 3.0
    level = 2                                                       # 850 hPa
    du = out.fields["UU"][level].astype(np.float64) - met.fields["UU"][level]
    dv = out.fields["VV"][level].astype(np.float64) - met.fields["VV"][level]
    assert np.abs(du[:, 2:-2] - 0.5 * (along[:, 2:-1] + along[:, 1:-2])).max() < 1e-4
    assert np.abs(dv[1:-1, 1:-1] - 0.5 * (across[1:] + across[:-1])[:, 1:-1]).max() < 1e-4
    du10 = out.fields["U10"].astype(np.float64)[:, 2:-2]
    surface = (DELTA["U10"] * east + DELTA["V10"] * north) / length
    assert np.abs(du10 - 0.5 * (surface[:, 2:-1] + surface[:, 1:-2])).max() < 1e-4


def test_the_preparation_hands_the_pattern_its_grids_turning():
    import inspect
    from woof import mapped_direct
    source = inspect.getsource(mapped_direct)
    call = source[source.index("met = anomaly.apply("):][:240]
    assert "rotation=grid.rotation_m()" in call
