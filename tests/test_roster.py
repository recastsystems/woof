"""The shared roster module (gpuwm.roster.v1): schema refusals by field, the member selector, anomaly declarations."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from woof.ensemble import roster as R


def _document():
    return {
        "schema": "gpuwm.roster.v1", "roster": "storm-scale-8", "cycle": "2026-10-15T12", "hours": 48,
        "place": {"lat": 30.0, "lon": -80.0},
        "centre": {"hex": {"source": "hrrr-gfs", "cycle": "2026-10-15T12", "boundaryCycle": "2026-10-15T06"},
                   "regional": {"initialSource": "hrrr-native", "cycle": "2026-10-15T12",
                                "source": "gfs-pressure", "boundaryCycle": "2026-10-15T06"}},
        "hex": {"coreRadiusKm": 600, "fineDxM": 3000, "backgroundKm": 96, "physics": "hrrrv5"},
        "regional": {"domain": {"lat": 30.5, "lon": -80.5, "widthKm": 1500, "heightKm": 1100},
                     "dxKm": 3, "physics": "hrrr"},
        "lattice": {"kind": "regional-domain", "mask": "hex-core"},
        "donors": {"gefs": {"cycle": "2026-10-15T06", "validAt": "2026-10-15T12",
                            "select": {"fields": ["z500", "u850", "v850", "mslp"], "leadsHours": [12, 48],
                                       "box": "regional.domain"}}},
        "rows": [
            {"id": "m1", "engine": "hex", "start": "centre", "hours": 54, "keepForLag": True, "stochastic": None},
            {"id": "m2", "engine": "regional", "start": {"source": "rrfs", "cycle": "2026-10-15T12"},
             "boundary": {"source": "rrfs", "cycle": "2026-10-15T12"}, "hours": 54, "keepForLag": True,
             "stochastic": {"sppt": True, "skeb": True, "seed": 2},
             "fallback": {"start": {"initialSource": "hrrr-native", "cycle": "C-6"},
                          "boundary": {"source": "gfs-pressure", "cycle": "C-6"}}},
            {"id": "m5", "engine": "regional", "start": "centre",
             "perturbation": {"kind": "anomaly", "donor": "gefs", "member": "eof2", "sign": 1, "scale": 1.0,
                              "at": ["start", "boundaries"]},
             "stochastic": {"sppt": True, "skeb": True, "seed": 5}},
            {"id": "m6", "engine": "regional", "start": "centre",
             "perturbation": {"kind": "anomaly", "donor": "gefs", "member": "eof2", "sign": -1, "scale": 1.0,
                              "at": ["start", "boundaries"]},
             "stochastic": {"sppt": True, "skeb": True, "seed": 6}},
            {"id": "m13", "engine": "regional", "start": "centre",
             "perturbation": {"kind": "lower-boundary", "soilMoistureScale": 1.1, "sstOffsetK": 0.5},
             "physics": "nssl2m-mynn", "stochastic": {"sppt": True, "skeb": True, "seed": 13}},
            {"id": "m8", "engine": "reuse", "from": {"cycleLagHours": 6, "row": "m1"},
             "fallback": {"engine": "hex", "start": {"source": "hrrr-gfs", "cycle": "C-6", "boundaryCycle": "C-12"},
                          "hours": 54}},
        ]}


def test_the_design_roster_validates_and_resolves_its_times():
    roster = R.validate(_document())
    assert [row["id"] for row in roster.rows_for("regional")] == ["m2", "m5", "m6", "m13"]
    assert roster.stamp("C-6") == "2026-10-15T06"
    assert roster.stamp("C+6") == "2026-10-15T18"
    assert roster.stamp("2026-10-14T00") == "2026-10-14T00"
    assert roster.row_hours(roster.row("m2")) == 54 and roster.row_hours(roster.row("m5")) == 48
    south, west, north, east = roster.regional_box()
    assert south < 30.5 - 4.9 and north > 30.5 + 4.9 and west < -80.5 - 7.3 and east > -80.5 + 7.3
    assert roster.resolved_row(roster.row("m5"))["start"]["initialSource"] == "hrrr-native"


@pytest.mark.parametrize("edit, field", [
    (lambda d: d.update(schema="gpuwm.roster.v2"), "schema"),
    (lambda d: d["rows"][2]["perturbation"].update(sign=2), "rows[2].perturbation.sign"),
    (lambda d: d["rows"][2]["perturbation"].update(scale=-1), "rows[2].perturbation.scale"),
    (lambda d: d["rows"][2]["perturbation"].update(donor="ecmwf-ens"), "rows[2].perturbation.donor"),
    (lambda d: d["rows"][2]["perturbation"].update(at=["middle"]), "rows[2].perturbation.at"),
    (lambda d: d["rows"][0].update(perturbation={"kind": "anomaly", "donor": "gefs", "member": "eof1",
                                                 "sign": 1, "scale": 1, "at": ["start", "boundaries"]}),
     "rows[0].perturbation.at"),
    (lambda d: d["rows"][0].update(boundary={"source": "gfs-pressure", "cycle": "C"}), "rows[0].boundary"),
    (lambda d: d["rows"][3].update(id="m5"), "rows[3].id"),
    (lambda d: d["rows"][1]["boundary"].update(source="nam"), "rows[1].boundary.source"),
    (lambda d: d["rows"][1]["start"].update(cycle="yesterday"), "rows[1].start.cycle"),
    (lambda d: d["rows"][1].update(hours=12), "rows[1].hours"),
    (lambda d: d["rows"][2]["stochastic"].update(seed=-1), "rows[2].stochastic.seed"),
    (lambda d: d["rows"][2].update(colour="red"), "rows[2].colour"),
    (lambda d: d["rows"][5]["from"].update(row="m99"), "rows[5].from.row"),
    (lambda d: d["rows"].append({"id": "m4", "...": "as m3 with sign -1, seed 4"}), "rows[6]"),
    (lambda d: d["rows"][4]["perturbation"].update(soilMoistureScale=0), "rows[4].perturbation.soilMoistureScale"),
    (lambda d: d["centre"].pop("regional"), "rows[2].start"),
    (lambda d: d.pop("regional"), "regional"),
])
def test_a_bad_roster_is_refused_naming_its_field(edit, field):
    document = _document()
    edit(document)
    with pytest.raises(R.RosterError) as caught:
        R.validate(document)
    assert caught.value.field == field, str(caught.value)


def test_load_names_a_missing_or_unreadable_file(tmp_path):
    with pytest.raises(R.RosterError, match="does not exist"):
        R.load(tmp_path / "none.json")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(R.RosterError, match="is not JSON"):
        R.load(tmp_path / "bad.json")
    (tmp_path / "ok.json").write_text(json.dumps(_document()), encoding="utf-8")
    assert R.load(tmp_path / "ok.json").path == (tmp_path / "ok.json").resolve()


def _store(tmp_path, members, leads, make):
    """A donor field store whose member arrays ``make(member_index, lead)`` builds."""
    lat = np.arange(20.0, 40.01, 0.5)
    lon = np.arange(-92.0, -66.99, 0.5)
    planes = R.plane_index()
    count = max(value.stop for value in planes.values())
    files = {}
    total = {}
    for m, member in enumerate(members):
        for lead in leads:
            array = make(m, lead, lat, lon, planes, count)
            path = tmp_path / member / f"f{lead:03d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
            files[f"{member}/f{lead:03d}.npy"] = hashlib.sha256(path.read_bytes()).hexdigest()
            total[lead] = total.get(lead, 0) + array.astype(np.float64)
    for lead in leads:
        path = tmp_path / "mean" / f"f{lead:03d}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, (total[lead] / len(members)).astype(np.float32))
        files[f"mean/f{lead:03d}.npy"] = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {"schema": R.DONOR_SCHEMA, "source": "gefs", "cycle": "2026-10-15T06",
                "members": list(members), "leads": list(leads),
                "grid": {"kind": "regular-latlon", "latitude": lat.tolist(), "longitude": lon.tolist()},
                "levels_hpa": list(R.GEFS_LEVELS_HPA),
                "planes": {key: [value.start, value.stop] for key, value in planes.items()},
                "units": R.UNITS, "files": files}
    (tmp_path / "donor.json").write_text(json.dumps(document), encoding="utf-8")
    return tmp_path / "donor.json"


def test_the_selector_finds_the_members_on_the_two_built_patterns(tmp_path):
    members = tuple(f"p{n:02d}" for n in range(1, 31))
    rng = np.random.default_rng(7)
    amplitude_1 = rng.normal(size=30)
    amplitude_1[11] = 6.0          # p12 carries the largest share of pattern 1
    amplitude_2 = rng.normal(size=30) * 0.5
    amplitude_2[11] = 0.0
    amplitude_2[22] = -4.0         # p23 carries pattern 2, with a negative sign
    noise = rng.normal(size=(30, 41, 51)) * 0.01

    def make(m, lead, lat, lon, planes, count):
        y, x = np.meshgrid(lat, lon, indexing="ij")
        pattern_1 = np.sin(np.radians(x) * 8.0)
        pattern_2 = np.cos(np.radians(y) * 12.0)
        array = np.zeros((count, lat.size, lon.size), dtype=np.float32)
        field = 5500.0 + 30.0 * (amplitude_1[m] * pattern_1 + amplitude_2[m] * pattern_2) + noise[m]
        array[planes["GHT"].start + R.GEFS_LEVELS_HPA.index(500)] = field
        array[planes["UU"].start + R.GEFS_LEVELS_HPA.index(850)] = field / 300.0
        array[planes["VV"].start + R.GEFS_LEVELS_HPA.index(850)] = -field / 300.0
        array[planes["MSLP"].start] = 101000.0 + field
        return array

    path = _store(tmp_path, members, (18, 24), make)
    selection = R.select_members(path, (24.0, -87.0, 34.0, -72.0), R.SELECT_FIELDS, (18, 24), k=2)
    assert selection["patterns"][0]["member"] == "p12"
    assert selection["patterns"][1]["member"] == "p23"
    assert selection["patterns"][0]["variance_share"] > selection["patterns"][1]["variance_share"] > 0.0
    assert R.resolve_member("eof1", selection) == "p12" and R.resolve_member("eof2", selection) == "p23"
    assert R.resolve_member(7, selection) == "p07"
    with pytest.raises(R.RosterError):
        R.resolve_member("eof3", selection)


def test_the_selector_never_gives_one_member_to_two_patterns(tmp_path):
    members = tuple(f"p{n:02d}" for n in range(1, 6))

    def make(m, lead, lat, lon, planes, count):
        array = np.zeros((count, lat.size, lon.size), dtype=np.float32)
        y, x = np.meshgrid(lat, lon, indexing="ij")
        # One member dominates both patterns.
        array[planes["MSLP"].start] = 101000.0 + (50.0 if m == 0 else 1.0) * (np.sin(x) + (m + 1) * np.cos(y))
        return array

    path = _store(tmp_path, members, (12,), make)
    selection = R.select_members(path, (24.0, -87.0, 34.0, -72.0), ("mslp",), (12,), k=2)
    chosen = [pattern["member"] for pattern in selection["patterns"]]
    assert len(set(chosen)) == 2


def test_an_anomaly_declaration_binds_its_store_and_a_changed_file_is_refused(tmp_path):
    members = ("p01", "p02")

    def make(m, lead, lat, lon, planes, count):
        return np.full((count, lat.size, lon.size), float(m + lead), dtype=np.float32)

    path = _store(tmp_path / "donor", members, (6, 12), make)
    out = R.write_member_anomaly(path, "p02", -1, 0.7, tmp_path / "rows" / "m6" / "anomaly.json")
    document = json.loads(out.read_text())
    assert document["sign"] == -1 and document["scale"] == 0.7 and document["donor"]["member"] == "p02"
    assert (out.parent / document["donor"]["store"]).resolve() == path.resolve()
    identity = R.anomaly_identity(out)
    assert identity["member"] == "p02" and len(identity["declaration_sha256"]) == 64
    with pytest.raises(R.RosterError):
        R.write_member_anomaly(path, "p09", 1, 1.0, tmp_path / "x.json")
    store = R.DonorStore(path)
    assert float(store.array("mean", 6)[0, 0, 0]) == pytest.approx(6.5)
    np.save(tmp_path / "donor" / "p01" / "f006.npy", np.zeros((3, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="differs from its recorded sha256"):
        R.DonorStore(path).array("p01", 6)


def test_humidity_conversions_round_trip_and_saturation_uses_ice_below_freezing():
    t = np.array([300.0, 260.0])
    p = np.array([100000.0, 50000.0])
    q = R.specific_humidity(np.array([50.0, 80.0]), t, p)
    assert np.allclose(R.relative_humidity(q, t, p), [50.0, 80.0], rtol=1e-6)
    liquid = R.specific_humidity(np.array([100.0, 100.0]), t, p)
    ice = R.saturation_q(t, p)
    assert ice[0] == pytest.approx(liquid[0]) and ice[1] < liquid[1]


def test_a_row_that_repeats_another_member_is_refused_and_one_that_differs_by_seed_is_kept():
    document = _document()
    twin = copy.deepcopy(next(row for row in document["rows"] if row["id"] == "m5"))
    twin.update(id="m5b", label="another name for the same member", keepForLag=True)
    document["rows"].append(twin)
    with pytest.raises(R.RosterError) as refused:
        R.validate(document)
    assert refused.value.field == f"rows[{len(document['rows']) - 1}]"
    assert "'m5'" in str(refused.value)
    twin["stochastic"] = dict(twin["stochastic"], seed=55)
    R.validate(document)
    # "centre" and the centre's own table written out are the same start
    document = _document()
    spelled = copy.deepcopy(next(row for row in document["rows"] if row["id"] == "m5"))
    spelled.update(id="m5c", start=dict(document["centre"]["regional"]))
    document["rows"].append(spelled)
    with pytest.raises(R.RosterError):
        R.validate(document)


#: (hPa, K, RH %, SPFH kg/kg) of GEFS p01, 10 Jan 2026 00Z hour 12, and its 2 m row (surface Pa, K, RH %, SPFH).
GEFS_POINTS = ((850, 279.17, 94.5, 0.00646),
               (700, 276.81, 97.8, 0.00693),
               (600, 269.48, 98.9, 0.00474),
               (500, 244.0, 100.0, 0.0005143),
               (400, 250.29, 100.0, 0.001217),
               (300, 234.28, 100.0, 0.000301),
               (250, 226.31, 100.0, 0.0001424),
               (200, 214.7, 94.4, 3.86e-05))
GEFS_2M = (71148, 252.38, 85.4, 0.00072)


def test_the_donors_humidity_is_the_gefs_members_own_below_freezing():
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): GEFS states relative humidity over ice below -20 C and the donor read
    it as over liquid, so the pattern members' moisture above 500 hPa was up to 1.8 times the GEFS member's own.

    The numbers are GEFS's: member p01 of 10 Jan 2026 00Z, hour 12, its RH, TMP and SPFH records at one point a level."""
    points = GEFS_POINTS
    planes = {(key, level): np.full((2, 2), value, np.float32) for level in R.GEFS_LEVELS_HPA
              for key, value in (("TT", 280.0), ("UU", 1.0), ("VV", 1.0), ("RH", 50.0), ("GHT", 100.0))}
    planes.update({(key, None): np.full((2, 2), value, np.float32) for key, value in (
        ("PSFC", GEFS_2M[0]), ("T2", GEFS_2M[1]), ("RH2", GEFS_2M[2]), ("U10", 1.0), ("V10", 1.0), ("MSLP", 1.0e5))})
    for level, temperature, rh, _ in points:
        planes[("TT", level)][:], planes[("RH", level)][:] = temperature, rh
    stack, at = R._assemble(planes), R.plane_index()
    for level, temperature, rh, own in points:
        got = float(stack[at["SPFH"]][R.GEFS_LEVELS_HPA.index(level), 0, 0])
        assert got == pytest.approx(own, rel=0.02), (level, temperature - 273.15, got / own)
    assert float(stack[at["Q2"]][0, 0, 0]) == pytest.approx(GEFS_2M[3], rel=0.02)


@pytest.mark.parametrize("first, last, leads", [
    (6, 9, (6, 9)), (6, 12, (6, 12)), (6, 54, (6, 12, 18, 24, 30, 36, 42, 48, 54)),   # as before
    (6, 7, (6, 9)), (6, 8, (6, 9)), (6, 10, (6, 12)), (6, 13, (6, 12, 15)),           # an end GEFS has no hour for
    (7, 9, (6, 9)), (0, 0, (0,)), (236, 243, (234, 240, 246)),
])
def test_the_donor_asks_gefs_only_for_hours_it_publishes(first, last, leads):
    """A 1 hour ensemble asked for f007 and its members ended with HTTP 404."""
    assert R.donor_leads(first, last) == leads
    assert leads[0] <= first and leads[-1] >= last
    assert all(lead % (3 if lead <= 240 else 6) == 0 for lead in leads)
