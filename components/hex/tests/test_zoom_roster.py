"""A member roster through the zoom-globe ensemble door (experimental, opt-in): ``mesh-plan --global-mesh --generate
--run --roster ROSTER.json``.

Before this door a zoom-globe ensemble ran the members of ONE source row; a storm-scale ensemble's rows (the centre
analysis, the same analysis plus and minus a global ensemble's anomaly, another centre outside, an older analysis, a
lower-boundary change, per-row stochastic physics) had no door: ``--roster`` was not a word of mesh-plan.
"""
from argparse import Namespace
import copy
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from woof.hex import global_ensemble, zoom_roster
from woof.hex.cli import build_parser
from woof.hex.global_ensemble import ZoomEnsemble, ZoomEnsembleRefusal, zoom_ensemble_door
from woof.hex.init_sources import load_table

netCDF4 = pytest.importorskip("netCDF4")

CYCLE = "2026-12-10T18"


def roster(**changes):
    doc = {
        "schema": "gpuwm.roster.v1", "roster": "storm-scale-8", "cycle": CYCLE, "hours": 48,
        "place": {"lat": 30.0, "lon": -80.0},
        "centre": {"hex": {"source": "hrrr-gfs", "cycle": CYCLE, "boundaryCycle": "2026-12-10T12"},
                   "regional": {"initialSource": "hrrr-native", "cycle": CYCLE, "source": "gfs-pressure",
                                "boundaryCycle": "2026-12-10T12"}},
        "hex": {"coreRadiusKm": 600, "fineDxM": 3000, "backgroundKm": 96, "physics": "hrrrv5"},
        "regional": {"domain": {"lat": 30.5, "lon": -80.5, "widthKm": 1500, "heightKm": 1100}, "dxKm": 3,
                     "physics": "hrrr"},
        "lattice": {"kind": "regional-domain", "mask": "hex-core"},
        "donors": {"gefs": {"cycle": "2026-12-10T12", "validAt": CYCLE,
                            "select": {"fields": ["z500", "u850", "v850", "mslp"], "leadsHours": [12, 48],
                                       "box": "regional.domain"}}},
        "rows": [
            {"id": "m1", "label": "HRRR start", "engine": "hex", "start": "centre", "hours": 54, "keepForLag": True,
             "stochastic": None},
            {"id": "m2", "engine": "regional", "start": {"source": "rrfs", "cycle": CYCLE}, "hours": 54,
             "stochastic": {"sppt": True, "skeb": True, "seed": 2}},
            {"id": "m3", "engine": "hex", "start": "centre",
             "perturbation": {"kind": "anomaly", "donor": "gefs", "member": 7, "sign": 1, "scale": 1.0,
                              "at": ["start"]},
             "stochastic": {"sppt": True, "skeb": True, "seed": 3}},
            {"id": "m4", "engine": "hex", "start": "centre",
             "perturbation": {"kind": "anomaly", "donor": "gefs", "member": 7, "sign": -1, "scale": 1.0,
                              "at": ["start"]},
             "stochastic": {"sppt": True, "skeb": True, "seed": 4}},
            {"id": "m5", "engine": "regional", "start": "centre",
             "perturbation": {"kind": "anomaly", "donor": "gefs", "member": "eof2", "sign": 1, "scale": 1.0,
                              "at": ["start", "boundaries"]}, "stochastic": {"sppt": True, "skeb": True, "seed": 5}},
            {"id": "m7", "engine": "hex", "start": {"source": "hrrr-ifs", "cycle": CYCLE,
                                                    "outsideCycle": "2026-12-10T06"},
             "hours": 54, "stochastic": {"sppt": True, "skeb": True, "seed": 7}},
            {"id": "m8", "engine": "reuse", "from": {"cycleLagHours": 6, "row": "m1"}},
        ]}
    doc.update(changes)
    return doc


def write(tmp_path, doc, name="roster.json"):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


def parse(*words):
    return build_parser("mesh-plan").parse_args(["mesh-plan", "--global-mesh", "--card", "rtx-pro-6000", *words])


def door(tmp_path, doc=None, *words):
    path = write(tmp_path, doc or roster())
    arguments = parse("--generate", "--run", "--out-dir", str(tmp_path / "run"), "--roster", str(path), *words)
    return arguments, zoom_ensemble_door(arguments)


# ----------------------------------------------------------------------------------------------- the door and its words
def test_mesh_plan_takes_a_roster_and_the_roster_names_the_shape(tmp_path):
    # Fails before: mesh-plan had no --roster (argparse exits 2).
    arguments, zoom = door(tmp_path)
    assert isinstance(zoom, ZoomEnsemble) and zoom.roster["roster"] == "storm-scale-8"
    assert (arguments.point, arguments.radius_km, arguments.fine_dx_m, arguments.background_km) == (
        "30.0,-80.0", 600.0, 3000.0, 96.0)
    assert (arguments.physics_suite, arguments.source, arguments.cycle, arguments.boundary_cycle) == (
        "hrrrv5", "hrrr-gfs", CYCLE, "2026-12-10T12")
    assert arguments.hours == 54.0 and arguments.history_every_minutes == 60
    # Called again (run_mesh_plan, then run_global_mesh): the same words, nothing refused.
    assert zoom_ensemble_door(arguments).roster["roster"] == "storm-scale-8"


def test_a_member_whose_own_maps_or_pool_failed_keeps_its_place(tmp_path):
    # The breakage: a member whose forecast was whole and whose pool had failed was left out as if it had not run.
    arguments, zoom = door(tmp_path)
    zoom.members = [{"key": key} for key in ("m5", "m6", "m7", "m8")]
    zoom.missing = [{"key": "m5", "stage": "pool", "reason": "no hour"}, {"key": "m6", "stage": "products", "reason": "a map"},
                    {"key": "m7", "stage": "forecast", "reason": "blew up"}]
    assert [member["key"] for member in zoom.alive()] == ["m5", "m6", "m8"]
    assert ZoomEnsemble(arguments).lattice is None      # a run without a roster has no pool grid, and says so when asked


def test_without_a_roster_the_door_is_the_published_one(tmp_path):
    arguments = parse("--point", "35.5,-97.5", "--generate", "--run", "--out-dir", str(tmp_path), "--source", "gfs")
    assert arguments.roster is None and zoom_ensemble_door(arguments) is None


@pytest.mark.parametrize("words, said", [
    (("--point", "35.5,-97.5"), "--point"), (("--source", "gfs"), "--source"), (("--members", "1-3"), "--members"),
    (("--lagged", "0,6"), "--lagged"), (("--sppt",), "--sppt"), (("--cycle", CYCLE), "--cycle"),
])
def test_words_the_roster_names_are_refused_beside_it(tmp_path, words, said):
    with pytest.raises(ZoomEnsembleRefusal, match=said):
        door(tmp_path, None, *words)


@pytest.mark.parametrize("change, said", [
    ({"schema": "gpuwm.roster.v0"}, "schema"),
    ({"cycle": "C-6"}, "cycle"),
    ({"hex": {"coreRadiusKm": 0, "fineDxM": 3000, "backgroundKm": 96, "physics": "hrrrv5"}}, "hex.coreRadiusKm"),
    # Both rows must pass individual validation before the duplicate ID can be checked.
    ({"rows": [{"id": "a", "engine": "hex", "start": "centre"},
               {"id": "a", "engine": "hex", "start": "centre"}]}, "repeats"),
    ({"rows": [{"id": "a", "engine": "wrf"}]}, "engine"),
])
def test_a_bad_roster_is_refused_naming_its_field(tmp_path, change, said):
    with pytest.raises(ZoomEnsembleRefusal, match=said):
        door(tmp_path, roster(**change))


# ------------------------------------------------------------------------------------------------------------- the plan
def plan(doc=None):
    return {m["key"]: m for m in zoom_roster.plan_rows(doc or roster(), load_table())}


def test_every_hex_row_is_planned_with_its_own_start_outside_run_and_stochastic_identity():
    members = plan()
    assert sorted(members) == ["m1", "m3", "m4", "m7"]       # the regional and reuse rows are the other engines'
    assert not any(m.get("refused") for m in members.values())
    m1, m3, m7 = members["m1"], members["m3"], members["m7"]
    assert (m1["row"], m1["source_cycle"], m1["boundary_cycle"], m1["hours"]) == ("hrrr-gfs", CYCLE, "2026-12-10T12",
                                                                                   54.0)
    assert m1["roster_stochastic"]["sppt"] is False and m1["roster_stochastic"]["skeb"] is False
    assert m3["roster_stochastic"]["seed"] == 3 and m3["roster_stochastic"]["sppt"] is True
    assert m3["perturbation"] == {"kind": "anomaly", "donor": "gefs", "row": "gefs", "cycle": "2026-12-10T12",
                                  "lead_hours": 6, "member": 7, "pattern": None, "members": [1, 30], "sign": 1,
                                  "scale": 1.0, "select": roster()["donors"]["gefs"]["select"]}
    assert (m7["row"], m7["boundary_cycle"], m7["outside"]) == ("hrrr-ifs", "2026-12-10T06",
                                                                {"row": "ifs", "cycle": "2026-12-10T06",
                                                                 "lead_hours": 12})
    assert m3["hours"] == 48.0 and m3["history_from_minutes"] == 0


def test_an_older_start_runs_from_its_own_analysis_and_writes_history_from_the_roster_cycle():
    doc = roster()
    doc["rows"] = [{"id": "m8", "engine": "hex", "start": {"source": "hrrr-gfs", "cycle": "2026-12-10T12",
                                                           "boundaryCycle": "2026-12-10T06"}, "hours": 54}]
    m8 = plan(doc)["m8"]
    assert (m8["start_time"], m8["hours"], m8["history_from_minutes"]) == ("2026-12-10_12:00:00", 54.0, 360)
    assert m8["provenance"]["spinup_hours"] == 6 and m8["provenance"]["window_start"] == "2026-12-10_18:00:00"
    doc["rows"] = [{"id": "m8", "engine": "hex", "start": "centre", "cycleLagHours": 6, "hours": 54}]
    lagged = plan(doc)["m8"]
    assert (lagged["source_cycle"], lagged["boundary_cycle"]) == ("2026-12-10T12", "2026-12-10T06")


@pytest.mark.parametrize("row, said", [
    ({"id": "x", "engine": "hex", "start": "centre",
      "perturbation": {"kind": "anomaly", "donor": "gefs", "member": 7, "sign": 1, "scale": 1.0,
                       "at": ["start", "boundaries"]}}, "no edges"),
    ({"id": "x", "engine": "hex", "start": "centre",
      "perturbation": {"kind": "anomaly", "donor": "gefs", "member": 31, "sign": 1, "scale": 1.0}}, "outside gefs"),
    ({"id": "x", "engine": "hex", "start": "centre",
      "perturbation": {"kind": "anomaly", "donor": "aifs", "member": 1, "sign": 1, "scale": 1.0}}, "donor 'aifs'"),
    ({"id": "x", "engine": "hex", "start": "centre",
      "perturbation": {"kind": "anomaly", "donor": "gefs", "member": 1, "sign": 2, "scale": 1.0}}, "sign"),
    ({"id": "x", "engine": "hex", "start": {"source": "hrrr-gfs", "cycle": "C-6"}}, "resolves"),
    ({"id": "x", "engine": "hex", "start": {"initialSource": "hrrr-native", "source": "hrrr"}}, "regional"),
    ({"id": "x", "engine": "hex", "start": "centre", "stochastic": {"sppt": True, "amplitude": 2}}, "stochastic keys"),
    ({"id": "x", "engine": "hex", "start": {"source": "gfs", "cycle": "2026-12-11T00"}}, "after the roster"),
])
def test_a_row_this_engine_cannot_run_is_refused_by_name_at_plan_and_the_rest_are_planned(row, said):
    doc = roster()
    doc["rows"] = [doc["rows"][0], row]
    members = plan(doc)
    assert not members["m1"].get("refused")
    assert said in members["x"]["refused"]


def test_a_pattern_member_needs_the_shared_selector(monkeypatch, tmp_path):
    doc = roster()
    doc["rows"][2]["perturbation"]["member"] = "eof1"
    monkeypatch.setattr(zoom_roster, "_shared", lambda: None)
    assert "select_members" in plan(doc)["m3"]["refused"]
    calls = {}

    class Shared:
        @staticmethod
        def validate(document):
            return document

        @staticmethod
        def select_members(*a, **k):
            raise AssertionError("the door goes through roster_selection")

        @staticmethod
        def prepare_gefs_donor(roster_doc, out, donor="gefs"):
            calls["store"] = Path(out)
            Path(out).mkdir(parents=True)
            (Path(out) / "donor.json").write_text("{}")
            return Path(out) / "donor.json"

        @staticmethod
        def roster_selection(roster_doc, path, donor="gefs", k=2):
            calls["k"] = k
            return {"donor_store_sha256": "abc", "leads": [18, 54], "fields": ["z500"],
                    "patterns": [{"pattern": 1, "member": "p11", "variance_share": 0.31, "projection": 2.4},
                                 {"pattern": 2, "member": "p04", "variance_share": 0.2, "projection": -1.9}]}

        @staticmethod
        def resolve_member(choice, selection):
            return selection["patterns"][int(choice[3:]) - 1]["member"]
    monkeypatch.setattr(zoom_roster, "_shared", lambda: Shared)
    m3 = plan(doc)["m3"]
    assert m3["perturbation"]["pattern"] == 1 and m3["perturbation"]["member"] is None
    chosen = zoom_roster.choose_member(doc, m3["perturbation"], tmp_path / "donors")
    assert (chosen["member"], chosen["variance_share"], calls["k"]) == (11, 0.31, 2)
    assert calls["store"] == tmp_path / "donors" / "gefs-store"


def test_the_door_plans_starts_donors_and_the_pair(tmp_path):
    _, zoom = door(tmp_path)
    zoom.plan(load_table(), None, None, 0)
    roles = {name: item["role"] for name, item in zoom.inputs.items()}
    assert roles == {"hrrr-gfs-2026-12-10T18-f000-outside2026-12-10T12": "start",
                     "donor-gefs-2026-12-10T12-f006-m07": "donor", "donor-gefs-2026-12-10T12-f006-mean": "donor-mean",
                     "hrrr-ifs-2026-12-10T18-f000-outside2026-12-10T06": "start"}
    centre = zoom.inputs["hrrr-gfs-2026-12-10T18-f000-outside2026-12-10T12"]
    assert centre["members"] == ["m1"] and centre["derived"] == ["m3", "m4"]
    assert zoom.inputs["donor-gefs-2026-12-10T12-f006-mean"]["mean_of"] == list(range(1, 31))
    assert zoom.pairs == [{"plus": "m3", "minus": "m4", "checked": None}]
    zoom.start(["py"], ["--jobs", "8", "--boundary-cycle", "2026-12-10T12"], {})
    zoom.cancel()
    ifs = zoom.inputs["hrrr-ifs-2026-12-10T18-f000-outside2026-12-10T06"]["argv"]
    assert ifs.count("--boundary-cycle") == 1 and ifs[ifs.index("--boundary-cycle") + 1] == "2026-12-10T06"
    donor = zoom.inputs["donor-gefs-2026-12-10T12-f006-m07"]["argv"]
    assert donor[donor.index("--lead-hours") + 1] == "6" and donor[donor.index("--member") + 1] == "7"
    assert "--boundary-cycle" not in donor
    record = json.loads((tmp_path / "run" / "members" / "m3" / "roster-member.json").read_text())
    assert record["schema"] == "gpuwm.roster-member.v1" and record["perturbation"]["sign"] == 1
    assert (record["row"], record["engine"], record["roster_row"]["id"]) == ("m3", "hex", "m3")


def test_a_row_with_physics_of_its_own_gets_its_own_start_and_donors(tmp_path):
    """Such a row was refused ("one zoom roster run forecasts one suite")."""
    doc = roster()
    assert not any(member.get("physics_suite") for member in plan(doc).values())        # one physics: as before
    for row in doc["rows"]:
        if row["id"] in ("m3", "m4"):
            row["physics"] = "convection_permitting"
    members = plan(doc)
    assert {key: m.get("physics_suite") for key, m in members.items() if not m.get("refused")} == {
        "m1": "hrrrv5", "m3": "convection_permitting", "m4": "convection_permitting",
        **{key: "hrrrv5" for key in members if key not in ("m1", "m3", "m4") and not members[key].get("refused")}}
    _, zoom = door(tmp_path, doc)
    zoom.plan(load_table(), None, None, 0)
    centre = "hrrr-gfs-2026-12-10T18-f000-outside2026-12-10T12"
    # hrrrv5's start (RUC, 59 levels) and the MPAS suite's are two files; the pair's donors lie on the pair's own levels.
    assert zoom.inputs[f"{centre}-hrrrv5"]["members"] == ["m1"] and zoom.inputs[centre]["derived"] == ["m3", "m4"]
    assert zoom.inputs["donor-gefs-2026-12-10T12-f006-m07"]["physics"] is None
    zoom.init_words = lambda suite: ["--physics-suite", suite, "--geog", "/geog"] if suite else []
    zoom.start(["py"], ["--jobs", "8", "--physics-suite", "hrrrv5", "--geog", "/geog"], {})
    zoom.cancel()
    argv = {name: item["argv"] for name, item in zoom.inputs.items()}
    assert argv[f"{centre}-hrrrv5"].count("--physics-suite") == 1 and "--geog" in argv[f"{centre}-hrrrv5"]
    assert not {"--physics-suite", "--geog"} & {*argv[centre], *argv["donor-gefs-2026-12-10T12-f006-m07"]}


def test_run_forecasts_gives_each_roster_member_its_own_rows_stochastic_identity(tmp_path, monkeypatch):
    seen = {}

    def cli(argv, log, env):
        roster_file = Path(argv[argv.index("--members") + 1])
        for item in json.loads(roster_file.read_text()):
            seen[item["run_id"]] = item["stochastic"]
        return 0
    monkeypatch.setattr(global_ensemble, "_cli", cli)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)    # the faked forecast touches no card
    members = [{"run_id": key, "member": None, "init": str(tmp_path / f"{key}.nc"), "start_time": "2026-12-10_18:00:00",
                "hours": 48, "history_from_minutes": 0, "provenance": {"lag_hours": 0}, "init_source": key,
                "roster_stochastic": zoom_roster.stochastic_options(row, 3, "2026-12-10_18:00:00")}
               for key, row in (("m1", {"id": "m1", "stochastic": None}),
                                ("m3", {"id": "m3", "stochastic": {"sppt": True, "skeb": True, "seed": 3}}))]
    value = {"paths": {"work": str(tmp_path)}, "commands": {"forecast": ["forecast", "--init", "x", "--out", "o",
                                                                          "--scratch", "s"]},
             "mesh": {"cells": 1000, "kind": "vr-globe"}, "vertical": {"n_vert_levels": 59}}

    class Status:
        def __getattr__(self, name):
            return lambda *a, **k: None
    args = Namespace(devices="0", stochastic=None, stochastic_seed=53, members_per_card="1", cards_per_member="1")
    global_ensemble.run_forecasts(value, members, args, Status(), {}, group_size=1, mesh_kind="vr-globe")
    assert (seen["m1"]["sppt"], seen["m1"]["skeb"]) == (False, False)
    assert (seen["m3"]["sppt"], seen["m3"]["skeb"], seen["m3"]["seed"]) == (True, True, 3)


# ------------------------------------------------------------------------------------------- the starts, made and checked
LEVELS = 12
CELLS = 400


def column_state(rng, *, warm=0.0, wet=1.0, imbalance=0.0):
    """A small init whose columns are in the init's own hydrostatic balance (float64, then stored as float32)."""
    z = np.linspace(0.0, 18000.0, LEVELS + 1)
    zmid = 0.5 * (z[1:] + z[:-1])
    dz = np.diff(z)
    rdzw = 1.0 / dz
    rdzu = np.empty(LEVELS)
    rdzu[1:] = 1.0 / np.diff(zmid)
    rdzu[0] = rdzu[1]
    fzm = np.empty(LEVELS)
    fzp = np.empty(LEVELS)
    fzm[1:] = 0.5 * dz[1:] * rdzu[1:]
    fzp[1:] = 0.5 * dz[:-1] * rdzu[1:]
    fzm[0] = fzp[0] = 0.5
    zz = np.ones((CELLS, LEVELS))
    theta_base = np.tile(300.0 + 0.004 * zmid, (CELLS, 1))
    theta = theta_base + warm + rng.normal(0.0, 0.5, (CELLS, LEVELS))
    # Vapour at 60-70 % relative humidity near the ground, decaying with height, none above 12 km.
    qv = wet * np.clip(0.014 * np.exp(-zmid / 1500.0) * (1 + 0.1 * rng.normal(size=(CELLS, LEVELS))), 0, None)
    qv[:, zmid > 12000.0] = 0.0
    condensate = np.zeros((CELLS, LEVELS))
    condensate[:20, 2:5] = 1e-4
    from woof.hex.init_balance import CP, G, P0, RD, cold_pressure
    # The base state: theta_base in continuous hydrostatic balance from 1000 hPa at the ground (Exner integral).
    exner = 1.0 - G / CP / 0.004 * np.log((300.0 + 0.004 * zmid) / 300.0)
    rho_base = np.tile(P0 * exner ** (CP / RD) / (RD * exner * (300.0 + 0.004 * zmid)), (CELLS, 1))
    top = float(P0 * exner[-1] ** (CP / RD))
    rho, p, ps = zoom_roster.balanced_columns(theta=theta, qv=qv, condensate=condensate, zz=zz, rho_base=rho_base,
                                              theta_base=theta_base, fzm=fzm, fzp=fzp, rdzu=rdzu, rdzw0=rdzw[0],
                                              p_top=np.full(CELLS, top) + 50 * warm)
    rho[:30] *= 1.0 + imbalance        # the blend's taper zone: columns out of exact balance
    pb = cold_pressure(rho_base * zz, theta_base, 0.0)
    return dict(theta=theta, qv=qv, rho=rho, pressure=cold_pressure(rho, theta, qv), pressure_base=pb,
                rho_base=rho_base, theta_base=theta_base, zz=zz, surface_pressure=ps, qc=condensate, fzm=fzm,
                fzp=fzp, rdzu=rdzu, rdzw=rdzw, zgrid=np.tile(z, (CELLS, 1)))


def write_init(path, state, rng, *, u_shift=0.0):
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        for name, size in (("Time", None), ("StrLen", 64), ("nCells", CELLS), ("nEdges", 2 * CELLS),
                           ("nVertLevels", LEVELS), ("nVertLevelsP1", LEVELS + 1), ("nSoilLevels", 4)):
            d.createDimension(name, size)
        x = d.createVariable("xtime", "S1", ("Time", "StrLen"))
        x[0, :] = netCDF4.stringtochar(np.array(["2026-12-10_18:00:00".ljust(64)], "S64"))[0]
        d.createVariable("indexToCellID", "i4", ("nCells",))[:] = np.arange(1, CELLS + 1)
        d.createVariable("indexToEdgeID", "i4", ("nEdges",))[:] = np.arange(1, 2 * CELLS + 1)
        d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = state["zgrid"]
        for name in ("fzm", "fzp", "rdzu", "rdzw"):
            d.createVariable(name, "f4", ("nVertLevels",))[:] = state[name]
        d.createVariable("zz", "f4", ("nCells", "nVertLevels"))[:] = state["zz"]
        for name in ("theta", "qv", "rho", "pressure", "pressure_base", "rho_base", "theta_base", "qc", "qr",
                     "uReconstructZonal"):
            values = state.get(name, np.zeros((CELLS, LEVELS)))
            if name == "uReconstructZonal":
                values = 5.0 + u_shift + np.zeros((CELLS, LEVELS))
            d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = values[None]
        d.createVariable("pressure_p", "f4", ("Time", "nCells", "nVertLevels"))[:] = (
            state["pressure"] - state["pressure_base"])[None]
        d.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[:] = (
            rng.normal(0, 5, (2 * CELLS, LEVELS)) + u_shift)[None]
        d.createVariable("w", "f4", ("Time", "nCells", "nVertLevelsP1"))[:] = 0.0
        for name in ("surface_pressure", "t2m", "q2", "u10", "v10", "skintemp", "sst", "tmn", "xice", "seaice",
                     "snow"):
            values = {"surface_pressure": state["surface_pressure"], "t2m": state["theta"][:, 0] - 3,
                      "q2": state["qv"][:, 0], "skintemp": np.full(CELLS, 295.0), "sst": np.full(CELLS, 296.0),
                      "tmn": np.full(CELLS, 290.0)}.get(name, np.zeros(CELLS))
            d.createVariable(name, "f4", ("Time", "nCells"))[:] = np.asarray(values)[None]
        for name in ("smois", "sh2o", "tslb"):
            values = np.full((CELLS, 4), 0.30 if name != "tslb" else 290.0)
            d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[:] = values[None]
        land = np.zeros(CELLS, "i4")
        land[: CELLS // 2] = 1
        d.createVariable("landmask", "i4", ("nCells",))[:] = land
        soil = np.full(CELLS, 4, "i4")
        soil[CELLS // 2:] = 14
        d.createVariable("isltyp", "i4", ("nCells",))[:] = soil
        d.createVariable("ivgtyp", "i4", ("nCells",))[:] = 1
    return path


@pytest.fixture
def starts(tmp_path):
    rng = np.random.default_rng(5)
    centre = write_init(tmp_path / "centre.nc", column_state(rng, imbalance=2e-3), np.random.default_rng(1))
    # The donor member and mean share their small-scale noise and differ by a large-scale anomaly (0.7 K warmer,
    # 5 % wetter, 1.3 m/s more wind), as a member and its ensemble's mean do.
    member = write_init(tmp_path / "member.nc", column_state(np.random.default_rng(6), warm=0.8, wet=1.05),
                        np.random.default_rng(2), u_shift=1.5)
    mean = write_init(tmp_path / "mean.nc", column_state(np.random.default_rng(6), warm=0.1, wet=1.0),
                      np.random.default_rng(2), u_shift=0.2)
    return tmp_path, centre, member, mean


def test_scale_zero_gives_the_centre_start_variable_by_variable(starts):
    tmp, centre, member, mean = starts
    receipt = zoom_roster.anomaly_start(centre, member, mean, tmp / "zero.nc", sign=1, scale=0.0)
    assert receipt["outcome"] == "made"
    assert zoom_roster.same_start(centre, tmp / "zero.nc")["differ"] == []


def test_a_pair_adds_one_anomaly_with_opposite_signs_and_its_mean_is_the_centre(starts):
    tmp, centre, member, mean = starts
    plus = zoom_roster.anomaly_start(centre, member, mean, tmp / "plus.nc", sign=1, scale=1.0)
    minus = zoom_roster.anomaly_start(centre, member, mean, tmp / "minus.nc", sign=-1, scale=1.0)
    assert plus["outcome"] == minus["outcome"] == "made", (plus["refusals"], minus["refusals"])
    check = zoom_roster.pair_check(centre, tmp / "plus.nc", tmp / "minus.nc", plus, minus)
    assert check["refusals"] == [] and check["before_clipping"] == "equal"
    with netCDF4.Dataset(centre) as c, netCDF4.Dataset(tmp / "plus.nc") as p, netCDF4.Dataset(tmp / "minus.nc") as m:
        theta = (np.asarray(p["theta"][0], np.float64) + np.asarray(m["theta"][0], np.float64)) / 2
        assert np.max(np.abs(theta - c["theta"][0])) < 1e-3
        assert np.max(np.abs(np.asarray(p["theta"][0], np.float64) - c["theta"][0])) > 0.3   # it moved
        assert np.array_equal(p["qc"][:], c["qc"][:]) and np.array_equal(p["smois"][:], c["smois"][:])
    # A different scale (or member) is not a pair: its mean is not the centre.
    other = zoom_roster.anomaly_start(centre, member, mean, tmp / "other.nc", sign=-1, scale=0.7)
    assert zoom_roster.pair_check(centre, tmp / "plus.nc", tmp / "other.nc", plus, other)["refusals"]


def test_mass_and_pressure_are_rebuilt_so_the_start_stays_in_the_centres_balance(starts):
    tmp, centre, member, mean = starts
    receipt = zoom_roster.anomaly_start(centre, member, mean, tmp / "plus.nc", sign=1, scale=1.0)
    hydro = receipt["checks"]["hydrostatic"]
    assert hydro["ratio"] <= zoom_roster.HYDROSTATIC_RATIO
    # Theta moved with no mass rebuild: the start leaves the balance and is refused.
    with netCDF4.Dataset(tmp / "plus.nc", "r+") as d:
        d["rho"][0, 100:200, :] = np.asarray(d["rho"][0, 100:200, :]) * 1.01
    assert "hydrostatic" in zoom_roster.start_checks(centre, tmp / "plus.nc")["refusals"][0]


def test_a_start_at_rest_keeps_its_members_whose_rounding_is_a_little_larger(tmp_path):
    # THE BREAKAGE (GFS start of the whole earth, 23 Dec 2026): the start's own largest residual was 0.0005 Pa/m, the
    # rounding of its file, and 8 of 8 sound members were refused at 1.01 times that.
    state = column_state(np.random.default_rng(5))
    centre = write_init(tmp_path / "centre.nc", state, np.random.default_rng(1))
    mean = write_init(tmp_path / "mean.nc", column_state(np.random.default_rng(6)), np.random.default_rng(2))
    past = 0
    for number in range(6):
        member = write_init(tmp_path / "member.nc", column_state(np.random.default_rng(6), warm=0.3 + 0.2 * number,
                                                                 wet=1.02), np.random.default_rng(2), u_shift=1.0)
        for sign in (1, -1):
            receipt = zoom_roster.anomaly_start(centre, member, mean, tmp_path / "out.nc", sign=sign, scale=1.0)
            hydro = receipt["checks"]["hydrostatic"]
            assert receipt["outcome"] == "made", receipt["refusals"]
            assert hydro["start_max_residual"] < zoom_roster.HYDROSTATIC_FLOOR
            past += hydro["ratio"] > zoom_roster.HYDROSTATIC_RATIO
    assert past         # at least one of them was refused before


def test_a_pair_on_a_start_that_is_not_quite_at_rest_is_centred_in_pressure_too(starts):
    # THE BREAKAGE: rebuilt whole, both members lost the centre's own small imbalance: 2.1 hPa off it, the same way.
    tmp, centre, member, mean = starts
    for sign, name in ((1, "plus.nc"), (-1, "minus.nc")):
        assert zoom_roster.anomaly_start(centre, member, mean, tmp / name, sign=sign, scale=0.2)["outcome"] == "made"
    with netCDF4.Dataset(centre) as c, netCDF4.Dataset(tmp / "plus.nc") as p, netCDF4.Dataset(tmp / "minus.nc") as m:
        for name in ("pressure", "surface_pressure"):
            middle = (np.asarray(p[name][0], np.float64) + np.asarray(m[name][0], np.float64)) / 2
            assert np.max(np.abs(middle - c[name][0])[:30]) < 10.0, name       # Pa; 180 Pa before


def test_bounds_cap_the_anomaly_and_a_member_mostly_past_them_is_refused(starts):
    tmp, centre, member, mean = starts
    receipt = zoom_roster.anomaly_start(centre, member, mean, tmp / "big.nc", sign=1, scale=3.0,
                                        bounds={**zoom_roster.BOUNDS, "wind": 1.0})
    assert receipt["outcome"] == "refused" and not (tmp / "big.nc").exists()
    assert any(r.startswith("u:") for r in receipt["refusals"])
    assert receipt["capped"]["u"]["max_abs"] == pytest.approx(1.0)


def test_vapour_moves_by_ratio_never_below_zero_and_saturation_is_reported_not_refused(starts):
    # The breakage (r600, 2026-12-10T18): an additive vapour anomaly drove vapour below zero in up to 4.98 % of a
    # level's cells (dry air aloft) and the member was refused. As a ratio it cannot.
    tmp, centre, member, mean = starts
    # A dry centre (30 % of the mean's vapour) and a member 25 % drier than its mean: the difference exceeds the
    # centre's vapour everywhere it has some, so an additive anomaly would go below zero; the ratio makes it 25 % drier.
    dry = write_init(tmp / "dry-centre.nc", column_state(np.random.default_rng(6), wet=0.3, imbalance=2e-3),
                     np.random.default_rng(1))
    wet = write_init(tmp / "wet.nc", column_state(np.random.default_rng(6), wet=1.4), np.random.default_rng(2))
    receipt = zoom_roster.anomaly_start(dry, member, wet, tmp / "dry.nc", sign=1, scale=1.0)
    assert receipt["outcome"] == "made", receipt["refusals"]
    with netCDF4.Dataset(dry) as c, netCDF4.Dataset(tmp / "dry.nc") as d, netCDF4.Dataset(member) as x,             netCDF4.Dataset(wet) as y:
        q, qc = np.asarray(d["qv"][0], np.float64), np.asarray(c["qv"][0], np.float64)
        assert q.min() >= 0.0 and np.all(q[qc > 0] <= qc[qc > 0])
        moist = qc > 1e-3                                  # where vapour is far above the ratio's 0.01 g/kg offset
        assert np.allclose(q[moist] / qc[moist], 0.75, atol=0.01)
        additive = qc + np.asarray(x["qv"][0], np.float64) - np.asarray(y["qv"][0], np.float64)
        assert (additive[qc > 0] < 0).all()                                   # the difference would have gone below
    wet = write_init(tmp / "wet3.nc", column_state(np.random.default_rng(6), wet=3.0), np.random.default_rng(2))
    # A centre near saturation (cloud air) and a member 20 % wetter than the mean: the moistened air is held at
    # saturation, reported per level, and the member is made.
    near = write_init(tmp / "near.nc", column_state(np.random.default_rng(5), wet=1.55, imbalance=2e-3),
                      np.random.default_rng(1))
    wetter = write_init(tmp / "wetter.nc", column_state(np.random.default_rng(6), wet=1.2), np.random.default_rng(2))
    moist = zoom_roster.anomaly_start(near, wetter, mean, tmp / "moist.nc", sign=1, scale=1.0)
    assert moist["outcome"] == "made", moist["refusals"]
    assert moist["vapour_clipped"]["worst_share"] > zoom_roster.REFUSE_SHARE
    assert max(moist["vapour_clipped"]["vapour_removed_share_per_level"]) > 0
    # Far wetter than the bound allows (3 x): refused by the vapour bound, a donor fault's mark.
    far = zoom_roster.anomaly_start(centre, wet, mean, tmp / "far.nc", sign=1, scale=1.0)
    assert far["outcome"] == "refused" and any(r.startswith("qv:") for r in far["refusals"])


def test_an_untouched_field_that_moved_refuses_the_start(starts):
    tmp, centre, member, mean = starts
    zoom_roster.anomaly_start(centre, member, mean, tmp / "plus.nc", sign=1, scale=1.0)
    with netCDF4.Dataset(tmp / "plus.nc", "r+") as d:
        d["qc"][0, 0, 3] = 2e-4
    assert "qc" in zoom_roster.start_checks(centre, tmp / "plus.nc")["untouched"]["differ"]


def test_three_inits_on_different_meshes_are_refused(starts):
    tmp, centre, member, mean = starts
    with netCDF4.Dataset(member, "r+") as d:
        d["indexToCellID"][0] = 99999
    with pytest.raises(zoom_roster.RosterRefusal, match="indexToCellID"):
        zoom_roster.anomaly_start(centre, member, mean, tmp / "x.nc", sign=1, scale=1.0)


def test_a_lower_boundary_row_moves_soil_moisture_within_porosity_and_open_water_only(starts):
    tmp, centre, _, _ = starts
    receipt = zoom_roster.lower_boundary_start(centre, tmp / "lb.nc", soil_moisture_scale=1.8, sst_offset_k=0.5)
    assert receipt["outcome"] == "made", receipt["refusals"]
    with netCDF4.Dataset(centre) as c, netCDF4.Dataset(tmp / "lb.nc") as d:
        land = np.asarray(c["landmask"][:]) == 1
        assert np.allclose(d["smois"][0][land], 0.476)              # silt loam held at its porosity (0.30 x 1.8 = 0.54)
        assert np.array_equal(d["smois"][0][~land], c["smois"][0][~land])
        assert np.allclose(d["sst"][0][~land], 296.5) and np.array_equal(d["sst"][0][land], c["sst"][0][land])
        assert np.array_equal(d["theta"][:], c["theta"][:]) and np.array_equal(d["qv"][:], c["qv"][:])
    assert receipt["soil"]["held_at_porosity"] > 0


# ----------------------------------------------------------------------------------------------- the donor mean
def wps_file(path, slabs):
    """A version-5 WPS intermediate with one lat-lon field per (name, values)."""
    def record(payload):
        return struct.pack(">i", len(payload)) + payload + struct.pack(">i", len(payload))
    out = b""
    for name, values in slabs:
        ny, nx = values.shape
        out += record(struct.pack(">i", 5))
        out += record(b"2026-12-10_18:00:00".ljust(24) + struct.pack(">f", 6.0) + b"NCEP GEFS".ljust(32)
                      + name.encode().ljust(9) + b"K".ljust(25) + b"test".ljust(46) + struct.pack(">f", 85000.0)
                      + struct.pack(">iii", nx, ny, 0))
        out += record(b"SWCORNER" + struct.pack(">fffff", 0.0, 0.0, 0.5, 0.5, 6371.229))
        out += record(struct.pack(">i", 0))
        out += record(values.astype(">f4").tobytes())
    path.write_bytes(out)
    return path


def test_the_donor_mean_is_the_members_mean_record_for_record(tmp_path):
    rng = np.random.default_rng(0)
    fields = [[("TT", rng.normal(280, 5, (3, 4))), ("UU", rng.normal(0, 5, (3, 4)))] for _ in range(4)]
    files = [wps_file(tmp_path / f"m{i}", f) for i, f in enumerate(fields)]
    made = zoom_roster.mean_intermediate(files, tmp_path / "mean" / "MET")
    assert made["fields"] == 2
    from woof.hex.wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(tmp_path / "mean" / "MET") as reader:
        got = {f.field: f.values for f in reader.iter_fields()}
    for index, name in enumerate(("TT", "UU")):
        want = np.mean([f[index][1].astype(np.float32).astype(np.float64) for f in fields], axis=0)
        assert np.allclose(np.asarray(got[name], np.float64).reshape(-1), want.T.reshape(-1).astype(np.float32)
                           .astype(np.float64)) or np.allclose(np.sort(np.asarray(got[name]).ravel()),
                                                               np.sort(want.astype(np.float32).ravel()))
    other = wps_file(tmp_path / "short", [("TT", rng.normal(280, 5, (3, 4)))])
    with pytest.raises(zoom_roster.RosterRefusal, match="record layout"):
        zoom_roster.mean_intermediate([files[0], other], tmp_path / "bad")


# ------------------------------------------------------------------------------------------ the door makes the starts
def test_the_door_derives_the_pair_once_its_starts_exist_and_feeds_it_checked(tmp_path, starts):
    _, centre, member, mean = starts
    doc = roster()
    doc["rows"] = [r for r in doc["rows"] if r["id"] in ("m1", "m3", "m4")]
    _, zoom = door(tmp_path / "d", doc)
    zoom.plan(load_table(), None, None, 0)
    sources = {"start": centre, "donor": member, "donor-mean": mean}

    def stage(argv, name, folder, reap_after=None):
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if "--from-decoded" in argv:
            role = next(i["role"] for i in zoom.inputs.values() if Path(i["init_dir"]) == out)
            (out / "init.nc").write_bytes(Path(sources[role]).read_bytes())
        return {"returncode": 0, "wall_seconds": 0.1, "log": str(folder / f"{name}.log")}

    def mean_stage(item, attempt):
        item["seconds"]["decode"] = 0.1
        return None
    zoom._stage = stage
    zoom._prepare_mean = mean_stage
    import queue as _queue
    zoom.feed = _queue.Queue()
    zoom.start(["py"], [], {})
    zoom.static_built(tmp_path / "g", tmp_path / "s", tmp_path / "v")
    zoom.wait_prepared()
    fed = []
    while not zoom.feed.empty():
        fed.append(zoom.feed.get()["key"])
    assert sorted(fed) == ["m1", "m3", "m4"] and zoom.missing == []
    assert zoom.pairs[0]["checked"]["refusals"] == []
    record = json.loads((tmp_path / "d" / "run" / "members" / "m4" / "roster-member.json").read_text())
    assert record["perturbation_receipt"]["outcome"] == "made" and record["perturbation_receipt"]["pair"]["with"] == "m3"
    assert record["perturbation_receipt"]["checks"]["untouched"]["differ"] == []


def test_a_pair_whose_donor_failed_is_missing_with_the_reason(tmp_path, starts):
    _, centre, member, mean = starts
    doc = roster()
    doc["rows"] = [r for r in doc["rows"] if r["id"] in ("m1", "m3", "m4")]
    _, zoom = door(tmp_path / "d", doc)
    zoom.plan(load_table(), None, None, 0)

    def stage(argv, name, folder, reap_after=None):
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if out.parent.parent.name == "donors" and "--stop-after" in argv:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.log").write_text("woof hex: GEFS gep07 f006 is not posted (HTTP 404)\n")
            return {"returncode": 1, "wall_seconds": 0.1, "log": str(folder / f"{name}.log")}
        if "--from-decoded" in argv:
            (out / "init.nc").write_bytes(Path(centre).read_bytes())
        return {"returncode": 0, "wall_seconds": 0.1, "log": str(folder / f"{name}.log")}
    zoom._stage = stage
    zoom._prepare_mean = lambda item, attempt: None
    zoom.start(["py"], [], {})
    zoom.static_built(tmp_path / "g", tmp_path / "s", tmp_path / "v")
    zoom.wait_prepared()
    lost = {m["key"]: m for m in zoom.missing}
    assert sorted(lost) == ["m3", "m4"] and "donor-gefs-2026-12-10T12-f006-m07" in lost["m3"]["reason"]
    assert [m["key"] for m in zoom.alive()] == ["m1"]


def test_the_pool_is_written_beside_the_forecasts_and_no_products_draws_nothing(tmp_path, monkeypatch):
    """tests/test_member_pool.py holds the pool itself; here, when the door writes it and what it draws besides."""
    from woof.hex import member_pool

    _, zoom = door(tmp_path, None, "--no-products")
    assert zoom.lattice.window.startswith("lambert:30.5,-80.5,3000.0,500,367,")
    zoom.plan(load_table(), None, None, 0)
    zoom.stages["prepare"] = {}

    class Status:
        def __getattr__(self, name):
            return lambda *a, **k: None
    zoom.status = Status()
    events = []

    class Beside:
        def __init__(self, run, doc, members, *, grid, lattice, env, card):
            self.members = members
            assert (grid, lattice, card) == (Path("g.nc"), zoom.lattice, "0")
            assert [(m["key"], m["member_index"]) for m in members] == [("m1", 0), ("m3", 2), ("m4", 3), ("m7", 5)]

        def start(self):
            events.append("pool")

        def finish(self, lost):
            events.append(("finish", lost))
            return {m["key"]: {"folder": "x", "frames": 49} for m in self.members}

        def stop(self):
            events.append("stop")
    monkeypatch.setattr(member_pool, "PoolBeside", Beside)

    def forecasts(value, members, args, status, env, live=False, ensemble=None, group_size=None, prefix="",
                  mesh_kind="global"):
        assert events[0] == "pool" and live is False        # before the first forecast, and no member's maps drawn live
        for member in members:
            failed = member["key"] == "m7"
            member.update(forecast_returncode=1 if failed else 0, forecast=str(tmp_path / member["key"]), group="g01")
        return {"groups": [{"group": "g01", "seconds": 1.0}], "members_per_group": 1, "cards_per_member": 1,
                "cards": ["0"], "cards_unused": []}
    monkeypatch.setattr(global_ensemble, "run_forecasts", forecasts)
    monkeypatch.setattr(zoom, "_first_hour_noise", lambda: {})
    monkeypatch.setattr(zoom, "wait_prepared", lambda: None)
    for name in ("_member_products", "_ensemble_products", "_view_windows"):
        monkeypatch.setattr(zoom, name, lambda *a, **k: pytest.fail("a map was drawn"))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    zoom.run({"paths": {"work": str(tmp_path / "run"), "grid": "g.nc"}})
    assert events == ["pool", ("finish", ["m7"]), "stop"]
    outcome = {key: json.loads((tmp_path / "run" / "members" / key / "roster-member.json").read_text())["outcome"]
               for key in ("m1", "m3", "m4", "m7")}
    assert outcome == {"m1": "succeeded", "m3": "succeeded", "m4": "succeeded", "m7": "failed"}
    assert "skipped" in zoom.stages["ensemble-products"]


def test_the_rosters_words_without_a_roster_are_refused_on_mesh_plan(tmp_path):
    arguments = parse("--point", "35.5,-97.5", "--generate", "--run", "--out-dir", str(tmp_path), "--no-products",
                      "--lattice", "e.toml")
    with pytest.raises(ZoomEnsembleRefusal, match="--lattice, --no-products belongs to a member roster"):
        zoom_ensemble_door(arguments)


def test_ensemble_maps_of_a_roster_read_every_member_from_the_rosters_cycle(tmp_path, monkeypatch):
    # The breakage: a member started 6 h before the roster's cycle (an older analysis) made the zoom door's ensemble
    # maps refuse ("the members start at different times").
    from woof.hex import ensemble_products

    def inputs(row):
        start = row["start"]
        frames = {f"2026-12-10_{h:02d}:00:00": tmp_path / f"{row['key']}-{h}" for h in range(int(start[11:13]), 21)}
        return {"key": row["key"], "forecast": tmp_path, "mesh": tmp_path / "g", "init": None, "start": start,
                "frames": frames}
    record = {"schema": ensemble_products.ZOOM_SCHEMA, "roster": {"cycle": CYCLE}, "source": "hrrr-gfs"}
    rows = [{"key": "m1", "start": "2026-12-10_18:00:00"}, {"key": "m8", "start": "2026-12-10_12:00:00"}]
    monkeypatch.setattr(ensemble_products, "read_ensemble", lambda run: (record, rows, []))
    monkeypatch.setattr(ensemble_products, "member_inputs", inputs)
    monkeypatch.setattr(ensemble_products, "check_one_mesh", lambda items: tmp_path / "g")
    seen = {}

    def stop(items):
        seen.update({i["key"]: (i["start"], sorted(i["frames"])) for i in items})
        raise RuntimeError("stop")
    monkeypatch.setattr(ensemble_products, "check_one_start", stop)
    with pytest.raises(RuntimeError):
        ensemble_products.run_ensemble_products(tmp_path, out=tmp_path / "out")
    assert seen["m8"] == seen["m1"] == ("2026-12-10_18:00:00", ["2026-12-10_18:00:00", "2026-12-10_19:00:00",
                                                                "2026-12-10_20:00:00"])
    record.pop("roster")
    seen.clear()
    with pytest.raises(RuntimeError):
        ensemble_products.run_ensemble_products(tmp_path, out=tmp_path / "out")
    assert seen["m8"][0] == "2026-12-10_12:00:00"          # without a roster nothing changes


def test_the_product_end_is_reported_as_written_and_the_first_hour_noise_against_the_control(tmp_path):
    _, zoom = door(tmp_path, None)
    zoom.plan(load_table(), None, None, 0)

    class Status:
        def __getattr__(self, name):
            return lambda *a, **k: None
    zoom.status = Status()
    run = tmp_path / "run"
    for key, wobble in (("m1", 10.0), ("m3", 11.0)):
        member = zoom.member(key)
        folder = run / "ensemble" / "g01" / key
        folder.mkdir(parents=True)
        init = folder / "init.nc"
        for path, value in ((init, 100000.0), (folder / "history.2026-12-10_18.00.00.nc", 100000.0),
                            (folder / "history.2026-12-10_19.00.00.nc", 100000.0 + wobble)):
            with netCDF4.Dataset(path, "w") as d:
                d.createDimension("Time", None)
                d.createDimension("nCells", 4)
                d.createVariable("surface_pressure", "f4", ("Time", "nCells"))[:] = np.full((1, 4), value)
        member.update(forecast=str(folder), forecast_returncode=0, init=str(init))
    (run / "ensemble" / "g01" / "m1" / "history.2026-12-12_18.00.00.nc").write_bytes(b"")
    zoom._hour_48(force=True)
    assert zoom.member("m1")["hour_48_written"]["file"] == "history.2026-12-12_18.00.00.nc"
    assert "hour_48_written" not in zoom.member("m3")
    noise = zoom._first_hour_noise()
    assert noise["control"] == "m1" and noise["control_mean_abs_dps_pa"] == pytest.approx(10.0)
    assert noise["members"]["m3"]["ratio"] == pytest.approx(1.1)


def test_a_limited_area_donor_is_refused_on_the_zoom_globe_and_ecmwf_members_are_planned():
    doc = roster()
    doc["donors"]["refs"] = {"cycle": "2026-12-10T12", "validAt": CYCLE}
    doc["donors"]["ecmwf-ens"] = {"cycle": "2026-12-10T12", "validAt": CYCLE}
    doc["rows"] = [doc["rows"][0],
                   {"id": "r", "engine": "hex", "start": "centre",
                    "perturbation": {"kind": "anomaly", "donor": "refs", "member": 2, "sign": 1, "scale": 1.0}},
                   {"id": "e", "engine": "hex", "start": "centre",
                    "perturbation": {"kind": "anomaly", "donor": "ecmwf-ens", "member": 12, "sign": -1, "scale": 0.7}}]
    members = plan(doc)
    assert "covers a limited area" in members["r"]["refused"]
    assert (members["e"]["perturbation"]["row"], members["e"]["perturbation"]["members"]) == ("ifs-ens", [1, 50])


def test_prepare_only_makes_every_start_and_asks_for_no_card(tmp_path, starts, monkeypatch):
    # The breakage: on a host with no card, the queue-form door asked for its card as soon as the first start was made
    # and stopped ("CUDA_VISIBLE_DEVICES exposes no valid unique GPU allocation"), cancelling every other start.
    _, centre, member, mean = starts
    doc = roster()
    doc["rows"] = [r for r in doc["rows"] if r["id"] in ("m1", "m3", "m4")]
    arguments, zoom = door(tmp_path / "d", doc, "--prepare-only")
    assert arguments.prepare_only
    zoom.plan(load_table(), None, None, 0)
    sources = {"start": centre, "donor": member, "donor-mean": mean}

    def stage(argv, name, folder, reap_after=None):
        out = Path(argv[argv.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if "--from-decoded" in argv:
            role = next(i["role"] for i in zoom.inputs.values() if Path(i["init_dir"]) == out)
            (out / "init.nc").write_bytes(Path(sources[role]).read_bytes())
            assert (out / "inside" / "met" / "hour").is_file()      # the halves' files are there until the start is
        else:
            (out / "inside" / "met").mkdir(parents=True)
            (out / "outside").mkdir()
            (out / "inside" / "met" / "hour").write_bytes(bytes(4096))
            (out / "outside" / "init.nc").write_bytes(bytes(4096))
            (out / "outside" / "receipt.json").write_text("{}")
        return {"returncode": 0, "wall_seconds": 0.1, "log": str(folder / f"{name}.log")}
    zoom._stage = stage
    zoom._prepare_mean = lambda item, attempt: stage(["--out-dir", item["init_dir"]], "mean", tmp_path) and None
    monkeypatch.setattr(global_ensemble, "run_forecasts", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    zoom.start(["py"], [], {})
    zoom.static_built(tmp_path / "g", tmp_path / "s", tmp_path / "v")
    result = zoom.run({"paths": {"work": str(tmp_path / "d" / "run")}})
    assert result["prepare_only"] and sorted(result["prepared"]) == ["m1", "m3", "m4"] and result["missing"] == []
    assert [m["outcome"] for m in zoom.members] == ["prepared"] * 3
    record = json.loads((tmp_path / "d" / "run" / "ensemble.json").read_text())
    assert record["stages"]["prepare_only"] is True and record["pairs"][0]["checked"]["refusals"] == []
    for item in zoom.inputs.values():           # a start keeps itself and its receipts, not what it was made from
        left = sorted(str(p.relative_to(item["init_dir"])) for p in Path(item["init_dir"]).rglob("*") if p.is_file())
        assert left == ["init.nc", "outside/receipt.json"] and item["spent_bytes"] == 8192
    assert [m["outcome"] for m in record["members"]] == ["prepared"] * 3


def test_prepare_only_alone_is_refused_not_ignored(tmp_path):
    arguments = parse("--point", "35.5,-97.5", "--generate", "--run", "--out-dir", str(tmp_path), "--prepare-only")
    with pytest.raises(ZoomEnsembleRefusal, match="--prepare-only"):
        zoom_ensemble_door(arguments)


@pytest.mark.parametrize("builder", ["anomaly_start", "lower_boundary_start"])
def test_derived_starts_open_netcdf_only_under_the_process_lock(builder, tmp_path, monkeypatch):
    """netCDF-C and HDF5 are not thread-safe: the derived-start builders, run from the ensemble's preparation
    threads, open their files only while holding woof.hex.netcdf_lock.NETCDF (two at once ended G0 with a
    segmentation fault)."""

    import netCDF4
    from woof.hex import zoom_roster
    from woof.hex.netcdf_lock import NETCDF

    class Opened(Exception):
        pass

    def fake_dataset(*args, **kwargs):
        raise Opened(NETCDF._is_owned())

    monkeypatch.setattr(netCDF4, "Dataset", fake_dataset)
    monkeypatch.setattr(zoom_roster, "_copy", lambda source, target: None)
    held = []
    for _ in range(2):
        try:
            if builder == "anomaly_start":
                zoom_roster.anomaly_start(tmp_path / "c.nc", tmp_path / "m.nc", tmp_path / "a.nc", tmp_path / "o.nc",
                                          sign=1, scale=1.0)
            else:
                zoom_roster.lower_boundary_start(tmp_path / "c.nc", tmp_path / "o.nc", soil_moisture_scale=1.0,
                                                 sst_offset_k=0.0)
        except Opened as opened:
            held.append(opened.args[0])
        except Exception as other:  # a builder that wraps the open in its own refusal keeps the cause
            cause = other.__cause__ or other.__context__
            assert isinstance(cause, Opened), other
            held.append(cause.args[0])
    assert held == [True, True]
    assert not NETCDF._is_owned()
