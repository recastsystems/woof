# SPDX-License-Identifier: Apache-2.0
"""The aim of ``hillclimb edit`` places an edit only from a gradient that passed its own check."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from woof.hex.hillclimb import edit as edit_door
from woof.hex.hillclimb import edit_aim
from woof.hex.hillclimb.edit_spec import EditRefusal

AIM = {"measure": {"metric": "ps", "lat": 37.0, "lon": -101.7, "radius_km": 300, "steps": 3}, "goal": "decrease",
       "edit": {"kind": "thermal", "delta_t_k": 1.0}, "add_member": True}
PASSED = {"verdict": "PASS"}


def _run(tmp_path: Path, monkeypatch, *, code: int, writes: tuple[str, ...], check=None):
    """An edit run whose sensitivity job writes ``writes`` and ends with ``code``; ``found`` is what its folder held."""
    found = []

    class Job:
        def __init__(self, name, argv, env, log, prefix):
            self.out, self.log = Path(argv[argv.index("--out") + 1]), Path(log)

        def run(self):
            found.append(sorted(p.name for p in self.out.glob("*")))
            self.out.mkdir(parents=True, exist_ok=True)
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.log.write_text("woof hex sensitivity: last line\n", encoding="utf-8")
            for name in writes:
                (self.out / name).write_bytes(b"new")
            if check is not None:
                (self.out / "receipt.json").write_text(json.dumps({"check": check}), encoding="utf-8")
            return {"returncode": code, "log": str(self.log)}

    monkeypatch.setattr(edit_door, "Forecast", Job)
    read = []
    monkeypatch.setattr(edit_aim, "propose", lambda aim, gradient, init, leave_out=(): read.append(Path(gradient)) or {
        "proposed_edit": {"kind": "thermal"}, "columns_left_out": len(leave_out)})
    run = SimpleNamespace(out=tmp_path, spec={"base": {"mesh": "global-120km", "suite": "gfs_v17", "history_every_hours": 6.0}, "aim": AIM,
                                              "members": [{"name": "mine", "edits": []}]},
                          base={"init": tmp_path / "init.nc", "forecast_argv": ["forecast", "--mesh", "x1.40962"]},
                          prefix=[], one_lease=None, receipt={}, save=lambda: None, found=found)
    return run, read


def _reach(share, places, columns=()):
    return {"share": share, "places_edits": places, "words": f"a 1 K edit gets about {100 * share:.0f} %",
            "where": {"columns": list(columns), "of_columns": 40962}}


@pytest.mark.parametrize("code, name, check, word", [
    (3, "sensitivity.FAILED-CHECK.nc", {"verdict": "FAIL", "reach": _reach(0.9, True)}, "failed"),
    (4, "sensitivity.NOT-JUDGEABLE.nc", {"verdict": "NOT JUDGEABLE"}, "NOT JUDGEABLE"),
    (0, "sensitivity.nc", {"verdict": "RIGHT DERIVATIVE, THE FORWARD BENDS", "reach": _reach(0.4, False)}, "40 %")])
def test_a_gradient_its_own_check_withheld_places_no_edit(tmp_path, monkeypatch, code, name, check, word):
    """Exit 0 says the derivative is right. Whether the model follows it to the size of an edit is the check's other
    answer, and a gradient it follows by 0.4 places none."""
    run, read = _run(tmp_path, monkeypatch, code=code, writes=(name,), check=check)
    with pytest.raises(EditRefusal) as refused:
        edit_aim.run_aim(run, AIM)
    text = str(refused.value)
    assert word in text and name in text and "places no edit" in text
    assert "wrote no gradient" not in text and not read


def test_a_job_that_stopped_does_not_leave_an_older_gradient_in_use(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a set run again into its folder, whose sensitivity job ran out of card memory, read
    the gradient the earlier run had left there and placed the edit by it."""
    old = tmp_path / "aim" / "sensitivity" / "sensitivity.nc"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old")
    run, read = _run(tmp_path, monkeypatch, code=1, writes=())
    with pytest.raises(EditRefusal, match=r"stopped \(exit 1\)"):
        edit_aim.run_aim(run, AIM)
    assert not read


def test_a_withheld_mark_left_by_an_earlier_run_does_not_name_this_one(tmp_path, monkeypatch):
    old = tmp_path / "aim" / "sensitivity" / "sensitivity.FAILED-CHECK.nc"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old")
    run, read = _run(tmp_path, monkeypatch, code=0, writes=("sensitivity.nc",), check=PASSED)
    record = edit_aim.run_aim(run, AIM)
    assert read == [tmp_path / "aim" / "sensitivity" / "sensitivity.nc"] and record["proposed_edit"]
    assert json.loads((tmp_path / "aim" / "aim.json").read_text(encoding="utf-8"))["mesh"] == "global-120km"


def test_a_set_run_again_gives_the_job_an_empty_folder(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: the door refuses a folder that already holds a physics start, so an aimed set run
    again into its folder never took a new gradient."""
    start = tmp_path / "aim" / "sensitivity" / "start" / "init.nc"
    start.parent.mkdir(parents=True)
    start.write_bytes(b"old")
    kept = tmp_path / "aim" / "base" / "init" / "init.nc"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"start")
    run, read = _run(tmp_path, monkeypatch, code=0, writes=("sensitivity.nc",), check=PASSED)
    edit_aim.run_aim(run, AIM)
    assert run.found == [[]] and read and kept.is_file()
    said = json.loads((tmp_path / "aim/aim.json").read_text())
    assert said["predicted_for_hour"] > 0 and said["history_frame_then"] is False and "every 6 h" in said["prediction_words"]


def test_the_set_goes_on_without_the_aimed_member(tmp_path, monkeypatch):
    run, _ = _run(tmp_path, monkeypatch, code=3, writes=("sensitivity.FAILED-CHECK.nc",), check={"verdict": "FAIL"})
    said = []
    owner = next(c for c in vars(edit_door).values() if isinstance(c, type) and "_aim" in vars(c))
    owner._aim(run, SimpleNamespace(note=said.append))
    assert [m["name"] for m in run.spec["members"]] == ["mine"]
    assert "failed" in run.receipt["aim"]["refused"] and any("aim refused" in s for s in said)


@pytest.mark.parametrize("code, name, verdict", [(0, "sensitivity.nc", "RIGHT DERIVATIVE, THE FORWARD BENDS"),
                                                 (4, "sensitivity.NOT-JUDGEABLE.nc", "NOT JUDGEABLE")])
def test_a_gradient_the_model_follows_places_the_edit_without_the_columns_that_bend(tmp_path, monkeypatch, code, name,
                                                                                     verdict):
    """At 120 km the model answers a 0.3 K change by 0.90 of what a right gradient predicts: the aim refused it."""
    run, read = _run(tmp_path, monkeypatch, code=code, writes=(name,),
                     check={"verdict": verdict, "reach": _reach(0.9, True, (3, 4, 5))})
    record = edit_aim.run_aim(run, AIM)
    assert read == [tmp_path / "aim" / "sensitivity" / name]
    assert record["columns_left_out"] == 3 and "90 %" in record["sensitivity_reach"]
    assert record["sensitivity_verdict"] == verdict and record["sensitivity_argv"][-2:] == ["--check", "one"]


def test_a_moisture_aim_says_that_the_check_judged_only_the_temperature(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(tmp_path / "sensitivity.nc", "w") as ds:
        ds.createDimension("nCells", 3)
        ds.createVariable("dJ_dtheta_m", "f8", ("nCells",))[:] = 0.0
    with pytest.raises(edit_aim.EditRefusal, match="no dJ_dqv") as plain:
        edit_aim._read_gradient(tmp_path / "sensitivity.nc", "dJ_dqv", 3)
    assert "thermal" not in str(plain.value)
    (tmp_path / "sensitivity.UNCHECKED.nc").write_bytes(b"")
    with pytest.raises(edit_aim.EditRefusal, match="could not judge that field.*thermal"):
        edit_aim._read_gradient(tmp_path / "sensitivity.nc", "dJ_dqv", 3)


# ------------------------------------------------------------------------------------------------ the place and the sign
PLACE = {"kind": "thermal", "region": {"circle": {"lat": 40.0, "lon": -100.0, "radius_km": 1200, "taper_km": 600}},
         "layer": {"bottom_hpa": 850, "top_hpa": 500}, "delta_t_k": 1.0}
ASKED = {"measure": {"metric": "ps", "lat": 40.0, "lon": -100.0, "radius_km": 1500, "steps": 3}, "goal": "decrease",
         "search": {"circle": {"lat": 40.0, "lon": -100.0, "radius_km": 1500, "taper_km": 0}}}


@pytest.fixture(scope="module")
def start(tmp_path_factory):
    import test_hillclimb_edit as small
    rng = np.random.default_rng(11)
    mesh = small.sphere()
    return small.write_start(tmp_path_factory.mktemp("aim") / "start.nc", mesh, small.columns(mesh["n"], rng), rng)


def _gradient(folder: Path, start: Path, **fields) -> Path:
    """A sensitivity file (levels first, as the door writes it) with the fields given, cells or edges by their name."""
    path = folder / "sensitivity.nc"
    with netCDF4.Dataset(path, "w") as out:
        for name, values in fields.items():
            rows = "nEdges" if name == "dJ_drho_u" else "nCells"
            for dim, size in ((rows, values.shape[0]), ("nVertLevels", values.shape[1])):
                if dim not in out.dimensions:
                    out.createDimension(dim, size)
            out.createVariable(name, "f4", ("nVertLevels", rows))[:] = values.T
    return path


def _random(start: Path, wind: float = 1.0) -> dict:
    rng = np.random.default_rng(5)
    with netCDF4.Dataset(start) as ds:
        cells, edges, levels = (len(ds.dimensions[n]) for n in ("nCells", "nEdges", "nVertLevels"))
    return {"dJ_dtheta_m": rng.normal(size=(cells, levels)), "dJ_drho": rng.normal(size=(cells, levels)) * 200.0,
            "dJ_drho_u": rng.normal(size=(edges, levels)) * wind}


@pytest.mark.parametrize("balance", ["balanced", "hydrostatic", "none"])
def test_the_prediction_is_the_gradient_times_everything_the_member_is_given(tmp_path, start, balance):
    """Against the two files themselves: the start, and the start its member runs from."""
    from woof.hex.hillclimb import edit_apply
    fields = _random(start)
    out = edit_aim.propose({**ASKED, "edit": {**PLACE, "balance": balance}}, _gradient(tmp_path, start, **fields), start)
    edit_apply.apply_edits([out["proposed_edit"]], start, tmp_path / "member.nc")

    def state(path):
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_mask(False)
            theta, qv, rho, u = (np.asarray(ds[n][0], float) for n in ("theta", "qv", "rho", "u"))
            pair = np.asarray(ds["cellsOnEdge"][:]) - 1
        ratio = edit_apply.RV / edit_apply.RD
        return theta * (1 + ratio * qv), rho, 0.5 * (rho[pair[:, 0]] + rho[pair[:, 1]]) * u
    (t0, r0, m0), (t1, r1, m1) = state(start), state(tmp_path / "member.nc")
    g = {k: v.astype("f4").astype(float) for k, v in fields.items()}
    whole = {"temperature": np.sum(g["dJ_dtheta_m"] * (t1 - t0)),
             "density": np.sum((g["dJ_dtheta_m"] * t0 / r0 + g["dJ_drho"]) * (r1 - r0)), "wind": np.sum(g["dJ_drho_u"] * (m1 - m0))}
    parts = out["predicted_parts"]
    assert set(parts) == ({"temperature"} if balance == "none" else set(whole))
    for name, value in parts.items():
        assert value == pytest.approx(whole[name], abs=2e-3 * sum(abs(v) for v in whole.values())), name
    assert out["predicted_change"] == pytest.approx(sum(parts.values())) and out["predicted_change"] < 0
    assert out["top"][0]["predicted_change"] == pytest.approx(-abs(out["predicted_change"]) * out_sign(out), rel=0.05)


def out_sign(out) -> float:
    return 1.0 if out["proposed_edit"]["delta_t_k"] > 0 else -1.0


def test_the_wind_of_a_balanced_edit_decides_its_sign(tmp_path, start):
    """THE BREAKAGE THIS PREVENTS: warming lowers the pressure by its temperature alone and raises it by its balanced wind;
    the aim read the first part alone and gave the goal "decrease" the edit that raises it."""
    from woof.hex.hillclimb import edit_apply
    from woof.hex.hillclimb.edit_spec import edit_with_defaults
    fields = _random(start)
    warm = {**PLACE, "balance": "balanced"}
    state = edit_apply.StartState(start)
    was = edit_apply.edit_change(state, edit_with_defaults(warm))
    wind = np.zeros_like(fields["dJ_drho_u"])
    wind[was["edges"]] = was["u"][1] - was["u"][0]
    fields = {"dJ_dtheta_m": np.full_like(fields["dJ_dtheta_m"], -1.0), "dJ_drho": np.zeros_like(fields["dJ_drho"]),
              "dJ_drho_u": wind * 1e3}
    here = {**ASKED, "search": {"circle": {"lat": 40.0, "lon": -100.0, "radius_km": 400, "taper_km": 0}}}
    gradient = _gradient(tmp_path, start, **fields)
    balanced = edit_aim.propose({**here, "edit": warm}, gradient, start)
    alone = edit_aim.propose({**here, "edit": {**PLACE, "balance": "none"}}, gradient, start)
    assert alone["proposed_edit"]["delta_t_k"] == 1.0 and balanced["proposed_edit"]["delta_t_k"] == -1.0
    assert balanced["predicted_parts"]["temperature"] > 0 > balanced["predicted_change"]


def test_a_trial_leaves_the_start_as_it_was(start):
    from woof.hex.hillclimb import edit_apply
    from woof.hex.hillclimb.edit_spec import edit_with_defaults
    state, fresh = edit_apply.StartState(start), edit_apply.StartState(start)
    for edit in ({**PLACE, "balance": "balanced"},
                 {k: v for k, v in PLACE.items() if k != "delta_t_k"} | {"kind": "moisture", "delta_rh": 0.1}):
        assert edit_apply.edit_change(state, edit_with_defaults(edit))["cells"].size
        for name in ("theta", "qv", "rho", "p", "ps", "u", "cells_changed"):
            assert np.array_equal(getattr(state, name), getattr(fresh, name)), name
        assert all(np.array_equal(state.surface[n], fresh.surface[n]) for n in fresh.surface) and not state.written


def test_a_withheld_wind_or_density_stops_a_balanced_aim_and_not_a_bare_one(tmp_path, start):
    gradient = _gradient(tmp_path, start, dJ_dtheta_m=_random(start)["dJ_dtheta_m"])
    (tmp_path / "sensitivity.UNCHECKED.nc").write_bytes(b"")
    with pytest.raises(EditRefusal, match='could not judge that field.*"balance": "none"'):
        edit_aim.propose({**ASKED, "edit": {**PLACE, "balance": "balanced"}}, gradient, start)
    assert edit_aim.propose({**ASKED, "edit": {**PLACE, "balance": "none"}}, gradient, start)["predicted_change"] < 0



def test_a_wide_search_finds_the_place_that_scoring_every_cell_finds(tmp_path, start):
    from woof.hex.hillclimb import edit_apply
    from woof.hex.hillclimb.edit_spec import edit_with_defaults
    state = edit_apply.StartState(start)
    lat, lon = state.geom.lat_lon_deg(state.geom.cell_xyz)
    smooth = np.sin(np.radians(3 * lat)) * np.cos(np.radians(2 * lon + 40)) + 0.3 * np.sin(np.radians(5 * lon))
    fields = {k: v * 0 for k, v in _random(start).items()}
    fields["dJ_dtheta_m"] += smooth[:, None]
    gradient = _gradient(tmp_path, start, **fields)
    edit = edit_with_defaults({**PLACE, "region": {"circle": {"lat": 40.0, "lon": -100.0, "radius_km": 2600, "taper_km": 900}}})
    search = {"circle": {"lat": 40.0, "lon": -100.0, "radius_km": 5000, "taper_km": 0}}
    out = edit_aim.propose({**ASKED, "edit": edit, "search": search, "goal": "increase"}, gradient, start)
    reader = edit_aim._Gradient(gradient, state)
    every = {}
    for c in np.flatnonzero(state.geom.region_weight(search) > 0):
        a, o = round(float(lat[c]), 3), round(float(lon[c]), 3)
        there = {**edit["region"]["circle"], "lat": a, "lon": o}
        every[a, o] = sum(reader.change({**edit, "region": {"circle": there}}).values())
    best = max(every, key=lambda k: abs(every[k]))
    circle = out["proposed_edit"]["region"]["circle"]
    assert (circle["lat"], circle["lon"]) == best and out["places_scored"] < 0.6 * out["candidates"] == 0.6 * len(every)


@pytest.mark.parametrize("balance", ["balanced", "hydrostatic", "none", None])
@pytest.mark.parametrize("change", [{"kind": "thermal", "delta_t_k": 1.0}, {"kind": "moisture", "scale": 1.1},
                                    {"kind": "moisture", "delta_rh": 0.1}])
def test_the_fields_an_aim_says_it_needs_are_the_ones_it_reads(tmp_path, start, change, balance):
    """Said while planning, so that an aim on a window whose gradient will not carry one of them stops before the card."""
    from woof.hex.hillclimb.edit_apply import StartState
    from woof.hex.hillclimb.edit_spec import validate_edit
    edit = {**change, "region": {"circle": {"lat": 40.0, "lon": 255.0, "radius_km": 2500.0, "taper_km": 2500.0}},
            "layer": {"bottom_hpa": 850.0, "top_hpa": 500.0}, **({} if balance is None else {"balance": balance})}
    if validate_edit(edit, "start"):
        pytest.skip(f"the edit door does not take this one: {validate_edit(edit, 'start')[0]}")
    state = StartState(start)
    fields = _random(start)
    read = edit_aim._Gradient(_gradient(tmp_path, start, dJ_dqv=fields["dJ_dtheta_m"], **fields), state)
    read.change(edit_aim.edit_with_defaults(edit))
    assert sorted(read.fields) == sorted(edit_aim.needed_fields(edit))


def _asked(steps=None, *, row="global-120km", suite="gfs_v17", **change):
    edit = {"kind": "thermal", "delta_t_k": 1.0, "region": {"circle": {"lat": 37.0, "lon": -101.7, "radius_km": 300}},
            "layer": {"bottom_hpa": 850, "top_hpa": 500}, **change}
    measure = {"metric": "ps", "lat": 37.0, "lon": -101.7, "radius_km": 300, **({} if steps is None else {"steps": steps})}
    return {"base": {"mesh": "global-60km", "suite": suite}, "aim": {"mesh": row, "measure": measure, "edit": edit,
                                                                      "goal": "decrease"}}


@pytest.fixture
def rule(monkeypatch):
    """The door's rule with no word of the user's in the environment, a 32 GB card, and its exact window in steps of 720 s."""
    from woof.hex.ad import gfs_v17_door as door
    from woof.hex.hillclimb import investigate_plan
    monkeypatch.setattr(investigate_plan, "card_in_hand", lambda index=None: {"class": "32gb", "total_mib": 32_607})
    for word in (door.DAMPED_ENV, door.PRESET_ENV, door.DAMPED_BY_DOOR_ENV):
        monkeypatch.delenv(word, raising=False)
    return door, int(door.EXACT_WINDOW_H * 3600.0 / 720.0 + 1e-9)


def test_a_window_whose_gradient_cannot_carry_the_edit_is_refused_while_planning(rule):
    door, exact = rule
    assert edit_aim.window_refusals(_asked(exact)) == []
    words = edit_aim.window_refusals(_asked(exact + 1))
    assert len(words) == 1 and "dJ_drho, dJ_drho_u" in words[0] and f"measure.steps {exact} or fewer" in words[0]
    assert '"balance": "none"' in words[0]
    assert edit_aim.window_refusals(_asked(exact + 1, balance="none")) == []          # the temperature alone: given
    moist = edit_aim.window_refusals(_asked(exact + 1, kind="moisture", delta_rh=0.1, balance="none"))
    assert len(moist) == 1 and "dJ_dqv" in moist[0] and "balance" not in moist[0]


def test_a_window_the_door_refuses_is_refused_for_every_edit(rule):
    door, exact = rule
    past = int(door.LONGEST_SHOWN["sensitivity"][0] * 3600.0 / 720.0) + 1
    for balance in ("balanced", "none"):
        words = edit_aim.window_refusals(_asked(past, balance=balance))
        assert len(words) == 1 and "dJ_dtheta_m" in words[0] and "longest shown" in words[0]
    assert f"measure.steps {past - 1} or fewer" in edit_aim.window_refusals(_asked(past, balance="none"))[0]


def test_with_no_steps_given_the_aim_takes_a_window_that_carries_its_edit(rule, monkeypatch):
    door, exact = rule
    default = door.DEFAULT_STEPS["sensitivity"]
    assert edit_aim.aim_window(_asked())["steps"] == min(default, exact)
    monkeypatch.setattr(door, "EXACT_WINDOW_H", 0.6)
    assert edit_aim.aim_window(_asked())["steps"] == 3 and edit_aim.window_refusals(_asked()) == []
    assert edit_aim.aim_window(_asked(balance="none"))["steps"] == default


def test_the_users_own_word_is_followed_and_other_suites_answer_for_themselves(rule, monkeypatch):
    door, exact = rule
    assert edit_aim.aim_window(_asked(40, suite="mpas")) is None and edit_aim.aim_window(_asked(40, row="my-mesh")) is None
    monkeypatch.setenv(door.DAMPED_ENV, "0")
    assert edit_aim.window_refusals(_asked(exact + 1)) == []
    monkeypatch.setenv(door.DAMPED_ENV, "1")
    words = edit_aim.window_refusals(_asked(1))
    assert len(words) == 1 and "dJ_drho" in words[0] and "or fewer" not in words[0]


def test_a_small_card_takes_the_shorter_window_run_in_its_memory(rule, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: the set's 60 km start was built, and then the door refused the window the plan had passed."""
    from woof.hex.hillclimb import investigate_plan
    door, exact = rule
    most = int(door.longest_run("sensitivity", cells=40_962, card_mib=24_564 - 700).hours * 3600.0 / 720.0 + 1e-9)
    assert most < exact and edit_aim.window_refusals(_asked(exact)) == []
    monkeypatch.setattr(investigate_plan, "card_in_hand", lambda index=None: {"class": "24gb", "total_mib": 24_564})
    assert edit_aim.window_refusals(_asked(most)) == [] and edit_aim.aim_window(_asked())["steps"] == most
    words = edit_aim.window_refusals(_asked(exact, balance="none"))
    assert len(words) == 1 and f"measure.steps {most} or fewer" in words[0] and "24 GB" in words[0]
    monkeypatch.setattr(investigate_plan, "card_in_hand", lambda index=None: {"class": "none", "total_mib": None})
    assert edit_aim.window_refusals(_asked(exact)) == []                                # no card read: the door answers


def test_the_spec_check_says_it_before_anything_is_fetched(rule):
    from woof.hex.hillclimb import edit_spec
    door, exact = rule
    for steps, refused in ((exact, False), (exact + 1, True)):
        asked = _asked(steps)
        spec = edit_spec.with_defaults({**asked, "members": [{"name": "mine", "edits": [asked["aim"]["edit"]]}]})
        said = [w for w in edit_spec.semantic_errors(spec) if w.startswith("aim: ")]
        assert bool(said) is refused


def test_the_rule_is_asked_for_the_aims_own_quantity(rule, monkeypatch):
    """The longest window a run covers differs by quantity, so an aim on another one than surface pressure is planned by its own row."""
    door, exact = rule
    asked = []
    own = door.window_reverse
    monkeypatch.setattr(door, "window_reverse", lambda *a, **k: asked.append(k.get("metric")) or own(*a, **k))
    spec = _asked(1)
    spec["aim"]["measure"].update(metric="theta_m", levels="1-10")
    edit_aim.aim_window(spec)
    edit_aim.aim_window(_asked(1))
    assert asked == ["theta_m", "ps"]


def test_an_aim_says_for_which_hour_it_predicts_and_whether_a_frame_stands_there():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): with the defaults the prediction is for 48 min and the first frame comes at 6 h, and
    nothing said that the two cannot be read side by side."""
    none = edit_aim.prediction_hour({"hours": 4 * 720 / 3600.0}, 6.0)
    assert none["predicted_for_hour"] == 0.8 and none["history_frame_then"] is False
    assert "0.8 h" in none["prediction_words"] and "every 6 h" in none["prediction_words"]
    assert edit_aim.prediction_hour({"hours": 5 * 720 / 3600.0}, 1.0) == {"predicted_for_hour": 1.0, "history_frame_then": True}
    assert edit_aim.prediction_hour({"hours": 15 * 720 / 3600.0}, 1.0)["history_frame_then"] is True
