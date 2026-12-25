# SPDX-License-Identifier: Apache-2.0
"""The rain that fell as the judge of "would another start have caught this rain": the plan and its refusals, the hours' sum and its gaps,
the pixels on the mesh's cells, the report's numbers, words and maps.  No card and no network."""

from __future__ import annotations

import json
import types
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from woof.hex.hillclimb import investigate as I
from woof.hex.hillclimb import investigate_measure as M
from woof.hex.hillclimb import investigate_plan as P
from woof.hex.hillclimb import investigate_rain as RAIN
from woof.hex.hillclimb import investigate_report as R

ASK = "would an IFS start have caught the rain near 38N 92W at 72 h?"
PLACE = {"circle": {"lat": 38.0, "lon": -92.0, "radius_km": 600.0}}


def _plan(text=ASK, **fields):
    return P.make_plan(P.parse_question(text, {"cycle": "2026-12-15T00", **fields}), card=P.card_for_class("32gb"))


def test_a_rain_question_about_starts_is_judged_by_the_rain_that_fell():
    plan = _plan()
    truths = [s for s in plan["steps"] if s["kind"] == "truth"]
    assert [t["source"] for t in truths] == ["mrms"] and plan["steps"][0] is truths[0]           # before any card time
    assert truths[0]["hours"] == 24.0 and truths[0]["cycle"] == "2026-12-18T00" and truths[0]["region"] == PLACE
    said = [i["input"] for i in plan["no_future_data"]["inputs"] if i["step"] == truths[0]["id"]]
    assert said == ["MRMS radar and gauge rain, 24 h to 2026-12-18T00"] and plan["no_future_data"]["ok"]
    assert "one-truth" not in [a["id"] for a in plan["alternatives"]] and truths[0]["quote"]["card_s"] == 0 < truths[0]["quote"]["cpu_s"]
    words = RAIN.argv(truths[0], "OUT", "python")
    assert words[:3] == ["python", "-m", "woof.hex.hillclimb.investigate_rain"] and json.loads(words[words.index("--place") + 1]) == PLACE
    low = _plan("would an IFS start have caught the low near 62.2N 5.9W being too deep at 72 h?")
    assert [s["source"] for s in low["steps"] if s["kind"] == "truth"] == ["gfs", "ifs"]


@pytest.mark.parametrize("text, fields, says", [
    ("would an IFS start have caught the rain near 62N 6W at 72 h?", {}, "is not wholly inside the contiguous United States"),
    ("would an IFS start have caught the rain near 47N 92W at 72 h?", {}, "is not wholly inside the contiguous United States"),
    ("would an IFS start have caught the rain?", {"lead_h": 72}, "it names no place"),
    (ASK, {"lead_h": 10.5}, "whole hours")])
def test_a_place_or_hour_the_radars_do_not_cover_is_refused_while_planning(text, fields, says):
    with pytest.raises(P.PlanError) as stop:
        _plan(text, **fields)
    assert says in str(stop.value) and "Nothing has run" in str(stop.value)


def test_a_rain_question_waits_for_its_rain_and_not_for_an_analysis(monkeypatch):
    """The radars' hours are out about two hours after they end, the analysis after about four."""
    monkeypatch.setattr(P, "_utc", lambda: datetime(2026, 12, 20, 9, 30))
    ask = lambda cycle: _plan(cycle=cycle)
    for cycle, said in (("2026-12-19T00", "is still ahead"), ("2026-12-17T09", "is not all out yet")):
        with pytest.raises(P.PlanError) as stop:
            ask(cycle)
        assert said in str(stop.value) and "--cycle 2026-12-17T06 " in str(stop.value) and "analys" not in str(stop.value)
    assert ask("2026-12-17T06")["steps"][0]["cycle"] == "2026-12-20T06"


def test_rain_no_radar_saw_is_not_known(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026, before this was offered): the product is filled from gauges and from a model's forecast where
    radars do not see; it read "known" 550 km out over the Atlantic, so forecasts would have been judged by another forecast there."""
    from woof import verification_visuals
    from woof.obs import obspack
    when, shape = datetime(2026, 12, 18, 6), (3, 4)
    lat, lon = np.meshgrid([30.0, 29.99, 29.98], [-90.0, -89.99, -89.98, -89.97], indexing="ij")
    index = np.array([[0.9, 0.1, 0.0, 0.0]] * 3)                             # the last column is outside the index altogether
    index_held = np.array([[1, 1, 1, 0]] * 3, np.uint8)
    rain_held = np.ones(shape, np.uint8)
    rain_held[0, 0] = 0
    asked, meta = [], {"accumulation_seconds": 3600, "units": "mm", "valid_time": "2026-12-18T06:00:00", "provenance": {"sha256": "r", "uri": "s3://b/rain.gz"}}
    packs = {"seen": ({"provenance": {"sha256": "q", "uri": "s3://b/index.gz"}}, {"values": index, "valid": index_held}),
             "rain": (meta, {"values": np.full(shape, 2.0), "valid": rain_held}), "grid": ({}, {"latitude": lat, "longitude": lon})}

    def fetch_radar(request, row, bbox, folder, *, timeout):
        asked.append((row["product"], request["valid_time"], bbox))
        return {"path": "seen" if row["product"] == RAIN.SEEN else "rain", "grid_path": "grid"}
    monkeypatch.setattr(verification_visuals, "fetch_radar", fetch_radar)
    monkeypatch.setattr(obspack, "read_pack", lambda path: types.SimpleNamespace(meta=packs[path][0], array=packs[path][1].__getitem__))
    got = RAIN.fetch_hour(when, tmp_path)
    assert got["held"].tolist() == [[False, True, False, False], [True, True, False, False], [True, True, False, False]]
    assert np.array_equal(got["rain"], np.where(got["held"], 2.0, 0.0)) and got["row"]["seen"] == {"product": RAIN.SEEN, "sha256": "q", "file": "index.gz"}
    assert [a[0] for a in asked] == [RAIN.SEEN, next(iter(RAIN.PRODUCTS))] and len({a[1:] for a in asked}) == 1
    monkeypatch.setattr(verification_visuals, "fetch_radar", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no object near it")))
    with pytest.raises(RAIN.NoRain, match="what the radars saw at 2026-12-18 06Z cannot be read .no object near it"):
        RAIN.fetch_hour(when, tmp_path)


def _hour(when, rain, held=None, lat=None):
    lat = np.arange(49.0, 21.5, -0.5) if lat is None else lat
    lon = np.arange(-124.5, -66.0, 0.5)
    shape = (lat.size, lon.size)
    held = np.ones(shape, bool) if held is None else held
    return {"lat": lat, "lon": lon, "rain": np.where(held, np.broadcast_to(np.float32(rain), shape), 0.0), "held": held,
            "row": {"hour": f"{when:%Y-%m-%dT%H}", "product": "p", "pass": "pass 2", "sha256": "0", "file": "f"}}


def test_the_hours_are_summed_and_a_pixel_missing_one_is_not_known(tmp_path):
    asked = []

    def fetch(when, folder):
        asked.append(when)
        held = np.ones((55, 117), bool)
        held[:, :20] = when.hour != 3                    # the far west lacks one hour
        return _hour(when, 0.5, held)
    end = datetime(2026, 12, 18)
    path = RAIN.collect(end, 24, tmp_path, fetch=fetch)
    assert sorted(asked) == [end - timedelta(hours=h) for h in range(23, -1, -1)]           # each hour once, the last ending at the question's
    with np.load(path) as z:
        assert np.allclose(z["rain"][:, 20:], 12.0) and not z["held"][:, :20].any() and z["held"][:, 20:].all()
    assert RAIN.holds(path, PLACE) and not RAIN.holds(path, {"circle": {"lat": 38.0, "lon": -115.0, "radius_km": 600.0}})
    assert len(json.loads((tmp_path / "rain.json").read_text())["files"]) == 24
    assert RAIN.collect(end, 24, tmp_path, fetch=lambda *a: pytest.fail("read again")) == path
    with pytest.raises(RAIN.NoRain, match="another grid"):
        RAIN.collect(end, 2, tmp_path / "b", fetch=lambda when, folder: _hour(when, 1.0, lat=np.arange(49.0, 21.5 + when.hour, -0.5)))


def test_a_gap_over_the_place_stops_the_question_before_any_forecast(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS: an hour the radars lack, counted as no rain, makes every forecast look too wet."""
    held = np.ones((55, 117), bool)
    held[:, 60:] = False
    keep = RAIN.collect
    monkeypatch.setattr(RAIN, "collect", lambda valid, hours, out: keep(valid, hours, out, fetch=lambda when, folder: _hour(when, 1.0, held)))
    words = ["--valid", "2026-12-18T00", "--place", json.dumps(PLACE), "--out", str(tmp_path)]
    assert RAIN.main(words) == 3
    said = capsys.readouterr().out
    assert "radars saw only" in said and "in every hour (95 % is needed)" in said and "no forecast was run" in said
    log = tmp_path / "log"
    log.write_text("# cmd\n" + said)
    from woof.hex.hillclimb.investigate_steps import why_stopped
    assert "radars saw only" in why_stopped(log)                              # the question's own record says the same
    assert RAIN.main([*words[:2], "--place", '{"circle": {"lat": 62, "lon": -6, "radius_km": 600}}', "--out", str(tmp_path / "x")]) == 3


def _mesh():
    """A 2 degree global mesh of cells with their own areas."""
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(-89.0, 90.0, 2.0), np.arange(-179.0, 180.0, 2.0), indexing="ij"))
    return lat, lon, np.cos(np.radians(lat)) * 1.0e10


def test_the_pixels_are_averaged_over_each_cell(tmp_path):
    """A field that is linear in latitude averages to the cell centre's value, and the total is kept."""
    path = RAIN.collect(datetime(2026, 12, 18), 1, tmp_path, fetch=lambda when, folder: _fine(when))
    lat, lon, area = _mesh()
    got = RAIN.on_cells(path, lat, lon, area)
    inside = (lat > 24) & (lat < 48) & (lon > -123) & (lon < -68)
    assert np.isfinite(got[inside]).all() and np.abs(got[inside] - lat[inside]).max() < 0.02
    far = (lat < 20) | (lat > 52) | (lon < -128) | (lon > -63)
    assert np.isnan(got[far]).all()                                          # no rain is claimed where none was read
    assert np.array_equal(np.isfinite(got), np.isfinite(RAIN.on_cells(path, lat, lon % 360.0, area)))


def _fine(when):
    lat, lon = np.arange(49.95, 22.0, -0.1), np.arange(-124.95, -66.0, 0.1)
    rain = np.repeat(lat[:, None], lon.size, axis=1)
    return {"lat": lat, "lon": lon, "rain": rain, "held": np.ones(rain.shape, bool), "row": {"hour": f"{when:%Y-%m-%dT%H}"}}


def _question(tmp_path, monkeypatch, fell=10.0):
    """A context after its forecasts: gfs rained 4 mm and ifs 9 mm in the last day, and ``fell`` mm fell; east of 90 W nothing is known."""
    lat, lon, area = _mesh()
    plan = _plan()
    made = lambda rain: M.Frame(path=Path("f"), valid=None, lat=lat, lon=lon, area=area, neighbours=None, psfc_hpa=np.full(lat.size, 1000.0),
                                mslp_hpa=np.full(lat.size, 1010.0), rain_mm=rain)
    wetter = np.where(lon > -90.0, 50.0, 0.0)                                # where the truth is blank the forecasts are very wet
    frames = {("gfs", 18): made(7.0 + wetter), ("gfs", 17): made(np.full(lat.size, 3.0)),
              ("ifs", 18): made(11.0 + wetter), ("ifs", 17): made(np.full(lat.size, 2.0))}
    monkeypatch.setattr(M, "frame_at", lambda run, valid: (Path(run).name, valid.day))
    monkeypatch.setattr(M, "read_frame", lambda path, grid=None: frames[path])
    monkeypatch.setattr(RAIN, "on_cells", lambda path, la, lo, ar: np.where(lon > -90.0, np.nan, fell))
    monkeypatch.setattr(R, "credit_of", lambda *a: "")
    return types.SimpleNamespace(qdir=tmp_path, plan=plan, results={"runs": {"gfs": "gfs", "ifs": "ifs"}, "case_run": {"run": "gfs"},
                                                                    "truths": {"mrms": "truths/rain.npz"}})


def test_the_forecasts_and_the_rain_that_fell_are_means_over_the_same_cells(tmp_path, monkeypatch):
    ctx = _question(tmp_path, monkeypatch)
    n = R.measure_all(ctx, {}) and ctx.results["numbers"]
    assert n["truths"]["mrms"]["value"] == 10.0 and n["runs"]["gfs"]["value"] == 4.0 and n["runs"]["ifs"]["value"] == 9.0
    assert n["runs"]["gfs"]["cells"] == n["truths"]["mrms"]["cells"] and n["rain_hours"] == 24.0
    verdict = R.judge(ctx.plan, n, ctx.results)
    assert verdict["outcome"] == "confirmed" and verdict["caught_by"] == ["ifs"]
    assert "This run's error: -6.00 mm against the MRMS radar and gauge rain." in verdict["words"]
    assert "From the ifs start: -1.00 against MRMS (caught it)." in verdict["words"] and "analysis" not in verdict["words"]
    level, caveats = R.confidence(ctx.plan, verdict, n, ctx.results)
    assert any("an estimate from radars corrected by gauges" in c for c in caveats) and not any("analysis" in c for c in caveats)
    page = R.markdown({"question": ASK, "case": ctx.plan["case"], "experiment": "e", "why": "w", "test": ctx.plan["test"], "result": verdict,
                       "confidence": level, "caveats": caveats, "numbers": n, "no_future_data": {"inputs": []}, "receipts": [], "quote": {"words": "q"}},
                      tmp_path)
    assert "| run | value | error vs MRMS |" in page and "| MRMS radar and gauge rain (truth) | 10.00 |" in page and "nan" not in page


def test_a_rain_question_s_maps_show_the_rain(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (by reading, 20 Dec 2026): a comparison of starts plotted the pressure whatever it was asked about."""
    ctx = _question(tmp_path, monkeypatch)
    R.measure_all(ctx, {})
    drawn = []
    monkeypatch.setattr(R, "draw", lambda out, lat, lon, values, **k: drawn.append((k, np.asarray(values))) or {"png": k["variable"]})
    R.draw_maps(ctx, next(s for s in ctx.plan["steps"] if s["kind"] == "maps"))
    by = {k["variable"]: (k, v) for k, v in drawn}
    assert list(by) == ["rain_gfs", "rain_ifs", "rain_mrms", "rain_error_gfs", "rain_error_ifs", "rain_gfs_minus_ifs"]
    west = _mesh()[1] < -90.0
    for name, value in (("rain_gfs", 4.0), ("rain_ifs", 9.0), ("rain_mrms", 10.0), ("rain_error_gfs", -6.0), ("rain_error_ifs", -1.0), ("rain_gfs_minus_ifs", -5.0)):
        k, v = by[name]
        assert np.allclose(v[west], value) and k["units"] == "mm" and k["overlays"]["rings"][0]["radii_km"] == [600.0], name
    assert all(by[n][0]["levels"] == R.RAIN_LEVELS and by[n][0]["colours"] == R.RAIN_COLOURS for n in ("rain_gfs", "rain_ifs", "rain_mrms"))
    assert len(R.RAIN_COLOURS) == len(R.RAIN_LEVELS) - 1 and by["rain_error_gfs"][0]["levels"] == by["rain_error_ifs"][0]["levels"]
    assert np.isnan(by["rain_error_gfs"][1][_mesh()[1] > -90.0]).all()       # blank where the radars do not reach, not an error
    assert by["rain_mrms"][0]["title"].startswith("Rain of the 24 h to the hour, MRMS radar and gauge rain on the same mesh (truth only)")


@pytest.mark.parametrize("kind, var, units", [("low_depth", "mslp", "hPa"), ("wind10_mean", "wind10", "m/s"), ("t2m_box", "t2m", "degC"), ("rain_box", "rain", "mm")])
def test_a_comparison_s_maps_show_the_quantity_asked_about(kind, var, units):
    own = R._own_map(kind, {"case": {"lead_h": 72}})
    assert own["var"] == var and own["units"] == units


def test_a_truth_already_read_is_used_again_only_where_it_holds_the_place(tmp_path):
    s = I.Session(tmp_path / "s")
    step = {"kind": "truth", "source": "mrms", "row": "global-60km", "cycle": "2026-12-18T00", "hours": 24.0, "region": PLACE}
    folder = s.truth_dir(step)
    assert folder.name == "mrms-24h-2026121800" and s.find_run(step) is None
    held = np.ones((55, 117), bool)
    held[:, 60:] = False
    RAIN.collect(datetime(2026, 12, 18), 24, folder, fetch=lambda when, f: _hour(when, 1.0, held))
    assert s.find_run(step) is None and s.find_run({**step, "region": {"circle": {"lat": 38.0, "lon": -110.0, "radius_km": 500.0}}}) == folder
    assert s.truth_dir({"source": "gfs", "row": "global-60km", "cycle": "2026-12-18T00"}).name == "gfs-60km-2026121800"
