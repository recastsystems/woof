"""The rotation, hail and lightning maps name the time their largest value is taken over (`maxima_since`).

THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): "2-5 km updraft helicity" was the largest value of 15 minutes, of
an hour or of three, by how often the run wrote its frames, and under gsd_diagnostics = 1 the 0-1 km map beside it had
another window than the 0-2, 0-3 and 2-5 km ones, and no map said any of it. A frame now carries when each of its running
maxima began, from the run to the aggregate the renderer titles.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from woof.ensemble import maxima_periods as M
from woof.ensemble.batch_products import FieldProducts

START = datetime(2026, 12, 22, 18)
NAMES = ("uh", "uh01", "uh02", "uh03", "hail", "ltg3", "refl", "gust")


def _minutes(since, valid):
    return {name: (valid - at).total_seconds() / 60 for name, at in since.items()}


def _last_full_hour(minutes, number):
    """The last frame on a full hour before frame ``number`` of frames every ``minutes``."""
    return START + timedelta(minutes=max(minutes * k for k in range(number) if minutes * k % 60 == 0))


@pytest.mark.parametrize("minutes", [15, 60, 180])
def test_without_the_hourly_clock_every_maximum_covers_the_time_since_the_frame_before(minutes):
    for number in range(1, 7):
        valid = START + timedelta(minutes=minutes * number)
        named = M.windows(NAMES, valid, previous=valid - timedelta(minutes=minutes), start_time=START,
                          on_the_hour=_last_full_hour(minutes, number))
        covered = _minutes(named, valid)
        # The hail is kept to the full hour, between frames more often than that.
        assert covered.pop("hail") == (valid - _last_full_hour(minutes, number)).total_seconds() / 60
        assert covered == dict.fromkeys(("uh", "uh01", "uh02", "uh03", "ltg3"), minutes)


@pytest.mark.parametrize("minutes,covered", [(15, 60), (20, 60), (40, 120), (45, 180), (60, 60), (90, 180), (180, 180)])
def test_the_hail_map_names_the_time_its_largest_stone_is_taken_over(minutes, covered):
    """The collector's own keeping of the hail beside the name: the frame of each 5 minutes carries its own number of the
    5 minutes before it, so the kept plane tells how far back it reaches. With 45 min frames it was 3 h, called 1 h."""
    from types import SimpleNamespace
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    keeper = SimpleNamespace(xp=np)
    grid = np.zeros((2, 2), np.float32)
    earlier, seen = [0], []
    for number in range(1, 3 * 180 // minutes + 1):
        tick = number * minutes * 60_000_000
        # Larger the longer ago, so the largest is the earliest frame the kept plane holds.
        plane = np.full((2, 2), 10_000 - number, np.float32)
        kept = HeadlineDiagnosticCollector._hour_hail(keeper, ("m", 0, 1), "g", tick, plane, grid, grid)
        valid = START + timedelta(microseconds=tick)
        hours = [old for old in earlier if old % 3_600_000_000 == 0]
        named = M.windows(("hail",), valid, previous=START + timedelta(microseconds=earlier[-1]), start_time=START,
                          on_the_hour=START + timedelta(microseconds=hours[-1]))["hail"]
        earlier.append(tick)
        if kept is not None:
            first = 10_000 - int(kept.max())
            assert named == START + timedelta(minutes=(first - 1) * minutes)
            seen.append((valid - named).total_seconds() / 60)
    assert seen and set(seen) == {covered}


@pytest.mark.parametrize("minutes,rotation", [
    (15, [15, 30, 45, 60, 15, 30, 45, 60]), (60, [60, 60, 60]), (180, [60, 60])])
def test_with_the_hourly_clock_rotation_and_lightning_cover_the_hour_so_far(minutes, rotation):
    for number, expected in enumerate(rotation, start=1):
        valid = START + timedelta(minutes=minutes * number)
        named = M.windows(NAMES, valid, previous=valid - timedelta(minutes=minutes), start_time=START,
                          clock=(3600.0, 0.0), on_the_hour=_last_full_hour(minutes, number))
        covered = _minutes(named, valid)
        assert covered.pop("hail") == (valid - _last_full_hour(minutes, number)).total_seconds() / 60
        assert covered == dict.fromkeys(("uh", "uh01", "uh02", "uh03", "ltg3"), expected)


def test_the_first_frame_and_members_that_differ_name_nothing():
    assert M.windows(NAMES, START, previous=None, start_time=START) == {}
    # A nest born at 18:20 has no frame on a full hour before 19:00: nobody says how far back its hail goes.
    born = M.windows(NAMES, START + timedelta(hours=1), previous=START + timedelta(minutes=45), start_time=START)
    assert "hail" not in born and born["uh"] == START + timedelta(minutes=45)
    assert M.attribute(M.merged({}, {})) == {} and M.attribute(None) == {}
    held = M.merged(M.merged({}, {"uh": "a", "hail": "a"}), {"uh": "a", "hail": "b"})
    assert held == {"uh": "a", "hail": None}
    # A third member that agrees with one of two that differ does not bring the name back.
    assert M.merged(held, {"hail": "b"})["hail"] is None
    assert json.loads(M.attribute(held)["maxima_since"]) == {"uh": "a"}
    assert M.attribute(held, {"hail"}) == {}


@pytest.mark.parametrize("gsd,frame_minutes", [(0, 15), (0, 60), (0, 180), (1, 15), (1, 60), (1, 180)])
def test_the_named_window_is_the_one_the_low_level_rotation_is_kept_over(monkeypatch, gsd, frame_minutes):
    """The model's own fold, resets and history write over six hours of 5 minute steps. The fold keeps the earliest step
    it was handed, so each frame tells which time its values cover. Before the repair the 0-1 km layer under
    gsd_diagnostics = 1 covered 15 minutes where the frame's other layers covered the hour so far."""
    from woof.core import gsd_diagnostics, uh_diag, uh_layers
    from test_restart import _cfg, _shim_state
    from dataclasses import replace

    cfg = replace(_cfg(nwp_diagnostics=1, uh_layers=1, gsd_diagnostics=gsd), dt=300.0)
    state = _shim_state(cfg, monkeypatch)
    far = 1.0e6
    monkeypatch.setattr(uh_diag, "cal_helicity_uh_columns_np", lambda *a, **k: (None, None))
    monkeypatch.setattr(uh_diag, "apply_uh_smoother_max_np",
                        lambda uh, use, kept, f: np.maximum(kept, np.float32(far - state.elapsed_seconds), out=kept))
    if gsd:
        assert uh_layers.owned_slots(state) == ("up_heli_max01",)
    clock = gsd_diagnostics.window_clock(state, cfg)
    assert (clock is None) == (not gsd)
    previous = START
    for step in range(72):
        state.elapsed_seconds = 300.0 * step
        uh_layers.update(state, cfg)
        gsd_diagnostics.reset_interval(state, cfg)
        valid = START + timedelta(seconds=300 * (step + 1))
        if (step + 1) * 5 % frame_minutes:
            continue
        kept = far - float(state.existing_scratch("up_heli_max01").max())
        named = M.windows(("uh01",), valid, previous=previous, start_time=START, clock=clock)["uh01"]
        assert START + timedelta(seconds=kept) == named, (gsd, frame_minutes, valid)
        uh_diag.reset_up_heli_max(state)
        previous = valid


def test_the_pool_carries_the_windows_and_names_only_what_every_member_names(tmp_path):
    from types import SimpleNamespace
    from woof.ensemble import pool as P
    lat = np.linspace(25.0, 33.0, 6)[:, None] * np.ones((1, 7))
    lon = np.linspace(-85.0, -75.0, 7)[None, :] * np.ones((6, 1))
    P.write_member_frames(tmp_path, {"uh": np.ones((2, 6, 7), np.float32)}, member_ids=(0, 1),
                          valid_time="2026-12-22_19:00:00", requests=(SimpleNamespace(field="uh", units="m2 s-2"),),
                          latitude=lat, longitude=lon, maxima_since={"uh": "2026-12-22_18:45:00"})
    rows = [json.loads((tmp_path / f"{member:03d}" / "pool.json").read_text())["frames"][0] for member in (0, 1)]
    assert P.pooled_maxima(rows) == {"uh": "2026-12-22_18:45:00"}
    assert P.pooled_maxima([rows[0], {"valid_time": rows[0]["valid_time"]}]) == {}
    assert P.pooled_maxima([rows[0], {"maxima_since": {"uh": "2026-12-22_18:00:00"}}]) == {}


def test_a_frame_of_the_spool_keeps_its_windows_in_the_manifest(tmp_path):
    from woof.ensemble.batch_product_output import NativeDiagnosticSpool
    coords = np.zeros((3, 5), np.float32)
    spool = NativeDiagnosticSpool(tmp_path, members=2, requests=(FieldProducts("uh", "m2 s-2", (75.0,)),),
                                  latitude=coords, longitude=coords, renderer="rw_wrfbatch", gpu_replay=True)
    valid = "2026-12-22_19:00:00"
    for member in range(2):
        spool.submit({"uh": np.ones((1, 3, 5), np.float32)}, member_ids=(member,), valid_time=valid, array_module=np,
                     maxima_since={"uh": "2026-12-22_18:00:00"})
    assert spool.frames[valid]["maxima_since"] == {"uh": "2026-12-22_18:00:00"}
    spool.flush_manifest()
    record = json.loads(spool.manifest_path.read_text())
    assert record["frames"][0]["maxima_since"] == {"uh": "2026-12-22_18:00:00"}


def test_the_combined_file_names_the_window_and_its_maps_are_drawn_from_it(tmp_path):
    """From the members' pool frames to the file the renderer titles: with the renderer of this source, else skipped."""
    from datetime import timezone
    from types import SimpleNamespace
    import netCDF4
    from woof.ensemble import pool as P
    from test_roster_pool import _renderer
    renderer = _renderer()
    if renderer is None:
        pytest.skip("needs the Rust renderer with the ensemble diagnostic reducer")
    lat = np.linspace(25.0, 33.0, 6)[:, None] * np.ones((1, 7))
    lon = np.linspace(-85.0, -75.0, 7)[None, :] * np.ones((6, 1))
    for hour, since in ((18, None), (19, "2026-12-22_18:00:00")):
        P.write_member_frames(tmp_path / "pool", {"uh": np.full((2, 6, 7), 90.0, np.float32)}, member_ids=(0, 1),
                              valid_time=f"2026-12-22_{hour}:00:00", requests=(SimpleNamespace(field="uh", units="m2 s-2"),),
                              latitude=lat, longitude=lon, maxima_since=since and {"uh": since})
    members = [P.MemberPool(tmp_path / "pool" / f"{member:03d}", identity=f"m{member}") for member in (0, 1)]
    P.collect(members, tmp_path / "out", start=START.replace(tzinfo=timezone.utc), hours=1, renderer=renderer,
              render_products=("mean",))
    named = {}
    for product in (tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"):
        with netCDF4.Dataset(product) as data:
            named[data.valid_time] = json.loads(getattr(data, "maxima_since", "{}"))
    assert named == {"2026-12-22_18:00:00": {}, "2026-12-22_19:00:00": {"uh": "2026-12-22_18:00:00"}}


def test_a_model_that_says_when_its_maxima_start_again_is_taken_at_its_word():
    """woof hex starts them again at its diagnostics files, which need not be the frames the maps are drawn from."""
    hourly = [START + timedelta(hours=hour) for hour in range(5)]
    valid = START + timedelta(hours=3)
    assert M.closed_before({"uh": hourly, "uh01": hourly[:1]}, NAMES, valid) == {"uh": hourly[2], "uh01": START}
    assert M.closed_before(None, NAMES, valid) == {} and M.closed_before({"uh": hourly}, NAMES, START) == {}
