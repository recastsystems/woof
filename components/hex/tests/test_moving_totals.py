"""The rain and snow of a window that holds a move of the mesh (woof.hex.moving_totals and the doors that read it).

THE BREAKAGE THIS PREVENTS (0.7.15): the products of a storm-following run differenced run totals of two meshes. The hour
that held a move, and every 6 h and 24 h map after one, took the change of cells for rain (Helene, 27 Sep 2024, 3 km
region moved 2 degrees: errors of 100 mm and more in cells of the edge), and a snowfall map lost every point whose total
came out lower on the new mesh."""
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
netCDF4 = pytest.importorskip("netCDF4")

NAMES = ("2024-09-27_00:00:00", "2024-09-27_01:00:00", "2024-09-27_02:00:00", "2024-09-27_03:00:00")


def _fall():
    """What falls in each of three hours on a map of 24 points: a band that moves."""
    x = np.arange(24.0)
    return [20.0 * np.exp(-((x - c) / 3.0) ** 2) for c in (6.0, 10.0, 15.0)]


def _on(cells, values):
    """A map read from a mesh of cells ``cells`` points wide, offset by half a cell: area means."""
    index = (np.arange(24) + cells // 2) // cells
    return np.array([values[index == i].mean() for i in index], np.float32)


def _run_totals(second_hour=1.0):
    """{stamp: the total on its own mesh}, and the older mesh's total at each move.  One hour a mesh of 1, 4, 3 cells."""
    a, b, c = _fall()
    b = second_hour * b
    first = _on(1, a)                       # hour 1 on mesh 1
    moved = _on(4, first)                   # the move at 01 h
    second = moved + _on(4, b)              # hour 2 on mesh 2
    again = _on(3, second)                  # the move at 02 h
    third = again + _on(3, c)
    return dict(zip(NAMES, (np.zeros(24, np.float32), moved, again, third))), {NAMES[1]: first, NAMES[2]: second}


def _frame(path, value, fill=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), "w", format="NETCDF3_64BIT_OFFSET") as data:
        for name, size in (("Time", 1), ("south_north", 1), ("west_east", 24)):
            data.createDimension(name, size)
        for name, scale in (("RAINNC", 1.0), ("SNOWNC", 0.5), ("T2", 0.0)):
            v = data.createVariable(name, "f4", ("Time", "south_north", "west_east"), fill_value=fill)
            v[:] = 280.0 if name == "T2" else scale * np.asarray(value)[None, None]
    return path


def _read(path, name="RAINNC"):
    with netCDF4.Dataset(str(path)) as data:
        return np.asarray(data.variables[name][0, 0], np.float64)


def test_each_hour_across_the_moves_is_what_fell_in_it(tmp_path):
    from woof.hex.moving_totals import join_frames

    totals, older = _run_totals()
    frames = [(s, _frame(tmp_path / "frames" / f"wrfout_{i}", totals[s])) for i, s in enumerate(NAMES)]
    before = [p.read_bytes() for _, p in frames]
    left = {s: _frame(tmp_path / "older" / f"wrfout_{i}", v) for i, (s, v) in enumerate(older.items())}
    joined = join_frames(frames, left, tmp_path / "joined")
    for name, scale in (("RAINNC", 1.0), ("SNOWNC", 0.5)):
        run = [_read(p, name) for p in joined]
        for hour, (cells, fell) in enumerate(zip((1, 4, 3), _fall())):
            np.testing.assert_allclose(run[hour + 1] - run[hour], scale * _on(cells, fell), atol=1e-5)
        np.testing.assert_allclose(run[3] - run[0], scale * (_on(1, _fall()[0]) + _on(4, _fall()[1]) + _on(3, _fall()[2])),
                                   atol=1e-5)
    assert [p.read_bytes() for _, p in frames] == before        # the converted frames may be links into a cache
    assert joined[0] == frames[0][1] and (_read(joined[3], "T2") == 280.0).all()


def test_without_the_older_mesh_frame_a_total_never_falls(tmp_path):
    from woof.hex.moving_totals import join_frames

    totals, _ = _run_totals(second_hour=0.0)
    frames = [(s, _frame(tmp_path / f"wrfout_{i}", totals[s])) for i, s in enumerate(NAMES)]
    assert any((_read(b) < _read(a)).any() for (_, a), (_, b) in zip(frames, frames[1:]))
    run = [_read(p) for p in join_frames(frames, {}, tmp_path / "joined")]
    assert all((b >= a).all() for a, b in zip(run, run[1:]))


def test_the_ensemble_joins_a_member_s_moves_and_leaves_the_others():
    from woof.hex.moving_ensemble import StillTotals

    totals, older = _run_totals()
    held, run = StillTotals(), []
    for stamp in NAMES:
        fields = {"RAINNC": totals[stamp].copy()}
        if stamp in older:
            held.move("a", {"RAINNC": older[stamp]}, fields)
        held.hold("a", fields)
        run.append(fields["RAINNC"].astype(float))
    np.testing.assert_allclose(run[2] - run[1], _on(4, _fall()[1]), atol=1e-5)
    np.testing.assert_allclose(run[3] - run[2], _on(3, _fall()[2]), atol=1e-5)
    other = {"RAINNC": np.array([1.0, np.nan], np.float32)}
    held.hold("b", other)
    np.testing.assert_array_equal(other["RAINNC"], [1.0, np.nan])
    assert held.receipt()["moves_joined"] == 2


def _tracks(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), "w", format="NETCDF3_64BIT_OFFSET") as data:
        for name, size in (("Time", 1), ("south_north", 1), ("west_east", 24)):
            data.createDimension(name, size)
        for name, value in fields.items():
            data.createVariable(name, "f4", ("Time", "south_north", "west_east"))[:] = value[None, None]
    return path


def test_the_storm_track_of_the_hour_before_a_move_is_kept(tmp_path):
    """The new mesh's maxima start from zero, and the move's own hour is on the mesh the run left."""
    from woof.hex.moving_totals import join_frames

    hours = [np.asarray(f, np.float32) for f in _fall()]
    zero = np.zeros(24, np.float32)
    now = np.full(24, 7.0, np.float32)
    off = hours[1].copy()
    off[:3] = np.nan                                              # the older mesh did not reach here
    made = [(zero, zero), (hours[0], hours[0]), (zero, now), (hours[2], hours[2])]
    frames = [(s, _tracks(tmp_path / "frames" / f"wrfout_{i}", UP_HELI_MAX=uh, UP_HELI_MIN=-uh, WSPD10MAX=wind,
                          REFD_MAX=now)) for i, (s, (uh, wind)) in enumerate(zip(NAMES, made))]
    left = {NAMES[2]: _tracks(tmp_path / "older", UP_HELI_MAX=off, UP_HELI_MIN=-off, WSPD10MAX=off, REFD_MAX=2 * now)}
    joined = join_frames(frames, left, tmp_path / "joined")
    right = np.where(np.isnan(off), 0.0, off)
    np.testing.assert_array_equal(_read(joined[2], "UP_HELI_MAX"), right)
    np.testing.assert_array_equal(_read(joined[2], "UP_HELI_MIN"), -right)
    np.testing.assert_array_equal(_read(joined[2], "WSPD10MAX"), np.maximum(right, 7.0))
    np.testing.assert_array_equal(_read(joined[2], "REFD_MAX"), now)       # the reflectivity of the moment
    np.testing.assert_array_equal(np.max([_read(p, "UP_HELI_MAX") for p in joined], axis=0),
                                  np.max([hours[0], right, hours[2]], axis=0).astype(np.float64))
    assert [joined[i] for i in (0, 1, 3)] == [frames[i][1] for i in (0, 1, 3)]


def test_an_ended_interval_goes_to_the_next_frame_of_its_own_member():
    from woof.hex.moving_totals import StillTotals

    totals = StillTotals()
    seven, two = np.full(4, 7.0, np.float32), np.full(4, 2.0, np.float32)
    totals.move("a", {"UP_HELI_MAX": seven}, {}, same_time=False)      # before the window's first frame of the member
    first = {"UP_HELI_MAX": two}
    totals.hold("a", first)
    assert (first["UP_HELI_MAX"] == 2.0).all()
    totals.hold("a", {"UP_HELI_MAX": two, "RAINNC": two})
    totals.move("a", {"UP_HELI_MAX": seven}, {}, same_time=False)      # between two frames the members share
    other, after, later = ({"UP_HELI_MAX": two} for _ in range(3))
    totals.hold("b", other)
    totals.hold("a", after)
    totals.hold("a", later)
    assert [float(f["UP_HELI_MAX"][0]) for f in (other, after, later)] == [2.0, 7.0, 2.0]


def _segment(run, number, grid, hours):
    folder = run / f"segment-{number:03d}"
    (folder / "fc").mkdir(parents=True)
    (run / grid).touch()
    (folder / "command.json").write_text(json.dumps({"command": ["forecast", "--grid", str(run / grid), "--init",
                                                                 str(run / f"{grid}.init")]}))
    out = []
    for hour in hours:
        path = folder / "fc" / f"history.2024-09-27_{hour:02d}.00.00.nc"
        path.touch()
        out.append(path)
    return out


def test_a_move_names_the_frame_of_the_mesh_it_left(tmp_path):
    from woof.hex import products_door as door

    run = tmp_path / "run"
    run.mkdir()
    (run / "controller.json").write_text(json.dumps({"segments": []}))
    a = _segment(run, 0, "a.nc", range(0, 5))       # failed after 04 h; made again from its 02 h seal
    b = _segment(run, 1, "a.nc", range(2, 4))
    c = _segment(run, 2, "b.nc", (3,))              # stopped at its start; made again
    d = _segment(run, 3, "b.nc", range(3, 6))
    e = _segment(run, 4, "c.nc", range(5, 7))
    paths, sources, joins = door.moving_window(run / "segment-004" / "fc", e, run / "c.nc", None)
    assert paths == [a[0], a[1], b[0], d[0], d[1], e[0], e[1]]
    assert {s: j[0] for s, j in joins.items()} == {"2024-09-27_03:00:00": b[1], "2024-09-27_05:00:00": d[2]}
    assert joins["2024-09-27_05:00:00"][1] == run / "b.nc" and c
    assert door.moving_window_history(run / "segment-004" / "fc", e, run / "c.nc", None) == (paths, sources)
    assert door.moving_window(None, e, run / "c.nc", None)[2] == {}


def test_the_converted_window_of_a_moved_run_is_joined(tmp_path, monkeypatch):
    from woof.hex import render_door as rd

    totals, older = _run_totals()
    history = [tmp_path / f"segment-{i}" / f"history.{s.replace(':', '.')}.nc" for i, s in enumerate(NAMES)]
    left = {s: tmp_path / f"segment-{i}" / f"history.{s.replace(':', '.')}.nc" for i, s in enumerate(older)}
    value = {**{str(p): totals[s] for p, s in zip(history, NAMES)}, **{str(p): older[s] for s, p in left.items()}}
    asked, read = [], []

    def convert(cache, exe, *, histories, mesh, scratch, window, field_set, **_):
        asked.append((Path(mesh).name, window))
        read.append((Path(mesh).name, cache, field_set))
        return dict(window_spec=dict(kind="latlon", south=30, north=40, west=-90, east=-80, spacing_degrees=0.5),
                    frames=[dict(output=str(_frame(Path(scratch) / f"{i}" / "wrfout", value[str(p)])))
                            for i, p in enumerate(histories)]), ["convert"]

    monkeypatch.setattr(rd, "convert_frames_cached", convert)
    mesh = {str(p): (tmp_path / f"m{i}.nc", None) for i, p in enumerate(history)}
    report, calls = rd.convert_moving_frames(tmp_path / "cache", Path("x"), histories=history, sources=mesh, field_set="full",
                                             joins={s: (p, tmp_path / f"m{i}.nc", None) for i, (s, p) in enumerate(left.items())},
                                             mesh=tmp_path / "m3.nc", init=None, scratch=tmp_path / "work", window="mesh")
    run = [_read(f["output"]) for f in report["frames"]]
    for hour, (cells, fell) in enumerate(zip((1, 4, 3), _fall())):
        np.testing.assert_allclose(run[hour + 1] - run[hour], _on(cells, fell), atol=1e-5)
    assert len(calls) == 6 and {w for _, w in asked[1:]} == {"latlon:30,40,-90,-80,0.5"}
    # The segment's own frame is the live draws' own; the earlier meshes' are read by this pass alone and by the windowed
    # maps alone, so they are smaller, take their totals where they are, and leave no second copy.
    assert read[0] == ("m3.nc", tmp_path / "cache", "full")
    assert {(cache, fields) for _, cache, fields in read[1:]} == {(None, rd.WINDOW_FIELD_SET)}
    held = sorted(p.relative_to(tmp_path / "work").parts[0] for p in (tmp_path / "work").rglob("wrfout"))
    assert held == ["0", "moving-source-000", "moving-source-001", "moving-source-002", "moving-totals"]


def test_a_frame_only_this_pass_reads_takes_its_totals_in_place(tmp_path):
    from woof.hex.moving_totals import join_frames

    totals, older = _run_totals()
    left = {s: _frame(tmp_path / "older" / f"wrfout_{i}", v) for i, (s, v) in enumerate(older.items())}

    def frames(folder):
        return [(s, _frame(tmp_path / folder / f"wrfout_{i}", totals[s])) for i, s in enumerate(NAMES)]

    copied = join_frames(frames("a"), left, tmp_path / "copies")
    kept = frames("b")
    joined = join_frames(kept, left, tmp_path / "none", own=[p for _, p in kept[:3]])
    assert joined[:3] == [p for _, p in kept[:3]] and joined[3] != kept[3][1]
    assert [p.name for p in (tmp_path / "none").iterdir()] == ["0003"]
    for a, b in zip(copied, joined):
        np.testing.assert_array_equal(_read(a), _read(b))
