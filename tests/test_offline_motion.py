"""Crossing times, shared trajectories, and along-edge coverage."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.offline_edge import EdgePlan, SIDES, edge_plan, feature_width, moving_frames


def test_feature_width_uses_the_narrower_component():
    cloud = np.ones(15)
    rain = np.zeros(15)
    rain[6:10] = 3
    width = feature_width(np.stack([cloud, rain]), 2)
    assert width[5] == 15 and width[6] == 4 and width[9] == 4 and width[10] == 15


def test_default_and_explicit_transport_at_the_public_door():
    from woof.cli import build_parser

    parser = build_parser()
    args = ["downscale", "archive", "--parent-domain", "1",
            "--parent-namelist", "parent.nml", "--child-config", "child.toml",
            "--ratio", "3", "--i-parent-start", "25", "--j-parent-start", "25",
            "--out", "run"]
    assert parser.parse_args(args).child_transport == "linear"
    parsed = parser.parse_args(args + ["--child-transport", "steering", "--edge-hold", "0"])
    assert parsed.child_transport == "steering" and parsed.edge_hold == 0.
    with pytest.raises(SystemExit):
        parser.parse_args(args + ["--child-transport", "unknown"])


def test_motion_intervals_land_on_the_clock(capsys):
    from woof.offline_edge import plan_child_edge

    cfg = SimpleNamespace(lbc_hydrometeor_envelope_km=0., dt=4/3, dx=320., dy=320.)
    assert edge_plan(cfg, 900).policy == "linear"
    assert edge_plan(cfg, 900).seconds == 900
    assert edge_plan(cfg, 60, "steering").policy == "linear"
    plan, receipt = plan_child_edge(cfg, 900, "steering", announce=True)
    assert plan.seconds == receipt["interval_seconds"] == 60
    assert receipt["child_transport"] == receipt["policy"] == "steering"
    assert "experimental steering" in capsys.readouterr().err
    cfg.lbc_hydrometeor_envelope_km = 25.
    assert edge_plan(cfg, 900).policy == "fixed"
    with pytest.raises(ValueError, match="--edge-hold 0"):
        edge_plan(cfg, 900, "steering")


@pytest.mark.parametrize("velocity", [0., 4., 20.])
def test_isolated_core_moves_at_the_edge_or_stays_linear(velocity):
    p = SimpleNamespace(child_ny=13, child_nx=13, parent_grid_ratio=1,
                        i_parent_start=6, j_parent_start=6)
    plan = EdgePlan("steering", 100, 250., 250., 0., 2)
    wind = np.zeros((2, 23, 23), dtype="f")
    wind[1] = velocity
    core = np.zeros((1, 23, 23), dtype="f")
    core[:, 7:9, 5] = 1
    series = []
    for amount in (1., 0.):
        fields = {"qh": core * amount, "qnh": core * amount * 8}
        sides = {}
        for s in SIDES:
            shape = (1, 13, 1) if s in SIDES[:2] else (1, 1, 13)
            sides[s] = {n: np.zeros(shape, "f") for n in (*fields, "qv")}
        sides["west"] = {n: a[:, 5:18, 5:6] for n, a in fields.items()}
        sides["west"]["qv"] = np.ones((1, 13, 1)) * amount
        series.append((sides, (wind, fields, True)))
    (a, old), (b, new) = series
    result, = moving_frames(a, b, (old, new), p, plan, 1, np)
    row = result["west"]
    assert np.all(row["qv"] == .5)
    np.testing.assert_array_equal(row["qnh"], row["qh"] * 8)
    if velocity > 4:
        assert row["qh"][0, 2, 0] == 0
        assert row["qh"][0, 6, 0] == pytest.approx(np.sqrt(.5))
    else:
        np.testing.assert_array_equal(row["qh"], .5 * a["west"]["qh"])


def test_lazy_motion_roundtrip_partial_and_across_seam():
    from woof.offline_edge import MotionIntervals, compact_interval

    plan = EdgePlan("steering", 10, 400., 400., 0., 3)
    stream = MotionIntervals(plan, ("qh", "qnh"), memory_bytes=1)
    rng = np.random.default_rng(100)
    for _ in range(3):
        stream.anchors.append({s: {n: rng.random((2, 4, 3), dtype="f")
                                   for n in ("qh", "qnh", "theta")} for s in SIDES})
    frames = [stream.anchors[0]]
    for k in range(1, 6):
        i, sub = divmod(k, 3)
        t = sub/3
        a, b = stream.anchors[i:i+2]
        frame = {s: {n: (1-t)*a[s][n] + t*b[s][n] for n in a[s]} for s in SIDES}
        for s in SIDES:
            frame[s]["qh"] += t*(1-t)
        stream.append(frame)
        frames.append(frame)
    assert stream.bounds[3] == (10, 40/3)
    seen = []
    stream.validate = lambda iv: seen.append(iv.start_seconds)
    for k in (0, 3, 2, 4, 0):
        expected = compact_interval(frames[k], frames[k+1], *stream.bounds[k])
        actual = stream[k]
        assert actual is stream[k]
        for n in expected.fields:
            for side in SIDES:
                a = getattr(actual.fields[n], side)
                b = getattr(expected.fields[n], side)
                np.testing.assert_array_equal(a.value, b.value)
                np.testing.assert_array_equal(a.tendency, b.tendency)
    assert len(seen) == 5
    with pytest.raises(IndexError):
        _ = stream[5]
    stream._compressed.close()


def test_restart_identity_matches_full_walk_and_rechecks_setup():
    from woof.ingest.lateral_bc import LateralBoundaries
    from woof.offline_edge import MotionIntervals
    from woof.state_serialization_contract import (
        STATE_SETUP_ARRAYS, STATE_SETUP_SCALARS, setup_fingerprint,
    )

    plan = EdgePlan("steering", 120, 250., 250., 0., 2)
    stream = MotionIntervals(plan, ("qr",))
    stream.anchors = [{s: {"qr": np.full((2, 3, 1), v, "f")} for s in SIDES}
                      for v in (0., 1.)]
    for frame in stream.anchors:
        stream.append(frame)
    eager = LateralBoundaries(tuple(stream))
    state = SimpleNamespace(**{n: np.zeros(2) for n in STATE_SETUP_ARRAYS},
                            **dict.fromkeys(STATE_SETUP_SCALARS, 0))
    for width in (5, 6):
        for value in (1., 2.):
            state.mub = value
            state.lateral_boundaries = LateralBoundaries(eager.intervals, width)
            expected = setup_fingerprint(state)
            state.lateral_boundaries = LateralBoundaries(stream, width)
            assert setup_fingerprint(state) == expected
            assert setup_fingerprint(state) == expected
    assert len(set(stream._digests.values())) == 4
    stream._compressed.close()


def test_steering_continuation_keeps_unscored_frames(monkeypatch):
    from woof import offline_edge as edge

    plan = EdgePlan("steering", 120, 300., 300., 0., 2)
    grid = SimpleNamespace(child_ny=9, child_nx=9, parent_grid_ratio=1,
                           i_parent_start=1, j_parent_start=1)
    wind = np.zeros((2, 9, 9), "f")
    wind[1] = 20.
    snapshots = []
    for index in (1, 6, 3):
        rain = np.zeros((1, 9, 9), "f")
        rain[:, index, 0] = 1.
        snapshots.append(SimpleNamespace(fields={"qr": rain}, receipt={}))
    monkeypatch.setattr(edge, "motion_donor", lambda frame, snap, *args: (wind, snap.fields, True))

    def prepare(count, seconds):
        cfg = SimpleNamespace(run_seconds=seconds, moist=True, mp_physics=18)
        contract = SimpleNamespace(frames=range(count))
        series, _, report = edge.prepare_edge(
            snapshots, contract, grid, cfg, plan, 1, "cpu")
        return series, report["served_fraction_of_source_by_side"]

    short, receipt = prepare(3, 30)
    first, first_receipt = prepare(2, 30)
    full, full_receipt = prepare(3, 240)
    try:
        assert receipt == first_receipt and receipt != full_receipt
        assert len(short) == len(full) == 4
        for i in (0, 1, 2, 3):
            a, b = short[i].fields["qr"], full[i].fields["qr"]
            for side in SIDES:
                for attr in ("value", "tendency"):
                    assert (getattr(getattr(a, side), attr).tobytes() ==
                            getattr(getattr(b, side), attr).tobytes())
    finally:
        for series in (short, first, full):
            series._compressed.close()
