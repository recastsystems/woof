# SPDX-License-Identifier: Apache-2.0
"""A swath track ends where its feature is lost.

THE BREAKAGE THIS PREVENTS: a track was never closed and its reach, the row's speed times the hours since its last
feature, grew with the gap.  A convective area lost early took a different one hundreds of kilometres away hours later,
and the plan showed that track's projected path, its ring and its ignition hour along the line between two storms.
"""

from __future__ import annotations

import dataclasses

import pytest

from woof.hex.swath import registry, track
from woof.hex.swath.detect import Feature
from woof.hex.swath.errors import SwathDocumentError

HOUR = 3600.0


@pytest.fixture(scope="module")
def rows():
    return registry.load_metrics().metric_rows


def _feature(metric: str, frame: int, hour: float, lat: float, lon: float, name: str = "a") -> Feature:
    return Feature(feature_id=f"{metric}:f{frame:03d}:{name}", metric_id=metric, threat_class="x", frame_index=frame,
                   time_seconds=hour * HOUR, latitude_deg=lat, longitude_deg=lon, extremum_value=45.0,
                   area_km2=5.0e4, cell_count=20, seed_cell=1)


def _tracks(rows, metric, features):
    return [[(p.frame_index, round(p.longitude_deg, 2)) for p in item.points]
            for item in track.associate(features, rows) if item.metric_id == metric]


@pytest.mark.parametrize("metric", ["deep_convection_area", "severe_convection_area", "heavy_rainfall_area",
                                    "damaging_wind_area"])
def test_a_storm_that_forms_later_far_away_is_a_track_of_its_own(rows, metric):
    """Hourly frames: one area at hours 0 to 2, nothing for five hours, another 500 km east from hour 8.  At 90 km/h the
    lost track's reach had grown to 540 km, so the second storm joined the first."""
    first = [_feature(metric, h, h, 38.0, -97.0 + 0.4 * h) for h in (0, 1, 2)]
    second = [_feature(metric, h, h, 38.0, -90.5 + 0.4 * (h - 8)) for h in (8, 9, 10)]
    assert _tracks(rows, metric, first + second) == [
        [(0, -97.0), (1, -96.6), (2, -96.2)], [(8, -90.5), (9, -90.1), (10, -89.7)]]


def test_one_missed_hour_is_still_the_same_storm(rows):
    metric = "deep_convection_area"
    features = [_feature(metric, h, h, 38.0, -97.0 + 0.4 * h) for h in (0, 1, 3, 4)]
    assert len(_tracks(rows, metric, features)) == 1
    two_missed = [_feature(metric, h, h, 38.0, -97.0 + 0.4 * h) for h in (0, 1, 4, 5)]
    assert len(_tracks(rows, metric, two_missed)) == 2


def test_consecutive_frames_always_join_however_far_apart_they_are(rows):
    """Six-hourly history: the next frame is past maximum_gap_hours and still the next frame."""
    metric = "deep_convection_area"
    features = [_feature(metric, i, 6.0 * i, 38.0, -97.0 + 2.0 * i) for i in range(4)]
    assert len(_tracks(rows, metric, features)) == 1
    # One missed six-hourly frame is twelve hours without a sight of it: a new storm.
    missed = [_feature(metric, i, 6.0 * i, 38.0, -97.0 + 2.0 * i) for i in (0, 1, 3, 4)]
    assert len(_tracks(rows, metric, missed)) == 2


def test_a_cyclone_centre_may_sink_for_one_best_track_interval(rows):
    metric = "extratropical_cyclone_centre"
    kept = [_feature(metric, i, 3.0 * i, 45.0, -60.0 + i) for i in (0, 1, 3, 4)]        # six hours between two fixes
    assert len(_tracks(rows, metric, kept)) == 1
    lost = [_feature(metric, i, 3.0 * i, 45.0, -60.0 + i) for i in (0, 1, 4, 5)]        # nine
    assert len(_tracks(rows, metric, lost)) == 2


def test_a_lost_track_does_not_take_a_feature_from_a_followed_one_and_keeps_its_number(rows):
    metric = "deep_convection_area"
    features = [_feature(metric, h, h, 38.0, -97.0) for h in (0, 1)]
    features += [_feature(metric, h, h, 38.0, -91.0, "b") for h in range(0, 8)]
    features += [_feature(metric, h, h, 38.0, -97.0, "c") for h in (6, 7)]              # where the first one was
    found = [item for item in track.associate(features, rows) if item.metric_id == metric]
    assert [item.track_id.rsplit(":", 1)[1] for item in found] == ["t000", "t001", "t002"]
    assert [item.frames for item in found] == [2, 8, 2]


def test_the_projected_path_no_longer_crosses_the_gap(rows):
    """What the plan draws: from hour 8 the new storm's path stays with it; joined, its speed was the jump's."""
    metric = "deep_convection_area"
    features = [_feature(metric, h, h, 38.0, -97.0) for h in (0, 1, 2)]
    features += [_feature(metric, h, h, 38.0, -91.5) for h in (8, 9)]
    found = [item for item in track.associate(features, rows) if item.metric_id == metric]
    assert max(item.displacement_km() for item in found) < 1.0
    open_ended = dataclasses.replace(rows[metric], track=dataclasses.replace(
        rows[metric].track, maximum_missed_frames=100, maximum_gap_hours=1000.0))
    joined = track.associate(features, {**rows, metric: open_ended})
    assert max(item.displacement_km() for item in joined) > 450.0       # what every release before planned


def test_every_shipped_row_states_both_limits_and_a_bad_one_is_refused(rows):
    for row in rows.values():
        assert row.track.maximum_missed_frames in (1, 2) and row.track.maximum_gap_hours in (2.0, 6.0), row.id
    old = registry.TrackRow.from_mapping({"maximum_speed_km_per_hour": 90.0, "minimum_frames": 2}, "m")
    assert (old.maximum_missed_frames, old.maximum_gap_hours) == (1, 2.0)
    for bad in ({"maximum_missed_frames": -1}, {"maximum_missed_frames": 1.5}, {"maximum_missed_frames": True},
                {"maximum_gap_hours": 0.0}, {"maximum_gap": 3}):
        with pytest.raises(SwathDocumentError):
            registry.TrackRow.from_mapping({"maximum_speed_km_per_hour": 90.0, **bad}, "m")
