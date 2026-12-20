# SPDX-License-Identifier: Apache-2.0
"""A tropical-cyclone track ends when its storm is lost (woof.hex.tc_products.link_tracks). No card, no files.

THE BREAKAGE (woof hex 0.7.12 release check, 18 Dec 2026: a 297,474-cell global variable mesh, hrrrv5 + storm
scheme, IFS 17 Dec 18Z, 72 h, hourly frames): tropical cyclone 1's last centre was at f023 (18.60 S 66.95 E); no
closed cyclonic low was found within reach for 41 frames, the reach grew 60 km for every hour, and a different low
2,234 km away (38.39 S 62.92 E) joined the track at f065. Every TC-1 map from f065 on had one straight line across
42 h with no centre between. Tropical cyclone 2 of the same run did the same from f011 to f039 (28 h, 1,836 km).

The centres here are that run's own, from the products door's per-frame centre files and its tropical-cyclones.json:
RUN_CENTRES holds every centre within 3,200 km of TC-1's f023 fix in each of the 73 hourly frames (frame = lead hour).
"""
import math

import numpy as np
import pytest

from woof.hex import tc_products as tc

KT_PER_MS = 1.0 / 0.514444
TC1_START = (-19.72, 68.46)
TC1_END = (-18.603, 66.952)

# (frame, lat, lon, mslp hPa, depression hPa, cyclonic tangential m/s, max 10 m wind kt, over water)
RUN_CENTRES = [
    (0, -19.72, 68.46, 1007.6, 3.5, 7.2, 25.5, 1), (0, -27.07, 38.517, 1007.9, 4.6, 6.7, 23.7, 1),
    (1, -19.72, 68.46, 1008.1, 2.9, 6.4, 21.8, 1), (1, -27.07, 38.517, 1008.6, 4.3, 6.4, 21.7, 1),
    (2, -19.72, 68.46, 1006.9, 3.4, 6.6, 22.9, 1), (2, -27.251, 38.066, 1008.8, 3.8, 6.7, 21.9, 1),
    (3, -19.72, 68.46, 1005.5, 3.2, 6.8, 23.6, 1), (3, -27.251, 38.066, 1008.1, 4.0, 6.9, 21.6, 1),
    (4, -19.72, 68.46, 1006.2, 3.0, 6.9, 24.6, 1), (4, -27.07, 38.517, 1007.9, 3.9, 6.6, 20.7, 1),
    (5, -19.72, 68.46, 1005.4, 3.1, 7.0, 25.6, 1), (5, -27.251, 38.066, 1007.6, 3.9, 6.9, 18.6, 1),
    (6, -19.72, 68.46, 1006.1, 3.0, 7.0, 25.8, 1), (6, -27.251, 38.066, 1008.9, 3.7, 6.9, 17.4, 1),
    (7, -19.281, 68.541, 1008.1, 2.6, 6.7, 26.1, 1), (7, -27.251, 38.066, 1009.3, 3.7, 6.8, 18.0, 1),
    (8, -19.72, 68.46, 1009.6, 2.8, 7.0, 26.6, 1), (8, -27.251, 38.066, 1010.1, 3.5, 6.7, 18.0, 1),
    (9, -19.72, 68.46, 1009.8, 2.9, 6.9, 26.7, 1), (9, -27.251, 38.066, 1010.5, 3.4, 6.7, 18.7, 1),
    (10, -19.425, 68.098, 1010.7, 2.7, 6.8, 26.5, 1), (10, -27.251, 38.066, 1011.3, 3.3, 6.7, 19.6, 1),
    (11, -19.425, 68.098, 1011.1, 2.6, 6.8, 26.6, 1), (11, -27.495, 38.459, 1011.3, 3.3, 6.4, 20.3, 1),
    (12, -18.987, 68.174, 1010.9, 2.4, 6.4, 26.3, 1), (12, -27.495, 38.459, 1011.7, 3.1, 6.3, 20.6, 1),
    (13, -19.425, 68.098, 1010.3, 2.7, 6.7, 26.0, 1), (13, -27.495, 38.459, 1011.0, 3.1, 6.3, 20.3, 1),
    (14, -18.987, 68.174, 1010.1, 2.5, 6.4, 25.5, 1), (14, -27.495, 38.459, 1010.3, 3.1, 6.3, 19.6, 1),
    (15, -19.144, 67.728, 1010.1, 2.5, 6.5, 25.9, 1), (15, -27.495, 38.459, 1010.2, 2.9, 6.3, 19.3, 1),
    (16, -19.144, 67.728, 1009.2, 2.5, 6.5, 25.5, 1), (16, -27.312, 38.911, 1009.7, 2.6, 6.0, 19.6, 1),
    (17, -19.144, 67.728, 1008.6, 2.5, 6.4, 25.0, 1), (17, -27.312, 38.911, 1009.2, 2.6, 5.9, 19.4, 1),
    (18, -18.872, 67.347, 1008.7, 2.3, 6.1, 25.0, 1), (18, -27.312, 38.911, 1009.3, 2.5, 5.8, 18.5, 1),
    (19, -18.872, 67.347, 1009.5, 2.3, 6.0, 25.0, 1), (19, -27.312, 38.911, 1009.6, 2.4, 5.7, 17.2, 1),
    (20, -27.312, 38.911, 1009.6, 2.2, 5.5, 15.9, 1), (20, -18.872, 67.347, 1010.7, 2.2, 6.0, 25.1, 1),
    (21, -27.553, 39.303, 1009.7, 2.2, 5.1, 14.3, 1), (21, -18.872, 67.347, 1011.4, 2.3, 5.9, 25.1, 1),
    (22, -27.553, 39.303, 1010.4, 2.1, 4.9, 13.2, 1), (22, -18.872, 67.347, 1012.0, 2.2, 5.8, 24.9, 1),
    (23, -18.603, 66.952, 1012.3, 2.1, 5.7, 24.2, 1), (30, 1.984, 83.336, 1008.5, 2.1, 3.9, 22.6, 1),
    (31, -45.623, 76.99, 1001.7, 4.8, 6.6, 33.7, 1), (31, 1.984, 83.336, 1008.7, 2.4, 4.1, 23.9, 1),
    (32, -45.701, 77.615, 1001.5, 4.4, 6.3, 33.1, 1), (32, 1.984, 83.336, 1009.2, 2.7, 4.3, 26.1, 1),
    (33, -45.365, 78.029, 1001.7, 4.6, 6.3, 32.6, 1), (33, 1.984, 83.336, 1009.9, 2.5, 4.6, 26.4, 1),
    (34, -45.02, 78.445, 1002.5, 4.6, 6.2, 31.3, 1), (35, -45.084, 79.054, 1003.1, 4.3, 5.7, 30.5, 1),
    (36, -44.72, 79.464, 1003.9, 4.2, 5.9, 30.7, 1), (36, 2.51, 84.508, 1009.1, 2.0, 6.4, 31.3, 1),
    (37, -44.355, 79.869, 1004.7, 3.9, 6.0, 31.0, 1), (37, 2.779, 84.176, 1007.4, 2.9, 6.7, 29.8, 1),
    (38, -43.786, 80.844, 1005.0, 3.8, 5.9, 31.2, 1), (38, 3.142, 83.12, 1006.7, 2.9, 6.8, 27.5, 1),
    (39, -43.786, 80.844, 1005.4, 3.6, 5.5, 30.6, 1), (39, 3.142, 83.12, 1005.9, 2.9, 6.9, 28.7, 1),
    (40, 3.142, 83.12, 1005.3, 3.4, 7.1, 32.1, 1), (41, 3.317, 83.512, 1005.9, 3.5, 8.0, 33.3, 1),
    (42, 3.317, 83.512, 1006.9, 3.8, 8.1, 32.1, 1), (43, 3.317, 83.512, 1007.8, 3.9, 8.2, 33.8, 1),
    (44, 3.586, 83.179, 1008.8, 3.5, 8.7, 32.8, 1), (45, 3.586, 83.179, 1009.0, 4.0, 8.7, 30.9, 1),
    (45, -2.037, 84.655, 1010.9, 2.7, 5.3, 33.1, 1), (46, 4.029, 83.238, 1008.5, 4.6, 9.2, 31.9, 1),
    (46, -1.862, 85.044, 1011.6, 2.0, 5.2, 32.6, 1), (47, 3.586, 83.179, 1008.3, 4.3, 8.9, 34.8, 1),
    (48, 4.029, 83.238, 1007.5, 4.2, 9.8, 34.2, 1), (49, 4.029, 83.238, 1006.2, 4.8, 10.0, 33.8, 1),
    (50, 4.472, 83.297, 1005.2, 5.4, 10.4, 33.9, 1), (51, 4.297, 82.904, 1004.2, 6.0, 10.9, 35.7, 1),
    (52, 4.297, 82.904, 1003.5, 6.8, 11.0, 37.6, 1), (53, 4.297, 82.904, 1003.6, 7.0, 11.0, 36.1, 1),
    (54, 4.297, 82.904, 1003.4, 7.7, 11.0, 35.6, 1), (55, 4.297, 82.904, 1003.2, 8.5, 10.9, 35.5, 1),
    (56, 4.297, 82.904, 1003.2, 8.9, 11.0, 34.7, 1), (57, 4.297, 82.904, 1002.9, 9.3, 11.0, 37.6, 1),
    (58, 4.297, 82.904, 1002.4, 9.9, 10.9, 37.4, 1), (59, 4.297, 82.904, 1002.0, 9.9, 10.7, 37.1, 1),
    (60, 4.297, 82.904, 1001.5, 9.7, 10.6, 38.1, 1), (61, 4.297, 82.904, 1001.4, 8.9, 10.5, 36.8, 1),
    (62, 4.297, 82.904, 1001.3, 8.2, 10.4, 35.7, 1), (63, 4.123, 82.511, 1000.6, 8.4, 9.9, 37.6, 1),
    (64, 4.297, 82.904, 1000.4, 8.4, 9.9, 35.5, 1), (65, 4.297, 82.904, 1000.4, 8.8, 9.8, 35.0, 1),
    (65, -38.387, 62.916, 1007.3, 3.6, 4.5, 25.1, 1), (66, 4.297, 82.904, 1000.9, 8.9, 9.8, 34.9, 1),
    (67, 4.297, 82.904, 1001.5, 8.9, 9.9, 34.6, 1), (67, -38.263, 63.496, 1007.4, 3.4, 4.8, 25.9, 1),
    (68, 4.297, 82.904, 1002.6, 8.5, 10.0, 34.9, 1), (69, 4.297, 82.904, 1003.6, 8.0, 10.2, 35.7, 1),
    (70, 4.297, 82.904, 1004.0, 7.8, 10.3, 34.7, 1), (71, 4.472, 83.297, 1003.8, 7.9, 10.8, 34.5, 1),
    (71, -38.785, 66.615, 1007.1, 3.9, 3.8, 26.2, 1), (72, 4.472, 83.297, 1003.3, 8.0, 10.6, 35.0, 1),
]

# tc-2 of the same run, its final track: f000-f011, then f039-f072 (the far low)
TC2_FIXES = [
    (0, 19.942, -53.68, 1010.1, 2.8, 6.0, 21.5, 1), (1, 20.354, -53.856, 1009.7, 2.8, 6.0, 20.6, 1),
    (2, 20.02, -54.137, 1010.6, 2.8, 6.1, 21.3, 1), (3, 20.02, -54.137, 1011.3, 2.4, 6.0, 20.4, 1),
    (4, 20.433, -54.312, 1010.6, 2.5, 6.1, 21.5, 1), (5, 20.433, -54.312, 1011.6, 2.2, 6.0, 23.7, 1),
    (6, 20.51, -54.767, 1011.5, 2.2, 5.9, 24.8, 1), (7, 20.847, -54.485, 1011.2, 2.5, 5.5, 25.0, 1),
    (8, 20.925, -54.939, 1011.6, 2.4, 5.5, 25.3, 1), (9, 21.001, -55.392, 1012.1, 2.1, 5.4, 25.9, 1),
    (10, 21.342, -55.108, 1011.7, 2.2, 5.2, 25.8, 1), (11, 21.416, -55.56, 1011.6, 2.0, 5.4, 25.1, 1),
    (39, 27.885, -72.298, 1007.7, 3.9, 5.7, 30.0, 1), (40, 27.939, -71.817, 1007.8, 3.9, 5.8, 30.4, 1),
    (41, 27.939, -71.817, 1007.6, 4.1, 6.6, 30.2, 1), (42, 28.337, -71.639, 1007.0, 4.8, 6.4, 29.4, 1),
    (43, 28.337, -71.639, 1006.3, 5.2, 6.9, 29.3, 1), (44, 28.39, -71.154, 1006.3, 4.8, 7.3, 28.0, 1),
    (45, 28.39, -71.154, 1005.8, 4.8, 7.6, 27.8, 1), (46, 28.39, -71.154, 1005.6, 4.7, 7.6, 27.2, 1),
    (47, 28.836, -70.48, 1005.0, 4.7, 7.5, 28.3, 1), (48, 28.836, -70.48, 1004.6, 4.3, 7.3, 28.7, 1),
    (49, 28.885, -69.989, 1003.9, 4.0, 7.5, 29.2, 1), (50, 29.325, -69.3, 1003.7, 3.4, 7.2, 29.7, 1),
    (51, 28.932, -69.497, 1003.3, 3.5, 7.0, 28.2, 1), (52, 29.325, -69.3, 1003.3, 3.1, 6.0, 27.8, 1),
    (55, 29.76, -68.6, 1003.0, 4.0, 4.8, 27.4, 1), (57, 32.584, -70.063, 1002.2, 5.3, 8.0, 40.8, 1),
    (58, 33.012, -69.328, 1000.1, 6.5, 8.5, 41.0, 1), (59, 33.772, -68.907, 998.6, 7.5, 8.7, 45.9, 1),
    (61, 31.755, -66.492, 998.4, 5.5, 8.7, 41.7, 1), (62, 32.133, -66.264, 997.5, 6.0, 9.1, 45.7, 1),
    (63, 32.133, -66.264, 996.9, 7.1, 10.2, 45.8, 1), (64, 32.535, -65.5, 996.4, 7.3, 9.6, 45.7, 1),
    (65, 32.535, -65.5, 996.5, 8.0, 10.4, 45.3, 1), (66, 32.931, -64.725, 996.1, 7.8, 9.1, 44.3, 1),
    (67, 32.58, -64.429, 995.2, 9.3, 10.2, 44.3, 1), (68, 32.967, -63.645, 994.8, 8.9, 9.4, 42.0, 1),
    (69, 32.967, -63.645, 994.6, 9.4, 10.1, 44.6, 1), (70, 32.981, -63.104, 993.9, 9.6, 10.3, 43.7, 1),
    (71, 32.624, -62.817, 994.4, 9.5, 10.6, 45.9, 1), (72, 32.633, -62.279, 994.4, 9.3, 10.4, 46.0, 1),
]

# tc-3 f000-f016 and tc-7 f043-f063 of the same run, their final tracks
TC3_FIXES = [
    (0, -10.073, -163.696, 1005.9, 2.3, 5.7, 22.0, 1), (2, -10.13, -163.286, 1007.0, 2.0, 5.1, 22.4, 1),
    (5, -10.13, -163.286, 1006.0, 2.0, 5.4, 22.1, 1), (10, -10.85, -163.807, 1005.4, 2.2, 5.3, 23.2, 1),
    (11, -10.85, -163.807, 1005.8, 2.2, 5.2, 23.3, 1), (12, -10.791, -164.22, 1006.0, 2.2, 5.4, 23.8, 1),
    (13, -10.791, -164.22, 1006.1, 2.5, 5.4, 24.1, 1), (14, -10.791, -164.22, 1006.0, 2.8, 5.4, 24.4, 1),
    (15, -10.791, -164.22, 1005.9, 2.9, 5.4, 24.1, 1), (16, -11.151, -164.474, 1005.7, 3.3, 5.3, 26.3, 1),
]
TC7_FIXES = [
    (43, -8.901, 178.062, 1006.3, 2.3, 4.1, 20.7, 1), (44, -8.901, 178.062, 1006.1, 2.1, 4.1, 21.6, 1),
    (45, -8.901, 178.062, 1005.9, 2.1, 4.1, 21.4, 1), (46, -9.246, 178.234, 1005.6, 2.3, 4.3, 21.9, 1),
    (47, -9.246, 178.234, 1005.8, 2.1, 4.4, 21.7, 1), (51, -9.246, 178.234, 1007.9, 2.1, 4.7, 20.5, 1),
    (52, -9.246, 178.234, 1007.7, 2.2, 4.8, 20.1, 1), (54, -9.246, 178.234, 1006.6, 2.5, 5.0, 23.1, 1),
    (55, -9.246, 178.234, 1006.2, 2.4, 5.1, 24.8, 1), (56, -9.246, 178.234, 1005.9, 2.0, 5.2, 24.8, 1),
    (58, -9.246, 178.234, 1005.3, 2.5, 5.3, 23.3, 1), (59, -9.246, 178.234, 1005.6, 2.5, 5.3, 21.5, 1),
    (60, -9.246, 178.234, 1005.7, 2.6, 5.3, 22.2, 1), (61, -9.246, 178.234, 1006.0, 2.5, 5.4, 21.5, 1),
    (62, -9.246, 178.234, 1006.1, 2.7, 5.4, 21.9, 1), (63, -9.246, 178.234, 1006.6, 2.7, 5.4, 21.4, 1),
]


def _centre(lat, lon, mslp, depression, tangential, vmax_kt, water):
    return {"lat": lat, "lon": lon, "mslp_hpa": mslp, "depression_hpa": depression,
            "cyclonic_tangential_ms": tangential, "vmax10_kt": vmax_kt, "vmax10_ms": vmax_kt / KT_PER_MS,
            "over_water": bool(water), "wind_radii_km": {}}


def _frames(rows, leads):
    by_lead = {lead: [] for lead in leads}
    for lead, *centre in rows:
        by_lead[lead].append(_centre(*centre))
    return [(float(lead), by_lead[lead]) for lead in leads]


def _km(a, b):
    return float(tc._distance_km(tc._xyz(np.array(a[0]), np.array(a[1]))[None, :], b[0], b[1])[0])


def _track_from(tracks, lat, lon):
    found = [t for t in tracks if (t[0]["lat"], t[0]["lon"]) == (lat, lon)]
    assert len(found) == 1, [(t[0]["lat"], t[0]["lon"]) for t in tracks]
    return found[0]


def test_tc1_of_the_run_ends_at_f023_and_the_far_low_never_joins_it():
    tracks = tc.link_tracks(_frames(RUN_CENTRES, range(73)))
    tc1 = _track_from(tracks, *TC1_START)
    assert [f["lead_hours"] for f in tc1] == [float(h) for h in range(24)]
    assert (tc1[-1]["lat"], tc1[-1]["lon"]) == TC1_END
    # the low at 38-39 S (f065, f067, f071) is outside the tropics: it starts no track and joins none
    assert not [f for t in tracks for f in t if f["lat"] < -30.0]
    named = tc.named_tracks(tracks)
    assert named[0][0] is tc1 and named[0][1] == pytest.approx(2.0)
    line = tc.track_overlays(tc1)["lines"][0]["points"]
    assert len(line) == 24 and tuple(line[-1]) == TC1_END
    assert max(_km(a, b) for a, b in zip(line, line[1:])) < tc.LINK_KM + tc.LINK_KM_PER_HOUR


def test_tc2_of_the_run_ends_at_f011():
    leads = range(73)
    tracks = tc.link_tracks(_frames(TC2_FIXES, leads))
    assert len(tracks) == 1   # the low found at f039 stands at 27.9 N: no track of its own
    assert [f["lead_hours"] for f in tracks[0]] == [float(h) for h in range(12)]


def test_no_track_of_the_run_crosses_more_than_the_gap():
    frames = _frames(RUN_CENTRES, range(73))
    gap = tc.max_gap_hours(tc.frame_interval_hours([lead for lead, _ in frames]))
    assert gap == pytest.approx(tc.TRACK_GAP_HOURS)
    for track in tc.link_tracks(frames):
        leads = [f["lead_hours"] for f in track]
        assert all(0.0 < b - a <= gap for a, b in zip(leads, leads[1:])), leads


def test_the_runs_weak_centres_that_flicker_keep_one_track():
    """tc-3 (missed f001, f003-f004, f006-f009; f005 -> f010 is 98 km) and tc-7 (missed f048-f050, f053, f057) of
    the same run: weak near-stationary centres under the finding floors for a few hourly frames."""
    for fixes in (TC3_FIXES, TC7_FIXES):
        tracks = tc.link_tracks(_frames(fixes, range(73)))
        assert len(tracks) == 1 and [f["lead_hours"] for f in tracks[0]] == [float(f[0]) for f in fixes]


def _moving(lat0, lon0, km_per_hour, bearing_deg, leads):
    """A storm moving at a steady speed: (lead, lat, lon, ...) rows on the sphere."""
    rows = []
    for lead in leads:
        d = km_per_hour * lead / tc.EARTH_RADIUS_KM
        b = math.radians(bearing_deg)
        la0, lo0 = math.radians(lat0), math.radians(lon0)
        la = math.asin(math.sin(la0) * math.cos(d) + math.cos(la0) * math.sin(d) * math.cos(b))
        lo = lo0 + math.atan2(math.sin(b) * math.sin(d) * math.cos(la0), math.cos(d) - math.sin(la0) * math.sin(la))
        rows.append((lead, round(math.degrees(la), 3), round(math.degrees(lo), 3), 1000.0, 6.0, 8.0, 40.0, 1))
    return rows


@pytest.mark.parametrize("km_per_hour", [10.0, 20.0, 40.0, 60.0])
def test_a_storm_at_real_speeds_keeps_one_track_over_one_and_two_frame_misses(km_per_hour):
    leads = list(range(49))
    missed = {10, 20, 21, 30, 31, 32, 33, 34}   # one, two, and five frames in a row (6 h without a fix)
    rows = [r for r in _moving(15.0, -45.0, km_per_hour, 290.0, leads) if r[0] not in missed]
    tracks = tc.link_tracks(_frames(rows, leads))
    assert len(tracks) == 1 and len(tracks[0]) == len(rows)


def test_six_hourly_frames_keep_a_track_over_a_two_frame_miss_and_end_it_after_three():
    leads = list(range(0, 121, 6))
    assert tc.max_gap_hours(tc.frame_interval_hours(leads)) == pytest.approx(18.0)
    two = [r for r in _moving(-15.0, 150.0, 25.0, 260.0, leads) if r[0] not in (36, 42)]
    tracks = tc.link_tracks(_frames(two, leads))
    assert len(tracks) == 1 and len(tracks[0]) == len(two)
    three = [r for r in _moving(-15.0, 150.0, 25.0, 260.0, leads) if r[0] not in (36, 42, 48)]
    tracks = tc.link_tracks(_frames(three, leads))
    assert [len(t) for t in tracks] == [6, len(three) - 6]   # the storm found again starts a track of its own


def test_a_hole_in_the_frames_ends_the_track():
    """Frames missing from the run (f024-f064 here) are a gap like any other: the median frame interval stays the
    run's own hour, and a centre 300 km on after 42 h starts a track of its own."""
    leads = list(range(24)) + list(range(65, 73))
    assert tc.frame_interval_hours(leads) == pytest.approx(1.0)
    rows = [(lead, -18.6, 66.95, 1006.0, 4.0, 7.0, 30.0, 1) for lead in range(24)]
    rows += [(lead, -21.2, 67.5, 1006.0, 4.0, 7.0, 30.0, 1) for lead in range(65, 73)]
    tracks = tc.link_tracks(_frames(rows, leads))
    assert [len(t) for t in tracks] == [24, 8]


def test_each_hours_draw_numbers_the_views_the_same():
    """A live draw judges the frames so far: a track's end depends only on the frames before it, so every named
    track of an earlier hour's draw is the start of the same named track in every later draw."""
    frames = _frames(RUN_CENTRES, range(73))
    final = [t for t, _ in tc.named_tracks(tc.link_tracks(frames))]
    for hour in range(1, 73):
        so_far = [t for t, _ in tc.named_tracks(tc.link_tracks(frames[:hour]))]
        assert len(so_far) <= len(final)
        for early, late in zip(so_far, final):
            assert early == late[:len(early)]


def test_the_gap_rule_and_the_written_rules():
    assert tc.frame_interval_hours([0.0]) is None and tc.max_gap_hours(None) == tc.TRACK_GAP_HOURS
    assert tc.max_gap_hours(1.0) == pytest.approx(6.0) and tc.max_gap_hours(3.0) == pytest.approx(9.0)
    assert tc.frame_interval_hours([0.0, 1.0, 2.0, 2.0, 3.0, 44.0, 45.0]) == pytest.approx(1.0)


def test_the_written_file_names_the_gap(tmp_path):
    import json

    out = tc.write_tracks([], tmp_path / "tropical-cyclones.json", start="2026-12-17_18:00:00")
    rules = json.loads(out.read_text())["rules"]
    assert rules["track_gap_hours"] == tc.TRACK_GAP_HOURS and rules["track_missed_frames"] == tc.TRACK_MISSED_FRAMES
    assert rules["link_km"] == tc.LINK_KM and rules["link_km_per_hour"] == tc.LINK_KM_PER_HOUR
