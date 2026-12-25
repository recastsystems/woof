# SPDX-License-Identifier: Apache-2.0
"""Tropical-cyclone products from a run's own fields: each closed low that forms in the tropics, tracked over the run.

THE BREAKAGE THIS PREVENTS (render-anywhere item 25, Fiji, GFS 2026-11-22 06Z, hrrrv5): a closed 999.8 hPa low sat
near 14 S 170 W with IVT over 1,300 kg/m/s, and the product path named it nowhere: no centre, no track, no minimum
pressure or maximum wind, no wind swath. The products door now finds such lows in every frame, links them into
tracks, writes each track's series (``tropical-cyclones.json``) and draws a view about each track whose maps carry
the track, its centres, their pressure and wind, and the outermost 34, 50 and 64 kt wind radii.

What counts, the same at any longitude and in either hemisphere:

* a centre is a minimum of sea-level pressure on a 1-degree screen (wrapped across 180 degrees), refined to the
  lowest cell within 150 km; it is CLOSED when the mean pressure 250 to 450 km out is at least
  ``MIN_DEPRESSION_HPA`` above it AND every one of ``SECTORS`` compass sectors of that ring stands at least
  ``MIN_SECTOR_RISE_HPA`` above it (closed all round, not on average), and CYCLONIC when the mean 10 m tangential
  wind 50 to 300 km out turns the hemisphere's cyclonic way (anticlockwise in the north, clockwise in the south) at
  ``MIN_TANGENTIAL_MS`` or more and turns that way in at least ``MIN_CYCLONIC_SECTORS`` of the sectors (a
  circulation all round, not a trough's one-sided shear);
* a track starts only at a centre within ``TROPICAL_LATITUDE`` of the equator and over water, and is followed
  after that wherever it goes (the next frame's centre within ``LINK_KM`` plus ``LINK_KM_PER_HOUR`` per hour since
  the track's last fix) until its storm is lost: a track that no centre has joined for longer than max_gap_hours
  (the longer of ``TRACK_GAP_HOURS`` and ``TRACK_MISSED_FRAMES`` missed frames of the run's own output) ENDS there,
  and a low found later never joins it (link_tracks);
* the maximum wind is the largest 10 m wind within ``MAX_WIND_RADIUS_KM`` of the centre, and each wind radius the
  furthest cell within 600 km at or above 34, 50 or 64 kt;
* a track is NAMED, and gets a view of its own, only once ``NAME_FIXES`` fixes in a row over at least
  ``NAME_HOURS`` each meet the naming criteria: closed (the depression floor) with a mean cyclonic tangential wind of
  ``NAME_MIN_TANGENTIAL_MS``, twice the finding floor, over water within the tropics (named_at). A named track stays
  named while it is followed (hysteresis), and its view then draws every frame since the track began. A track that
  is never named is written as a candidate and draws nothing.

THE BREAKAGE THE NAMING RULE PREVENTS (site release, 10 Dec 2026, gpuwm 3.0.14 + woof hex 0.7.6, hex-zoom-default,
96 -> 3 km zoom globe over Oklahoma, GFS 2026-12-08 06Z): the products door judged each live hour from that hour's
frame alone, so a centre that met the 2 hPa and 3 m/s floors in one frame was a view. A 1,007.5 hPa, 27 kt low at
10.7 N 75.6 W off Colombia, found at f002 only and carried by no agency's tcvitals, was drawn as "Tropical cyclone 3"
in the default-numerics arm and not in the speed-mode arm: round-off chose whether a map showed it. The two storms
JTWC carried in that cycle's tcvitals (05S Bertrand, 6.5 S 81.2 E, 941 hPa; 06B, 3.6 N 80.8 E, 1,002 hPa) were found
in every frame (default arm: depressions 16.0-48.6 and 2.6-5.3 hPa, cyclonic winds 12.4-12.9 and 8.0-8.4 m/s) and
are named at f002. Objective trackers name a system only after it has persisted (Camargo and Zebiak 2002; Zhao et
al. 2009 count days for climate; a few-hour forecast product uses three hourly frames). The margin is carried by the
wind: 06B's weakest hour in any of the four arms (7.2 m/s, convection-permitting, f006) stands 1.2 m/s above the
naming wind and the Colombia low (3.7-4.7 m/s) 1.3 m/s below it, against 0.1 m/s between the arms; the named lists of
the default and speed arms of both zooms are the same (Bertrand and 06B, named at f002). Its modelled depression (2.6 hPa at its weakest on 97 km cells) leaves no room for a depression
margin above the finding floor, so the depression test is the floor's. No warm-core test is made: the finder reads
the lowest model level only.

Sea-level pressure is reduced from the frame's own surface pressure, terrain and lowest-level temperature
(storm_tracker.sea_level_pressure), as the tracker the storm-following runs use. NumPy on the host: one pass of a
few 1-D cell arrays per frame (about a second on a 120,000-cell mesh); the maps are drawn by the renderer.
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "gpuwm-hex.tropical-cyclones/v1"
TROPICAL_LATITUDE = 23.5   # the tropics: a closed low off Florida at 29.8 N (Cape run, 22 Nov) is not one
MIN_DEPRESSION_HPA = 2.0
RING_KM = (250.0, 450.0)
TANGENTIAL_RING_KM = (50.0, 300.0)
MIN_TANGENTIAL_MS = 3.0
# Closed and cyclonic ALL ROUND (render-anywhere item 56, verify-2, GFS 2026-11-22 12Z, all five runs): a lee
# trough west of Luzon under a monsoon surge, on 100 km cells, met the ring-mean tests (1,015.9 hPa, 29 kt) and was
# drawn as "Tropical cyclone 3" in every run, where the map shows north-east flow and open 1,016-1,020 hPa isobars.
# A trough is open on one side and its flow turns one way on one side only; a cyclone's is not.
SECTORS = 8
MIN_SECTOR_RISE_HPA = 0.5
MIN_CYCLONIC_SECTORS = 7
# Labels on a track's map: fixes closer than this many label widths (in km on the view) share one label, which names
# their hours, the deepest pressure and the strongest wind among them (render-anywhere item 56: the f000 label stood
# under the f001-f003 one, so the map read "32 kt kt").
LABEL_WIDTH_PX = 150.0
VIEW_PICTURE_WIDTH_PX = 1150.0
MAX_WIND_RADIUS_KM = 300.0
REFINE_KM = 150.0
SUPPRESS_KM = 600.0
LINK_KM = 250.0
LINK_KM_PER_HOUR = 60.0
# A track ends when its storm is lost (link_tracks, max_gap_hours): no centre has joined it for longer than one
# best-track fix interval, or than TRACK_MISSED_FRAMES missed frames where the run's frames are further apart.
TRACK_GAP_HOURS = 6.0
TRACK_MISSED_FRAMES = 2
WIND_RADII_KT = (34.0, 50.0, 64.0)
WIND_RADII_REACH_KM = 600.0
KT_PER_MS = 1.0 / 0.514444
EARTH_RADIUS_KM = 6371.229
# Naming (named_at): persistence and margins clear of the finding floors (MIN_DEPRESSION_HPA, MIN_TANGENTIAL_MS).
NAME_FIXES = 3
NAME_HOURS = 2.0
NAME_MIN_DEPRESSION_HPA = MIN_DEPRESSION_HPA
NAME_MIN_TANGENTIAL_MS = 6.0
#: Bump when frame_centres' output for one frame changes: cached centres of another version are found again.
CENTRES_VERSION = 1


def classify(vmax_kt: float) -> str:
    """The intensity words every basin's agency shares (their own names for the strongest class differ)."""
    if vmax_kt >= 64.0:
        return "tropical cyclone (64 kt or more)"
    if vmax_kt >= 34.0:
        return "tropical storm (34-63 kt)"
    return "tropical depression (under 34 kt)"


def _xyz(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def _distance_km(xyz_cells, lat0: float, lon0: float):
    centre = _xyz(np.array(lat0), np.array(lon0))
    return EARTH_RADIUS_KM * np.arccos(np.clip(xyz_cells @ centre, -1.0, 1.0))


def frame_centres(lat, lon, mslp_hpa, u10, v10, water, *, xyz=None) -> list[dict[str, Any]]:
    """The closed cyclonic lows of one frame (cells as 1-D arrays, degrees), deepest first."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = (np.asarray(lon, dtype=np.float64) + 540.0) % 360.0 - 180.0
    p = np.asarray(mslp_hpa, dtype=np.float64)
    u, v = np.asarray(u10, dtype=np.float64), np.asarray(v10, dtype=np.float64)
    xyz = _xyz(lat, lon) if xyz is None else xyz
    ok = np.isfinite(p) & np.isfinite(u) & np.isfinite(v)
    # 1-degree screen of the lowest pressure, wrapped in longitude.
    iy = np.clip(np.floor(lat + 90.0).astype(int), 0, 179)
    ix = np.floor(lon + 180.0).astype(int) % 360
    screen = np.full((180, 360), np.inf)
    np.minimum.at(screen, (iy[ok], ix[ok]), p[ok])
    padded = np.pad(screen, ((1, 1), (0, 0)), constant_values=np.inf)
    padded = np.concatenate((padded[:, -1:], padded, padded[:, :1]), axis=1)
    around = np.array([padded[1 + dy:181 + dy, 1 + dx:361 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                       if (dy, dx) != (0, 0)])
    lowest = around.min(axis=0)
    highest = np.where(np.isfinite(around), around, -np.inf).max(axis=0)
    # a minimum (a tie with a neighbour included: a centre on a box edge) that is not a flat plateau; the
    # SUPPRESS_KM pass keeps one centre of a tied pair
    rows, cols = np.nonzero(np.isfinite(screen) & (screen <= lowest) & (screen < highest - 0.25))
    order = np.argsort(screen[rows, cols])
    found: list[dict[str, Any]] = []
    for row, col in zip(rows[order], cols[order]):
        glat, glon = row - 89.5, col - 179.5
        if any(_distance_km(_xyz(np.array(c["lat"]), np.array(c["lon"]))[None, :], glat, glon)[0] < SUPPRESS_KM
               for c in found):
            continue
        distance = _distance_km(xyz, glat, glon)
        near = ok & (distance <= REFINE_KM)
        if not near.any():
            continue
        centre = int(np.flatnonzero(near)[np.argmin(p[near])])
        clat, clon = float(lat[centre]), float(lon[centre])
        distance = _distance_km(xyz, clat, clon)
        ring = ok & (distance >= RING_KM[0]) & (distance <= RING_KM[1])
        if ring.sum() < 6:
            continue
        depression = float(p[ring].mean() - p[centre])
        if depression < MIN_DEPRESSION_HPA:
            continue
        # the plane tangent at the centre: compass sectors and the tangential 10 m wind (anticlockwise positive)
        lat0, lon0 = math.radians(clat), math.radians(clon)
        east = np.array((-math.sin(lon0), math.cos(lon0), 0.0))
        north = np.array((-math.sin(lat0) * math.cos(lon0), -math.sin(lat0) * math.sin(lon0), math.cos(lat0)))
        if not closed_all_round(xyz[ring] @ east, xyz[ring] @ north, p[ring], float(p[centre])):
            continue
        band = ok & (distance >= TANGENTIAL_RING_KM[0]) & (distance <= TANGENTIAL_RING_KM[1])
        if band.sum() < 6:
            continue
        x, y = xyz[band] @ east, xyz[band] @ north
        r = np.hypot(x, y)
        tangential = (-y * u[band] + x * v[band]) / np.where(r > 0, r, 1.0)
        sign = 1.0 if clat >= 0.0 else -1.0
        cyclonic = float(np.mean(tangential)) * sign
        if cyclonic < MIN_TANGENTIAL_MS:
            continue
        if cyclonic_sectors(x, y, tangential * sign) < MIN_CYCLONIC_SECTORS:
            continue
        speed = np.hypot(u, v)
        inner = ok & (distance <= MAX_WIND_RADIUS_KM)
        strongest = int(np.flatnonzero(inner)[np.argmax(speed[inner])])
        reach = ok & (distance <= WIND_RADII_REACH_KM)
        radii = {}
        for kt in WIND_RADII_KT:
            strong = reach & (speed * KT_PER_MS >= kt)
            radii[f"{kt:.0f}kt"] = round(float(distance[strong].max()), 1) if strong.any() else None
        vmax = float(speed[strongest])
        found.append({
            "lat": round(clat, 3), "lon": round(clon, 3), "mslp_hpa": round(float(p[centre]), 1),
            "depression_hpa": round(depression, 1), "vmax10_ms": round(vmax, 1),
            "vmax10_kt": round(vmax * KT_PER_MS, 1), "rmw_km": round(float(distance[strongest]), 1),
            "cyclonic_tangential_ms": round(cyclonic, 1), "over_water": bool(water[centre]),
            "wind_radii_km": radii, "class": classify(vmax * KT_PER_MS),
        })
    return found


def _sector_of(x, y) -> np.ndarray:
    return (np.floor((np.arctan2(y, x) + math.pi) / (2.0 * math.pi) * SECTORS).astype(int)) % SECTORS


def closed_all_round(x, y, ring_pressure, centre_pressure: float) -> bool:
    """Whether every compass sector of the ring (cells at tangent-plane x, y) stands ``MIN_SECTOR_RISE_HPA`` above
    the centre: an isobar closes round it. A sector with no cell is not closed."""
    sector = _sector_of(np.asarray(x), np.asarray(y))
    pressure = np.asarray(ring_pressure, dtype=np.float64)
    for k in range(SECTORS):
        here = sector == k
        if not here.any() or float(pressure[here].mean()) - centre_pressure < MIN_SECTOR_RISE_HPA:
            return False
    return True


def cyclonic_sectors(x, y, cyclonic_tangential) -> int:
    """How many compass sectors' mean 10 m wind turns the cyclonic way (``cyclonic_tangential`` > 0)."""
    sector = _sector_of(np.asarray(x), np.asarray(y))
    wind = np.asarray(cyclonic_tangential, dtype=np.float64)
    return sum(1 for k in range(SECTORS) if (sector == k).any() and float(wind[sector == k].mean()) > 0.0)


def frame_interval_hours(leads: Sequence[float]) -> float | None:
    """The run's own frame interval (h): the median step between consecutive leads (in time order), None before a
    second frame. A median, so a hole of missing frames does not widen it."""
    steps = [b - a for a, b in zip(leads, leads[1:]) if b - a > 1e-6]
    return float(np.median(steps)) if steps else None


def max_gap_hours(interval_hours: float | None) -> float:
    """How long (h) a track may go with no centre joining it and still be followed: the longer of one best-track fix
    interval (``TRACK_GAP_HOURS``) and ``TRACK_MISSED_FRAMES`` missed frames at the run's frame interval (link_tracks
    gives the reasons and the breakage)."""
    missed = (TRACK_MISSED_FRAMES + 1) * interval_hours if interval_hours else 0.0
    return max(TRACK_GAP_HOURS, missed)


def link_tracks(frames: Sequence[tuple[float, list[dict[str, Any]]]]) -> list[list[dict[str, Any]]]:
    """Centres linked frame to frame: (lead hours, centres) in time order -> tracks (lists of fixes).

    Each open track, in the order the tracks began, takes the nearest centre not yet taken within its reach,
    ``LINK_KM`` plus ``LINK_KM_PER_HOUR`` per hour since its last fix: ``LINK_KM`` covers the frame-to-frame wander of
    a centre found on a 1-degree screen and refined within ``REFINE_KM``, and 60 km/h (16.7 m/s) is three times the
    mean translation speed of tropical cyclones (about 20 km/h, Kossin 2018), so a real storm's next centre lies
    inside it. A track that no centre has joined for longer than max_gap_hours ENDS: its storm is lost, no later
    frame's centre is offered to it, and a low found later starts a track of its own where one may start (in the
    tropics, over water) or none. The drawn line (track_overlays) joins a track's own fixes only, so no line spans
    more than that gap.

    The gap. ``TRACK_GAP_HOURS`` (6 h) is the fix interval of an agency's best track (HURDAT2, IBTrACS): a line
    between two fixes no further apart in time spans no more than a line between two best-track fixes.
    ``TRACK_MISSED_FRAMES`` (2) keeps a weak centre that dips under the finding floors for one or two frames on its
    track where the run's frames are 3 h or more apart, where 6 h would allow one missed frame or none (6-hourly
    frames: 18 h). The frame interval is the median step of the frames so far (frame_interval_hours), so each
    frame's links depend only on the frames before it and a view's number is the same in every hour's draw
    (named_tracks). On the hourly frames of the run below, each of the 35 gaps of 2 to 6 h in its final tracks and
    candidates closed within 343 km of the last fix (weak near-stationary centres under the floors for up to five
    frames among them: tc-3 f005 to f010, 98 km; a candidate f052 to f058, 0 km), and each of the 8 gaps of 7 h or
    more closed on a centre 501 to 2,234 km away.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 release check, 18 Dec 2026: a 297,474-cell global variable mesh,
    hrrrv5 + storm scheme, IFS 17 Dec 18Z, 72 h, hourly frames, the products door's live and end draws): a track
    was never closed and its reach grew 60 km for every hour without a fix, to 2,770 km after 42 h. Tropical
    cyclone 1's last centre was at f023 (18.60 S 66.95 E); no closed cyclonic low was found within reach for 41
    frames; a different low at 38.39 S 62.92 E joined it at f065, 2,234 km away, and every TC-1 map from f065 on
    had one straight line across 42 h with no centre between. Tropical cyclone 2 did the same, f011 at 21.42 N
    55.56 W to a low at 27.89 N 72.30 W at f039 (28 h, 1,836 km), and five of the run's candidates joined
    centres 501 to 1,336 km away after 7 to 34 h."""
    tracks: list[list[dict[str, Any]]] = []
    following: list[list[dict[str, Any]]] = []
    leads: list[float] = []
    for lead, centres in frames:
        leads.append(lead)
        gap = max_gap_hours(frame_interval_hours(leads))
        following = [track for track in following if lead - track[-1]["lead_hours"] <= gap + 1e-6]
        taken: set[int] = set()
        for track in following:
            last = track[-1]
            reach = LINK_KM + LINK_KM_PER_HOUR * max(0.0, lead - last["lead_hours"])
            best = None
            for index, centre in enumerate(centres):
                if index in taken:
                    continue
                d = _distance_km(_xyz(np.array(centre["lat"]), np.array(centre["lon"]))[None, :],
                                 last["lat"], last["lon"])[0]
                if d <= reach and (best is None or d < best[0]):
                    best = (d, index)
            if best is not None and lead > last["lead_hours"]:
                taken.add(best[1])
                track.append({**centres[best[1]], "lead_hours": lead})
        for index, centre in enumerate(centres):
            if index not in taken and abs(centre["lat"]) <= TROPICAL_LATITUDE and centre["over_water"]:
                tracks.append([{**centre, "lead_hours": lead}])
                following.append(tracks[-1])
    return tracks


def frame_terrain(history: Path, names, vertical: Path | None = None) -> np.ndarray:
    """The cells' ground height for one frame: its own zgrid or ter, else the zgrid of ``vertical`` (the run's init or
    its meta/zgrid.nc, as the products door resolves it), else the run's own meta/zgrid.nc beside the frames.
    THE BREAKAGE THIS PREVENTS (hex 0.7.0, gfs_v17 60 km front door): an ArWen-route frame (cuda-history) carries no
    zgrid, so the finder stopped on KeyError 'zgrid' and the run got no tropical-cyclone product at all."""
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    if "zgrid" in names:
        return np.asarray(names["zgrid"][:, 0], dtype=np.float64)
    if "ter" in names:
        value = np.asarray(names["ter"][:], dtype=np.float64)
        return value[0] if value.ndim >= 2 and value.shape[0] == 1 else value
    from .run_vertical import find_vertical_file
    source = Path(vertical) if vertical is not None else find_vertical_file(None, [Path(history)])
    if source is None or not Path(source).is_file():
        raise KeyError(f"zgrid: {Path(history).name} holds no zgrid or ter, and no meta/zgrid.nc lies beside the run")
    with NETCDF, Dataset(source) as grid:
        if "zgrid" in grid.variables:
            return np.asarray(grid.variables["zgrid"][:, 0], dtype=np.float64)
        return np.asarray(grid.variables["ter"][:], dtype=np.float64).reshape(-1)


class NotTrackable(ValueError):
    """A frame without the ground fields a cyclone is found by: no track is looked for, and nothing has failed."""


def read_frame(history: Path, mesh_xyz=None, vertical: Path | None = None) -> dict[str, np.ndarray]:
    """The cell arrays one history frame gives the finder; :class:`NotTrackable` when the frame has no 10 m wind or
    surface pressure (a run without a surface layer, the `none` suite: it said "not found: KeyError: 'u10'")."""
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF
    from .storm_tracker import sea_level_pressure

    with NETCDF, Dataset(history) as data:
        names = data.variables
        absent = [name for name in ("surface_pressure", "u10", "v10") if name not in names]
        if absent:
            raise NotTrackable(f"the frames carry no {', '.join(absent)}, which a cyclone is found by (a run without a "
                               "surface layer writes no 10 m wind)")

        def first(name):
            value = np.asarray(names[name][:], dtype=np.float64)
            return value[0] if value.ndim >= 2 and value.shape[0] == 1 else value

        lat = np.degrees(first("latCell"))
        lon = np.degrees(first("lonCell"))
        terrain = frame_terrain(history, names, vertical)
        theta = np.asarray(names["theta"][0, :, 0], dtype=np.float64)
        pressure = np.asarray(names["pressure"][0, :, 0], dtype=np.float64)
        psfc = first("surface_pressure")
        u10, v10 = first("u10"), first("v10")
        water = first("xland") > 1.5 if "xland" in names else terrain < 1.0
    t_low = theta * (pressure / 1.0e5) ** (287.04 / 1004.5)
    mslp = np.asarray(sea_level_pressure(psfc, terrain, t_low), dtype=np.float64) / 100.0
    return {"lat": lat, "lon": lon, "mslp_hpa": mslp, "u10": u10, "v10": v10, "water": water}


def _cached_centres(history: Path, cache: Path | None, find) -> list[dict[str, Any]]:
    """One frame's centres, read once per run: a live draw judges every frame so far each hour, so each frame's
    centres are kept beside the run's products (keyed by the frame's name, size and time, and CENTRES_VERSION)."""
    if cache is None:
        return find()
    stat = Path(history).stat()
    key = {"frame": Path(history).name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
           "version": CENTRES_VERSION}
    path = Path(cache) / (Path(history).name + ".json")
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
        if held.get("key") == key:
            return held["centres"]
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    centres = find()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps({"key": key, "centres": centres}) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return centres


def find_tracks(histories: Sequence[Path], start_seconds_of=None,
                vertical: Path | None = None, cache: Path | None = None) -> list[list[dict[str, Any]]]:
    """Every tropical-cyclone track in a run's frames (``start_seconds_of(path)`` gives each frame's lead in s;
    ``vertical`` is the zgrid source for frames that carry none, frame_terrain; ``cache`` keeps each frame's
    centres, _cached_centres)."""
    frames = []
    xyz: list = [None]
    for index, history in enumerate(histories):
        def find(history=history):
            fields = read_frame(Path(history), vertical=vertical)
            if xyz[0] is None or len(xyz[0]) != len(fields["lat"]):
                xyz[0] = _xyz(fields["lat"], fields["lon"])
            return frame_centres(fields["lat"], fields["lon"], fields["mslp_hpa"], fields["u10"], fields["v10"],
                                 fields["water"], xyz=xyz[0])
        lead = (start_seconds_of(history) / 3600.0) if start_seconds_of else float(index)
        frames.append((lead, _cached_centres(Path(history), cache, find)))
    return link_tracks(frames)


def names_a_track(fix: dict[str, Any]) -> bool:
    """Whether one fix meets the naming criteria (named_at): the finding floors with a margin, over tropical water."""
    return (fix["depression_hpa"] >= NAME_MIN_DEPRESSION_HPA
            and fix["cyclonic_tangential_ms"] >= NAME_MIN_TANGENTIAL_MS
            and bool(fix["over_water"]) and abs(fix["lat"]) <= TROPICAL_LATITUDE)


def named_at(track: Sequence[dict[str, Any]]) -> float | None:
    """The lead (h) at which a track is named: the last of the first ``NAME_FIXES`` fixes in a row that each meet
    names_a_track and span at least ``NAME_HOURS``; None while it is not. Once named it stays named (the later fixes
    need only the finding floors that keep the track followed)."""
    run: list[dict[str, Any]] = []
    for fix in track:
        if not names_a_track(fix):
            run = []
            continue
        run.append(fix)
        if len(run) >= NAME_FIXES and run[-1]["lead_hours"] - run[-NAME_FIXES]["lead_hours"] >= NAME_HOURS - 1e-6:
            return float(fix["lead_hours"])
    return None


def named_tracks(tracks: Sequence[Sequence[dict[str, Any]]]) -> list[tuple[list[dict[str, Any]], float]]:
    """The named tracks with the lead each was named at, in the order they were named (ties in track order): the
    numbering of the views ("tropical-cyclone", "tropical-cyclone-2", ...) is the same in every hour's draw, because a
    track found and named from the frames so far stays found and named when later frames come."""
    named = [(index, track, lead) for index, track in enumerate(tracks)
             if (lead := named_at(track)) is not None]
    named.sort(key=lambda item: (item[2], item[0]))
    return [(track, lead) for _, track, lead in named]


def frames_through(histories: Sequence[Path], stamp_of) -> list[Path]:
    """The run's frames up to the latest of ``histories``: the frames beside them (same folder, same name form) whose
    stamp (``stamp_of(path)``, sortable) is not after the latest one's. A live hour's draw names its own frame only,
    and naming needs the frames before it."""
    paths = [Path(p) for p in histories]
    if not paths:
        return []
    latest = max(stamp_of(p) for p in paths)
    found = set(paths)
    for path in paths:
        prefix = path.name.split(".", 1)[0]
        for other in path.parent.glob(f"{prefix}.*.nc"):
            try:
                if stamp_of(other) <= latest:
                    found.add(other)
            except (TypeError, ValueError):
                continue
    return sorted(found, key=stamp_of)


def track_window(track: Sequence[dict[str, Any]], *, margin_km: float = 700.0) -> str:
    """A ``region:`` window about a track and its strongest winds."""
    xyz = _xyz(np.array([f["lat"] for f in track]), np.array([f["lon"] for f in track]))
    mean = xyz.mean(axis=0)
    mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
    lat0 = math.degrees(math.asin(float(mean[2])))
    lon0 = math.degrees(math.atan2(float(mean[1]), float(mean[0])))
    reach = float(_distance_km(xyz, lat0, lon0).max()) if len(track) > 1 else 0.0
    half = reach + margin_km
    return f"region:{lat0:.3f},{lon0:.3f},{2.0 * half:.0f},{2.0 * half * 0.75:.0f}"


def label_spacing_km(track: Sequence[dict[str, Any]]) -> float:
    """How far apart (km) two fixes must be on the track's own view for their labels not to overlap: a label's width
    on that view's picture (track_window frames it)."""
    width_km = float(track_window(track).split(",")[2])
    return LABEL_WIDTH_PX * width_km / VIEW_PICTURE_WIDTH_PX


def track_labels(track: Sequence[dict[str, Any]], spacing_km: float) -> list[dict[str, Any]]:
    """One label per run of consecutive fixes within ``spacing_km`` of the run's first: its hours ("f000-f003"), the
    deepest pressure and the strongest wind among them, at the run's last fix. Labels never stand on one another."""
    labels: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []

    def close(run):
        first, last = run[0], run[-1]
        hours = f"f{int(round(first['lead_hours'])):03d}"
        if len(run) > 1:
            hours += f"-f{int(round(last['lead_hours'])):03d}"
        deepest = min(f["mslp_hpa"] for f in run)
        strongest = max(f["vmax10_kt"] for f in run)
        labels.append({"lat": last["lat"], "lon": last["lon"],
                       "text": f"{hours} {deepest:.0f} hPa {strongest:.0f} kt"})

    for fix in track:
        if run and _distance_km(_xyz(np.array(fix["lat"]), np.array(fix["lon"]))[None, :],
                                run[0]["lat"], run[0]["lon"])[0] > spacing_km:
            close(run)
            run = []
        run.append(fix)
    if run:
        close(run)
    return labels


def track_overlays(track: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The renderer's ``--overlays`` for one track: its line, a mark at each centre, labels that never overlap, the
    last wind radii."""
    colour = "#c01818"
    lines = [{"points": [(f["lat"], f["lon"]) for f in track], "color": colour, "width": 3}] if len(track) > 1 else []
    points = [{"lat": f["lat"], "lon": f["lon"], "color": colour, "radius_px": 7, "width_px": 3, "shape": "circle"}
              for f in track]
    labels = track_labels(track, label_spacing_km(track))
    last = track[-1]
    radii = [r for r in (last.get("wind_radii_km") or {}).values() if r]
    rings = [{"lat": last["lat"], "lon": last["lon"], "radii_km": sorted(radii), "color": colour, "width": 2}] \
        if radii else []
    out = {"lines": lines, "points": points, "labels": labels}
    if rings:
        out["rings"] = rings
    return out


def view_name(number: int) -> str:
    return "tropical-cyclone" if number == 1 else f"tropical-cyclone-{number}"


def write_tracks(tracks: Sequence[Sequence[dict[str, Any]]], out: Path, *, start: str,
                 candidates: Sequence[Sequence[dict[str, Any]]] = (),
                 named_leads: Sequence[float] | None = None) -> Path:
    """``tropical-cyclones.json``: every named track's series, strongest fix, class and view (``tracks``, in
    named_tracks order), and the tracks found but not named (``candidates``, no view)."""
    document = {"schema": SCHEMA, "simulation_start": start, "rules": {
        "tropical_latitude_deg": TROPICAL_LATITUDE, "min_depression_hpa": MIN_DEPRESSION_HPA,
        "closed_ring_km": list(RING_KM), "min_cyclonic_tangential_ms": MIN_TANGENTIAL_MS,
        "max_wind_radius_km": MAX_WIND_RADIUS_KM, "wind_radii_kt": list(WIND_RADII_KT),
        "name_fixes": NAME_FIXES, "name_hours": NAME_HOURS, "name_min_depression_hpa": NAME_MIN_DEPRESSION_HPA,
        "name_min_cyclonic_tangential_ms": NAME_MIN_TANGENTIAL_MS, "link_km": LINK_KM,
        "link_km_per_hour": LINK_KM_PER_HOUR, "track_gap_hours": TRACK_GAP_HOURS,
        "track_missed_frames": TRACK_MISSED_FRAMES},
        "tracks": [], "candidates": []}
    for number, track in enumerate(tracks, start=1):
        strongest = max(track, key=lambda f: f["vmax10_ms"])
        deepest = min(track, key=lambda f: f["mslp_hpa"])
        entry = {
            "id": f"tc-{number}", "view": view_name(number),
            "fixes": list(track), "minimum_mslp_hpa": deepest["mslp_hpa"], "maximum_wind_kt": strongest["vmax10_kt"],
            "class": classify(strongest["vmax10_kt"]), "window": track_window(track)}
        if named_leads is not None:
            entry["named_at_lead_hours"] = named_leads[number - 1]
        document["tracks"].append(entry)
    for track in candidates:
        document["candidates"].append({
            "fixes": list(track), "minimum_mslp_hpa": min(f["mslp_hpa"] for f in track),
            "maximum_wind_kt": max(f["vmax10_kt"] for f in track),
            "why_not_named": f"not {NAME_FIXES} fixes in a row over {NAME_HOURS:g} h with a depression of "
                             f"{NAME_MIN_DEPRESSION_HPA:g} hPa and a cyclonic wind of {NAME_MIN_TANGENTIAL_MS:g} m/s "
                             f"over tropical water"})
    out.parent.mkdir(parents=True, exist_ok=True)
    # Hours drawn side by side each write the file: the one written last stands whole, never a mix.
    temporary = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, out)
    return out
