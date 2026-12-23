"""A clear-air report stands where some radar's beam goes. Coverage was tested at the level above each radar's own height
and the report written at the level above the median radar height: over Nevada (19 radars, 44 to 3,278 m, median 966 m)
6,850 of 219,265 reports of no echo, and 36% of those of the lowest level, stood where no beam goes."""
import math

import numpy as np

from woof_rda.obs import build_cycle_obs as obs
from woof_rda.obs.nexrad_sites import NEXRAD_SITES
from woof_rda.obs.radar_3d_obs_builder import GridSpec3D

VR = ("latitude", "longitude", "height", "stationElevation", "beamAzimuthAngle", "beamTiltAngle", "sinTilt",
      "cosAzimuthCosTilt", "sinAzimuthCosTilt", "dateTime", "stationIdentification", "radialVelocity", "error")


def test_every_clear_air_report_is_inside_a_radars_beams():
    south, north, west, east = 33.5, 42.5, -123.0, -111.0
    grid = GridSpec3D(south=south, north=north, west=west, east=east)
    radars = {k: NEXRAD_SITES[k] for k in ("KBBX", "KDAX", "KHNX", "KRGX", "KESX", "KICX", "KLRX", "KMTX", "KVTX")}
    volumes = [
        {"icao": k, "lat": la, "lon": lo, "alt_m": alt, "min_el": 0.48, "max_el": 19.5, "vr": {x: np.zeros(0) for x in VR},
         "z": {n: np.array([v]) for n, v in dict(latitude=south + 0.01, longitude=west + 0.01, height=500.0,
                                                 dateTime=100.0, reflectivity=20.0).items()}}
        for k, (la, lo, alt) in radars.items()
    ]
    out = obs.assemble_window_from_volume_results(volumes, grid, 0.0, 900.0)
    ca = out["clear_air"]
    k = np.asarray(ca["isClearAir"]) > 0
    lat, lon, h = (np.asarray(ca[n], dtype=float)[k] for n in ("latitude", "longitude", "height"))
    seen = np.zeros(len(lat), bool)
    for la, lo, alt in radars.values():
        s = np.hypot((lon - lo) * 111195.0 * math.cos(math.radians(38.0)), (lat - la) * 111195.0)
        up = alt + s * s / (2.0 * 6371.0e3 * 4.0 / 3.0)
        # the tilts run from 0.48 to 19.5 degrees; half a beam (0.46) below and above
        seen |= (s < 180.5e3) & (h > up + s * math.tan(math.radians(0.02)) - 5.0) & (h < up + s * math.tan(math.radians(20.0)) + 5.0)
    assert len(lat) > 10000
    assert (~seen).sum() == 0, f"{(~seen).sum()} of {len(lat)} clear-air reports where no beam goes"
