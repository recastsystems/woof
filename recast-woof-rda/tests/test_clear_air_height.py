"""A clear-air report stands where some radar's beam goes. Coverage was tested at the level above each radar's own height
and the report written at the level above the median radar height: over Nevada (19 radars, 44 to 3,278 m, median 966 m)
6,850 of 219,265 reports of no echo, and 36% of those of the lowest level, stood where no beam goes."""
import numpy as np

from radar_volumes import silent, volume
from woof_rda.obs import build_cycle_obs as obs
from woof_rda.obs.nexrad_sites import NEXRAD_SITES
from woof_rda.obs.radar_3d_obs_builder import _HORIZON, R_EFF_M, GridSpec3D


def test_every_clear_air_report_is_inside_a_radars_beams():
    south, north, west, east = 33.5, 42.5, -123.0, -111.0
    grid = GridSpec3D(south=south, north=north, west=west, east=east)
    radars = {k: NEXRAD_SITES[k] for k in ("KBBX", "KDAX", "KHNX", "KRGX", "KESX", "KICX", "KLRX", "KMTX", "KVTX")}
    volumes = [obs._decoded_to_vol_result(volume(k, la, lo, alt, 100.0, silent), south, north, west, east, 3.0, 500.0, 0.0, 900.0, None)
               for k, (la, lo, alt) in radars.items()]
    ca = obs.assemble_window_from_volume_results(volumes, grid, 0.0, 900.0)["clear_air"]
    lat, lon, h = (np.asarray(ca[n], dtype=float) for n in ("latitude", "longitude", "height"))
    seen = np.zeros(len(lat), bool)
    for k, (la, lo, alt) in radars.items():
        for dy in (-2500.0, 0.0, 2500.0):                               # a box of 6 km is reached when a part of it is
            for dx in (-2500.0, 0.0, 2500.0):
                x = (lon - lo) * 111195.0 * np.cos(np.radians(0.5 * (lat + la))) + dx
                y = (lat - la) * 111195.0 + dy
                s = np.hypot(x, y)
                tilt = np.degrees(np.arctan2(h - alt - s * s / (2.0 * R_EFF_M), s))
                hill = _HORIZON[k][np.rint(np.degrees(np.arctan2(x, y))).astype(int) % 360, np.clip(np.rint(s / 5000.0).astype(int) - 1, 0, 45)]
                room = np.degrees(200.0 / np.maximum(s, 1000.0))          # the record of where a beam went has steps of 250 m
                seen |= (s < 185e3) & (tilt > 0.01 * hill - room) & (tilt > -0.1 - room) & (tilt < 20.1 + room)
    assert len(lat) > 10000
    # a few stand at the edge of a hill, which this round earth and these nine points of a box put a little elsewhere
    assert (~seen).mean() < 0.001, f"{(~seen).sum()} of {len(lat)} clear-air reports where no beam goes"
