"""Where a radar gate stands, which gates no radar sees, and the lowest scans."""
from __future__ import annotations

import math

import numpy as np
import pytest

from radar_volumes import silent, volume
from woof_rda.obs import build_cycle_obs as C
from woof_rda.obs import radar_3d_obs_builder as B

T0 = 1787245200.0
BOX = dict(south=33.5, north=36.5, west=-99.0, east=-95.0)
GRID = B.GridSpec3D(**BOX)


def read(dec):
    return C._decoded_to_vol_result(dec, BOX["south"], BOX["north"], BOX["west"], BOX["east"], 3.0, 500.0, T0, T0 + 900.0, None)


def window(*vols):
    return C.assemble_window_from_volume_results([read(v) for v in vols], GRID, T0, T0 + 900.0)


def vincenty(lat, lon, az, s):
    """The point ``s`` metres along the geodesic of WGS84 (Vincenty 1975, direct solution)."""
    a, f = 6378137.0, 1.0 / 298.257223563
    b = a * (1.0 - f)
    u1, a1 = math.atan((1.0 - f) * math.tan(math.radians(lat))), math.radians(az)
    s1 = math.atan2(math.tan(u1), math.cos(a1))
    sa = math.cos(u1) * math.sin(a1)
    c2 = 1.0 - sa * sa
    uu = c2 * (a * a - b * b) / (b * b)
    big_a = 1.0 + uu / 16384.0 * (4096.0 + uu * (-768.0 + uu * (320.0 - 175.0 * uu)))
    big_b = uu / 1024.0 * (256.0 + uu * (-128.0 + uu * (74.0 - 47.0 * uu)))
    sig = s / (b * big_a)
    for _ in range(50):
        m = math.cos(2.0 * s1 + sig)
        d = big_b * math.sin(sig) * (m + big_b / 4.0 * (math.cos(sig) * (2.0 * m * m - 1.0) - big_b / 6.0 * m * (4.0 * math.sin(sig) ** 2 - 3.0) * (4.0 * m * m - 3.0)))
        sig = s / (b * big_a) + d
    m = math.cos(2.0 * s1 + sig)
    la = math.atan2(math.sin(u1) * math.cos(sig) + math.cos(u1) * math.sin(sig) * math.cos(a1),
                    (1.0 - f) * math.hypot(sa, math.sin(u1) * math.sin(sig) - math.cos(u1) * math.cos(sig) * math.cos(a1)))
    lam = math.atan2(math.sin(sig) * math.sin(a1), math.cos(u1) * math.cos(sig) - math.sin(u1) * math.sin(sig) * math.cos(a1))
    c = f / 16.0 * c2 * (4.0 + f * (4.0 - 3.0 * c2))
    dl = lam - (1.0 - c) * f * sa * (sig + c * math.sin(sig) * (m + c * math.cos(sig) * (2.0 * m * m - 1.0)))
    return math.degrees(la), lon + math.degrees(dl)


@pytest.mark.parametrize("lat", [25.6, 42.0, 48.0])
def test_a_gate_stands_where_the_flattened_earth_has_it(lat):
    az, r = np.arange(0.0, 360.0, 15.0), np.array([50e3, 150e3, 230e3])
    la, lo, _h, s, _el = B.beam_geometry_43earth(lat, -90.0, 100.0, az, np.full(az.size, 0.5), r)
    for i in range(az.size):
        for j in range(r.size):
            y, x = vincenty(lat, -90.0, az[i], float(s[i, j]))
            off = math.hypot((la[i, j] - y) * 111200.0, (lo[i, j] - x) * 111200.0 * math.cos(math.radians(y)))
            assert off < 15.0, (az[i], r[j], off)                       # on a round earth 890 m


def rain(value):
    return lambda el, r: {"REF": np.full((360, r.size), value), "RHO": np.full((360, r.size), 0.99)}


def test_the_lowest_scan_of_a_radar_that_looks_below_a_quarter_degree_is_read():
    dec = volume("KXXX", 35.0, -97.0, 300.0, T0 + 60.0, rain(30.0), tilts=(-0.2, 0.2, 0.9))
    z = read(dec)["z"]
    s = np.hypot((z["latitude"] - 35.0) * 111.2, (z["longitude"] + 97.0) * 91.1)
    ring = (s > 95.0) & (s < 105.0)
    assert z["height"][ring].min() < 700.0                           # the 0.9 degree beam is 2.4 km up there, the 0.2 degree one 1.2


@pytest.fixture
def ridge(monkeypatch):
    """A ridge of 1.1 degrees 50 km east of the radar, 60 degrees wide, and flat land all round."""
    hill = np.full((360, 46), -90, np.int16)
    hill[60:120, 9:] = 110
    monkeypatch.setattr(B, "_HORIZON", {"KXXX": hill})


def polar(d):
    x, y = (np.asarray(d["longitude"], float) + 97.0) * 91.1, (np.asarray(d["latitude"], float) - 35.0) * 111.2
    return np.hypot(x, y), np.degrees(np.arctan2(x, y)) % 360.0


def test_no_report_of_any_kind_from_behind_a_ridge(ridge):
    clear = window(volume("KXXX", 35.0, -97.0, 300.0, T0 + 60.0, silent))["clear_air"]
    s, az = polar(clear)
    h = np.asarray(clear["height"], float) - 300.0
    line = s * 1000.0 * math.tan(math.radians(1.1)) + (s * 1000.0) ** 2 / (2.0 * B.R_EFF_M)      # what the ridge hides is under this
    east, other = (az > 66.0) & (az < 114.0) & (s > 60.0) & (s < 170.0), (az > 180.0) & (s > 60.0) & (s < 170.0)
    assert (east & (h > line)).sum() > 500
    assert (east & (h < line - 330.0)).sum() == 0                      # the line falls by 200 m across a box, half a height step is 125
    assert (other & (h < line - 330.0)).sum() > 200
    z = read(volume("KXXX", 35.0, -97.0, 300.0, T0 + 60.0, rain(30.0), tilts=(0.5, 0.9)))["z"]
    s, az = polar(z)
    assert ((az > 66.0) & (az < 114.0) & (s > 58.0)).sum() == 0 and ((az > 180.0) & (s > 58.0)).sum() > 1000


def test_no_echo_is_not_written_between_two_high_tilts_or_where_no_part_of_a_scan_looked():
    clear = window(volume("KXXX", 35.0, -97.0, 300.0, T0 + 60.0, silent, tilts=(0.5, 0.9, 10.0)))["clear_air"]
    s, _az = polar(clear)
    el = np.degrees(np.arctan2(np.asarray(clear["height"], float) - 300.0 - (s * 1000.0) ** 2 / (2.0 * B.R_EFF_M), s * 1000.0))
    assert len(el) > 1000 and ((el > 2.2) & (el < 7.5)).sum() == 0


def hidden_share(site, tilt):
    B.hill_angle(site, np.zeros(1), np.ones(1))
    ring = np.arange(1, 47) * 5.0
    ring = np.where(ring >= 10.0, ring, 0.0)
    return float(((B._HORIZON[site] > 100.0 * tilt).mean(0) * ring).sum() / ring.sum())


def test_the_table_of_hills_knows_the_mountains_and_has_no_false_ones():
    from woof_rda.obs.nexrad_sites import NEXRAD_SITES
    B.hill_angle("KTLX", np.zeros(1), np.ones(1))
    assert set(NEXRAD_SITES) == set(B._HORIZON)
    assert hidden_share("KCXX", 0.5) > 0.4 and hidden_share("KSOX", 0.5) > 0.3 and hidden_share("KEMX", 0.5) > 0.2
    # finer public ground holds points of 1,271 m near Oklahoma City, 2,267 near Tulsa, 1,072 in the sea off Portland, Maine
    for site in ("KTLX", "KINX", "KLCH", "KDLH", "KMPX", "KOHX", "KDMX", "KTBW", "KDDC"):
        assert hidden_share(site, 0.5) < 0.005, site
