"""Makes ``wsr88d_horizon.npz``: the highest ground angle on the way of every WSR-88D's beam. Not used at run time.

    python -m woof_rda.obs.make_wsr88d_horizon GMTED OUT.npz [WORKERS]

GMTED is the 30 arc-second ground of the USGS and the NGA (GMTED2010, public domain) in the WPS form, folder topo_gmted2010_30s.
The table is int16, hundredths of a degree, [site, degree of azimuth, 5 km of range to 230 km]: the angle under which the ground is
seen from the antenna along a beam bent over a 4/3 earth, the highest met up to that distance, averaged over the beam's width.

A cell of that ground is the mean of about 900 m, and a ridge stands higher than its cell. Three tenths of the height range among
the nine cells around a point is added, beyond 5 km from the radar (nearer it would lift the edge of the hill the radar stands
on). With it the share of the ring from 10 to 230 km that hills hide agrees with ground of 120 m resolution at 20 radars to
2.7, 0.9 and 1.2 points (rms, at 0.5, 0.9 and 1.3 degrees; without it 7.7, 3.6 and 2.7). Finer public tiles were tried before
and hold false points: 1,271 m near Oklahoma City where the ground is 330, 1,072 m in the sea off Portland, Maine.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from .nexrad_sites import NEXRAD_SITES

R = 6371000.0
RP = 4.0 / 3.0 * R
S = np.arange(1, 921) * 250.0                                        # metres along the ground, to 230 km
RIDGE = 0.3
RIDGE_FROM_M = 5000.0


class Ground:
    """The ground within 231 km of a place."""

    def __init__(self, folder, lat, lon):
        from scipy.ndimage import maximum_filter, minimum_filter
        d = math.degrees(231e3 / R)
        c, n = math.cos(math.radians(abs(lat) + d)), 1200
        i0, i1 = int(((lon - d / c) % 360.0) * 120) - 3, int(((lon + d / c) % 360.0) * 120) + 4
        j0, j1 = int((lat - d + 90.0) * 120) - 3, int((lat + d + 90.0) * 120) + 4
        z = np.zeros((j1 - j0, i1 - i0), np.float32)
        for ty in range(j0 // n, (j1 - 1) // n + 1):
            for tx in range(i0 // n, (i1 - 1) // n + 1):
                f = Path(folder) / f"{tx * n + 1:05d}-{(tx + 1) * n:05d}.{ty * n + 1:05d}-{(ty + 1) * n:05d}"
                a = np.fromfile(f, ">i2").reshape(n + 6, n + 6)[3:-3, 3:-3]
                y0, y1, x0, x1 = max(j0, ty * n), min(j1, (ty + 1) * n), max(i0, tx * n), min(i1, (tx + 1) * n)
                z[y0 - j0:y1 - j0, x0 - i0:x1 - i0] = a[y0 - ty * n:y1 - ty * n, x0 - tx * n:x1 - tx * n]
        self.z, self.ridge, self.i0, self.j0 = np.maximum(z, 0.0), RIDGE * (maximum_filter(z, 3) - minimum_filter(z, 3)), i0, j0

    def __call__(self, lat, lon):
        y, x = (lat + 90.0) * 120.0 - 0.5 - self.j0, (lon % 360.0) * 120.0 - 0.5 - self.i0
        i, j = np.clip(y.astype(int), 0, self.z.shape[0] - 2), np.clip(x.astype(int), 0, self.z.shape[1] - 2)
        a, b = y - i, x - j
        at = lambda g: (g[i, j] * (1 - a) + g[i + 1, j] * a) * (1 - b) + (g[i, j + 1] * (1 - a) + g[i + 1, j + 1] * a) * b
        return at(self.z) + at(self.ridge) * (S > RIDGE_FROM_M)


def skyline(ground, lat, lon, antenna):
    """Highest ground angle (degrees) met up to each distance S, for 3,000 azimuths 0.12 degree apart."""
    az, a, l1 = np.radians(np.arange(3000) * 0.12)[:, None], S[None] / R, math.radians(lat)
    la = np.arcsin(math.sin(l1) * np.cos(a) + math.cos(l1) * np.sin(a) * np.cos(az))
    lo = math.radians(lon) + np.arctan2(np.sin(az) * np.sin(a) * math.cos(l1), np.cos(a) - math.sin(l1) * np.sin(la))
    h, f = ground(np.degrees(la), np.degrees(lo)), S[None] / RP
    t = np.degrees(np.arctan2((RP + h) * np.cos(f) - (RP + antenna), (RP + h) * np.sin(f)))
    t[:, S < 750.0] = -90.0
    return np.maximum.accumulate(t, 1).astype(np.float32)


def row(ground, lat, lon, antenna):
    off = np.arange(-5, 6)
    w = np.exp(-0.5 * (off * 0.12 / (0.925 / (4.0 * math.sqrt(math.log(2.0))))) ** 2)
    w /= w.sum()
    top = np.maximum(skyline(ground, lat, lon, antenna)[:, 19::20], -9.9)
    i = np.rint(np.arange(360) / 0.12).astype(int)
    return np.rint(100.0 * sum(x * top[(i + o) % 3000] for o, x in zip(off, w))).astype(np.int16)


def one(job):
    folder, site = job
    return row(Ground(folder, *NEXRAD_SITES[site][:2]), *NEXRAD_SITES[site])


def main(folder, out, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    sites = sorted(NEXRAD_SITES)
    with ProcessPoolExecutor(int(workers)) as ex:
        rows = list(ex.map(one, [(folder, s) for s in sites]))
    np.savez_compressed(out, sites=np.array(sites), hundredths=np.stack(rows))


if __name__ == "__main__":
    main(*sys.argv[1:4])
