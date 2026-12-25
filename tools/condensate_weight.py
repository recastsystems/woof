"""Does a source's published pressure hold the weight of the cloud and rain it publishes?

A start needs the answer (``woof.ingest.source_cloud.CONDENSATE_IN_PRESSURE``): weighing the condensate twice, or not
at all, is hundreds of pascals under heavy rain.  Published heights are not used: they need not belong to the pressures.

  hrrr WRFNAT.grib2          a native-level file of HRRR or RAP: p(k) = a + b*mu + V(k) + s*C(k), mu the column's dry air,
                             V and C the vapour and condensate above level k; a, b from clear columns, s from cloudy ones
  gfs ATMF.nc [PGRB2.grib2]  the model-level history of GFS: is a layer's mass short of the coordinate's share by its
                             condensate, and is the published surface pressure (0.25 degree file) the history file's

s near 1: the pressure holds the condensate.  Needs eccodes (and netCDF4 for ``gfs``).
"""
import sys

import numpy as np


def fields(path, wanted):
    import eccodes as e
    with open(path, "rb") as f:
        while (h := e.codes_grib_new_from_file(f)) is not None:
            name, kind = e.codes_get(h, "shortName"), e.codes_get(h, "typeOfLevel")
            if wanted(name, kind):
                yield name, e.codes_get(h, "level"), e.codes_get(h, "Ni"), e.codes_get_values(h)
            e.codes_release(h)


def hrrr(path):
    masses = {"clwmr", "rwmr", "snmr", "grle", "icmr", "cimixr"}
    got = {}
    for name, level, _ni, values in fields(path, lambda n, k: k == "hybrid" and n in masses | {"pres", "q"}):
        got.setdefault(name, {})[level] = values
    levels = sorted(got["pres"])
    stack = lambda name: np.stack([got[name][k] for k in levels]).astype("f8")
    p, q = stack("pres"), stack("q")
    r, c = q / (1 - q), sum(stack(n) for n in got if n in masses) / (1 - q)
    dry = (p[:-1] - p[1:]) / (1 + .5 * (r[1:] + r[:-1]))

    def above(a):
        return np.vstack([np.cumsum((.5 * (a[1:] + a[:-1]) * dry)[::-1], 0)[::-1], 0 * p[:1]])

    vapour, cloud = above(r), above(c)
    clear, cloudy, rest = cloud[0] < .05, cloud[0] > 20, p - vapour
    x, y = [], []
    for k in range(5, 30):
        slope, base = np.polyfit(rest[0][clear], rest[k][clear], 1)
        x.append((cloud[k] - slope * cloud[0])[cloudy])
        y.append((rest[k] - base - slope * rest[0])[cloudy])
    x, y = np.array(x), np.array(y)
    print(f"{cloudy.sum()} columns with more than 20 Pa of condensate, largest {cloud[0].max():.0f} Pa: the pressure holds "
          f"{(x * y).sum() / (x * x).sum():.3f} of it; misfit with none {np.sqrt((y ** 2).mean()):.2f} Pa, "
          f"with all {np.sqrt(((y - x) ** 2).mean()):.2f} Pa")


def gfs(path, published=None):
    import netCDF4
    d = netCDF4.Dataset(path)
    layer = lambda name, k: np.asarray(d[name][0, k], "f8")
    ak, bk, ps = np.asarray(d.ak, "f8"), np.asarray(d.bk, "f8"), np.asarray(d["pressfc"][0], "f8")
    held = lambda k: sum(layer(s, k) for s in ("clwmr", "icmr", "rwmr", "snmr", "grle"))
    levels = range(len(ak) - 1)
    weight = sum(layer("dpres", k) * held(k) / (1 - held(k)) for k in levels)
    # The surface pressure of the history leaves the column's condensate out too, which stretches every layer's share.
    column = weight / (ps - ak[0])
    for k in levels[60::8]:
        c = held(k)
        m = c > 2e-4
        short = layer("dpres", k) / ((ak[k + 1] - ak[k]) + (bk[k + 1] - bk[k]) * ps) - 1
        slope = np.linalg.lstsq(np.stack([c[m], column[m], np.ones(m.sum())], 1), short[m], rcond=None)[0][0]
        print(f"level {k}: layer mass against the layer's condensate, slope {slope:.3f} ({m.sum()} cells; -1: the pressure "
              "leaves it out)")
    if published is None:
        return
    (_n, _l, ni, values), = fields(published, lambda n, k: (n, k) == ("sp", "surface"))
    lat, high = np.asarray(d["grid_yt"][:]), np.asarray(d["hgtsfc"][0])
    order = np.argsort(lat)
    lat, nj, nx = lat[order], len(values) // ni, ps.shape[1]
    la = np.linspace(90, -90, nj)[40:-40]
    j = np.clip(np.searchsorted(lat, la) - 1, 0, len(lat) - 2)
    y = ((la - lat[j]) / (lat[j + 1] - lat[j]))[:, None]
    x = np.arange(ni) * nx / ni
    i = np.floor(x).astype(int)
    x, i1, i = x - i, (i + 1) % nx, i % nx

    def at(field):
        f = field[order]
        return (1 - y) * ((1 - x) * f[j][:, i] + x * f[j][:, i1]) + y * ((1 - x) * f[j + 1][:, i] + x * f[j + 1][:, i1])

    more, w, sea = values.reshape(nj, ni)[40:-40] - at(ps), at(weight), abs(at(high)) < .01
    more -= more[sea & (w < .05)].mean()
    m = sea & (w > 5)
    print(f"published less history surface pressure over sea, against the condensate's weight: slope "
          f"{(more * w)[m].sum() / (w ** 2)[m].sum():.3f} ({m.sum()} points; 1: the published one holds it, 0: neither does)")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("hrrr", "gfs"):
        sys.exit(__doc__)
    {"hrrr": hrrr, "gfs": gfs}[sys.argv[1]](*sys.argv[2:])
