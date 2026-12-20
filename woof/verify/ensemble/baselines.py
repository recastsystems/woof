"""Baselines beside the ensemble, read from NOAA's public buckets by .idx byte ranges onto the lattice.

Rows (BASE.json ``baselines[]``):

- ``{"id": "HRRR", "kind": "hrrr", "cycle": "2026-10-20T06"}``: HRRR as a deterministic run (and, in the event
  scores, as 0/1 neighbourhood probabilities: a one-member ensemble).
- ``{"id": "RRFS", "kind": "rrfs", "cycle": ...}``: RRFS deterministic (noaa-rrfs-ops-pds, 3 km CONUS).
- ``{"id": "REFS", "kind": "refs-recipe", "cycle": ...}``: REFS built from its public members by the SCN 26-48
  recipe: current and 6 h old RRFS deterministic, current and 6 h old RRFS ensemble members m001-m005 (rrfsens.*,
  posted from 2026-09-09 12Z), current and 6 h old HRRR: 14 members.
- ``{"id": "HREF-HRRR", "kind": "href-hrrr", "cycle": ...}``: the part of HREF v3 that is still archived: current and
  6 h old HRRR (HiResW ARW and FV3 have no public archive; the NAM nest is on noaa-nam-pds until its retirement but
  its grid has no row here yet).

Each member is aligned by valid time: the product's lead L reads the source's lead L + (init - cycle).
HRRR and RRFS share the 3 km Lambert grid below (RRFS's CONUS grid is HRRR's, octet for octet).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np

from . import grib

LAMBERT_3KM = "lambert:1799:1059:21.138123:-122.719528:-97.5:38.5:38.5:3000:3000"
CONE = np.sin(np.radians(38.5))
LOV = -97.5


def _url(source, cycle: datetime, lead: int, member=None):
    if source == "hrrr":
        return f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.wrfsfcf{lead:02d}.grib2"
    if source == "rrfs":
        return (f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{cycle:%Y%m%d}/{cycle:%H}/"
                f"rrfs.t{cycle:%H}z.2dfld.3km.f{lead:03d}.conus.grib2")
    if source == "rrfsens":
        m = f"m{member:03d}"
        return (f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfsens.{cycle:%Y%m%d}/{cycle:%H}/{m}/"
                f"rrfs.t{cycle:%H}z.{m}.2dfldnomads.3km.f{lead:03d}.conus.grib2")
    raise ValueError(source)


def patterns(lead: int, upper=(850, 500, 250, 200)):
    p = {"t2": ":TMP:2 m above ground:", "td2": ":DPT:2 m above ground:", "u10": ":UGRD:10 m above ground:",
         "v10": ":VGRD:10 m above ground:", "gust": ":GUST:surface:", "refc": ":REFC:entire atmosphere",
         "ltg3": ":LTNG:entire atmosphere:", "psfc": ":PRES:surface:"}
    if lead >= 1:
        p["rain1h"] = [":APCP:surface:", f":{lead - 1}-{lead} hour acc"]
    for hpa in upper:
        p[f"t{hpa}"] = f":TMP:{hpa} mb:"
        p[f"u{hpa}"] = f":UGRD:{hpa} mb:"
        p[f"v{hpa}"] = f":VGRD:{hpa} mb:"
    return p


def expand(row, init: datetime):
    """[(member id, source, cycle, ensemble member number or None)] for one baseline row."""
    c = datetime.strptime(row["cycle"], "%Y-%m-%dT%H").replace(tzinfo=init.tzinfo)
    old = c - timedelta(hours=6)
    kind = row["kind"]
    bid = row["id"]
    if kind in ("hrrr", "rrfs"):
        return [(bid, kind, c, None)]
    if kind == "refs-recipe":
        out = [(f"{bid}:rrfs", "rrfs", c, None), (f"{bid}:rrfs-6h", "rrfs", old, None)]
        out += [(f"{bid}:m{m:03d}", "rrfsens", c, m) for m in range(1, 6)]
        out += [(f"{bid}:m{m:03d}-6h", "rrfsens", old, m) for m in range(1, 6)]
        out += [(f"{bid}:hrrr", "hrrr", c, None), (f"{bid}:hrrr-6h", "hrrr", old, None)]
        return out
    if kind == "href-hrrr":
        return [(f"{bid}:hrrr", "hrrr", c, None), (f"{bid}:hrrr-6h", "hrrr", old, None)]
    raise ValueError(f"baseline kind {kind}")


def fetch_member(lattice, source, cycle, member, valids, stations_upper, threads=8, want_psfc=False):
    """Surface cubes {var: [nlead, ny, nx]} and upper values {(var, lead_index, station): value} on the lattice."""
    idx = lattice.index_map("lambert3km", LAMBERT_3KM)
    ok = idx >= 0
    safe = np.clip(idx, 0, None)
    alpha = np.radians(CONE * ((lattice.lon.ravel() - LOV + 180.0) % 360.0 - 180.0))
    ca, sa = np.cos(alpha), np.sin(alpha)
    nl, plane = len(valids), lattice.ny * lattice.nx
    cubes = {}
    upper = {}
    found = [0] * nl

    def one(n):
        lead = int(round((valids[n] - cycle).total_seconds() / 3600.0))
        if lead < 0:
            return n, {}
        # Upper levels only at sounding hours with a sounding site on the lattice; the rest is surface only.
        upper = (850, 500, 250, 200) if stations_upper and valids[n].hour in (0, 12) else ()
        pats = patterns(lead, upper)
        if not want_psfc:
            pats.pop("psfc", None)
        msgs = grib.fetch(_url(source, cycle, lead, member), pats)
        vals = {}
        names = list(msgs)
        for name, (v, meta) in zip(names, grib.decode_many([msgs[n] for n in names]) if names else []):
            if (int(meta["nx"]), int(meta["ny"])) != (1799, 1059):
                raise RuntimeError(f"{source} {name}: grid {meta['nx']}x{meta['ny']} is not the 3 km CONUS grid")
            v = np.where(ok, v[safe], np.nan)
            v[np.abs(v) > 1e19] = np.nan
            vals[name] = v
        return n, vals

    with ThreadPoolExecutor(threads) as pool:
        for n, vals in pool.map(one, range(nl)):
            if vals:
                found[n] = 1
            if "u10" in vals and "v10" in vals:
                vals["ws10"] = np.hypot(vals["u10"], vals["v10"])
                vals["u10"], vals["v10"] = ca * vals["u10"] + sa * vals["v10"], -sa * vals["u10"] + ca * vals["v10"]
            for hpa in (850, 500, 250, 200):
                u, v = vals.get(f"u{hpa}"), vals.get(f"v{hpa}")
                if u is not None and v is not None:
                    vals[f"ws{hpa}"] = np.hypot(u, v)
                    vals[f"u{hpa}"], vals[f"v{hpa}"] = ca * u + sa * v, -sa * u + ca * v
            for name, v in vals.items():
                if name[0] in "tuvw" and name[-3:].isdigit() and name not in ("t2", "td2"):
                    for sid, (j, i) in stations_upper.items():
                        upper[(name, n, sid)] = float(v[j * lattice.nx + i])
                    continue
                cube = cubes.setdefault(name, np.full((nl, plane), np.nan, np.float32))
                cube[n] = v
    return {k: c.reshape(nl, lattice.ny, lattice.nx) for k, c in cubes.items()}, upper, sum(found)
