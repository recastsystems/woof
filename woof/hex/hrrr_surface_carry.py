"""HRRR's live land surface onto an hrrrv5 start: green-vegetation cover, canopy water and snow depth.

A second source row, ``rrfs`` (word ``--hrrr-surface rrfs``, CLI ``--source rrfs``), takes the whole land state from NOAA's
RRFS instead (nine-level soil, skin temperature, snow, canopy water, cover): see THE LAND FROM RRFS below.

WHAT IT CHANGES, STATED PLAINLY.  An HRRR start already carries HRRR's nine RUC soil nodes, skin temperature and snow
water (``hrrr_intermediate.py``).  It did NOT carry three land fields, and the start held stand-ins instead:

* ``vegfra`` (green-vegetation cover, percent): the init interpolates the static's MONTHLY table (``greenfrac``) to the
  date.  HRRR's own cover is the live satellite one (VEG in ``wrfsfc``).  The RUC land model reads ``vegfra`` straight
  from the start for the whole run (transpiration scales with vegfra/100, bare-soil evaporation with 1 - vegfra/100)
  and nothing re-derives it while ``config_gvf_update = false`` (the hrrrv5 namelist sets it so).
* ``canwat`` (canopy water, kg m-2): zero in every start.  HRRR's: CNWAT.
* ``snowh`` (snow depth, m): the snow water over HRRR's density at the four points round the cell (``snow_depth``; before it,
  at a fixed 200 kg m-3).  HRRR's: SNOD, carried with
  HRRR's snow water (WEASD) from the same point as one pair, the depth held inside RUC's density range (SNOW AS ONE PAIR).

THE WINTER BREAKAGE (land-start, 21 Nov 2026): on 16 January 2024 12Z (gdaq, 3 km over snow-covered Iowa, no RRFS land)
the start held HRRR's snow water at 200 kg m-3, about half HRRR's depth (0.16 m against 0.30 m in the zone; HRRR's snow
there is about 100 kg m-3).  The 2 m temperature was right at hour 0 (-0.37 K at 88 ASOS) and +2.2 K one hour later, while
HRRR from the same hour stayed at -0.9 K.  With RRFS's land the same run stayed with HRRR (-0.8 K at +1 h).

THE SPRING BREAKAGE (18 Nov 2026): on 5 March 2022 a forecast from an HRRR start drifted
+0.3 to +1.8 K too moist at 2 m by +8 h (about 1,080 METAR a lead) where HRRR from the same start stayed within 0.3 K;
the drift was +2.4 K over deciduous forest and +0.5 K over grassland, worst at sunset.  The monthly table put 21.9 %
green cover on that domain where HRRR's live field had 12.6 %: bare March trees transpiring.

HOW.  Python orders the work; every GRIB2 byte is decoded by the engine's own Rust tools (``grib2_inventory`` and
``grib2_dump`` in woof's libexec bridges), never by a Python decoder.  The three records come from NOAA's public HRRR
bucket by byte range from the file's ``.idx`` (one request per record, a generic client name), unless a local
``wrfsfc`` file is given.  Each land cell of the start inside HRRR's grid takes the value of the NEAREST HRRR land point
(HRRR's Lambert grid, sphere of radius 6,371,229 m, the projection read from the file's own grid template) when that point
is within ``max_km`` (default 6 km); a cell wider than 1.5 HRRR spacings (a variable mesh's outer rings) takes the mean of
HRRR's land points across its own width instead; cells outside HRRR's grid, water and ice are left exactly as they were.
Where a route re-reads the monthly table (the plain v8.4.2 greenness alarm every 24 h; hrrrv5 only under
``config_gvf_update = true``), the two months the date is interpolated between take the carried cover too, so a re-read
keeps it; the other ten months, and so ``shdmin`` / ``shdmax``, stay the table's.  Values are
bounded to their physical ranges (cover 0-100 %, canopy water >= 0, depth >= 0; depth is set to 0 where the start holds no
snow water).  A receipt (``<init>.surface-carry.json``) records the means before and after, by land class, and how many
cells end below ``shdmin``.

One word goes back: ``--hrrr-surface table`` (the monthly table, zero canopy water, the depth the start has).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from .errors import MpasPortError
from .netcdf_lock import NETCDF
from .snow_depth import ENV as DEPTH_ENV, choice, mpas_depth

RECORDS = {  # name in the .idx -> (discipline, category, parameter), the start's variable, bounds
    "VEG": ((2, 0, 4), "vegfra", (0.0, 100.0)),
    "CNWAT": ((2, 0, 13), "canwat", (0.0, None)),
    # Water before depth, from the same HRRR point: one pair (land-start, 21 Nov 2026; see SNOW AS ONE PAIR below).
    "WEASD": ((0, 1, 13), "snow", (0.0, None)),
    "SNOD": ((0, 1, 11), "snowh", (0.0, None)),
}
# SNOW AS ONE PAIR (land-start, 21 Nov 2026).  THE BREAKAGE: the depth carried alone met the snow water the init had made
# on another stencil (the intermediate's bilinear water against HRRR's nearest depth).  At snow edges the pair read up to
# 1.8e10 kg m-3 on 2,736 gdaq cells (16 Jan 2024 12Z) and RUC's first step, which divides water by depth (L854), took its
# native fatal branch in the saturation lookup.  So a row that carries snow carries the water and the depth together, and
# the depth is then held inside the density range RUC itself keeps (58.8 to 500 kg m-3, module_sf_ruclsm L1554); no water,
# no depth.  The RRFS row is left as RRFS published it: its pair is one model state that RUC cycled.
SNOW_DENSITY_KG_M3 = (58.8, 500.0)
SNOW_PAIR_BOUNDED = ("hrrr",)
LAND = (2, 0, 0)
BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
CLIENT = "woof hex surface-carry (public data client)"
R_EARTH = 6371229.0
#: The sphere each source's cells were laid out on. HRRR's GRIB2 header says 6,371,229 m, but HRRR is WRF, whose map
#: projections use 6,370,000 m: on that sphere cell (899, 529) falls on the domain's centre, 38.5 N 97.5 W, and on the
#: header's it falls 0.6 km away (1.2 km at the north-east corner). RRFS is laid out on its header's sphere.
SPHERE_M = {"hrrr": 6370000.0, "rrfs": R_EARTH}

# THE LAND FROM RRFS (``--source rrfs``; word ``--hrrr-surface rrfs`` on the start doors).  NOAA's RRFS runs the same RUC
# land model our hrrrv5 suite runs (RUC 8c9f1a8, RRFS's soil hydraulics), so its soil was cycled under our physics.
# HRRR's analysed soil was cycled under HRRR v4's older RUC (WRF 3.9 SOILPROP: diffusivity and conductivity on the water
# above the residual over dqm), and started from it our RUC refills the top node from below and keeps bare soil
# evaporating (5 March 2022: latent heat +21 to +45 W m-2, 2 m dewpoint +0.7 K by +6 h against HRRR; SURFACE-DRIFT,
# 18 Nov 2026).  This row takes the whole land state from RRFS's 3 km CONUS surface file (``2dfld``, on HRRR's own
# Lambert grid): soil moisture and soil temperature at the nine RUC depths, level for level, skin temperature, snow
# water, snow depth (and the snow flag from it), canopy water and green cover.  The atmosphere stays the start's (HRRR).
# The nine depths must equal the start's ``zs`` or the carry refuses: a level carried into a slot of another depth would
# put 30 cm water into a 25 cm layer silently.
RRFS_BUCKET = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
RRFS_DEPTHS_M = (0.0, 0.01, 0.04, 0.1, 0.3, 0.6, 1.0, 1.6, 3.0)
#: Hours RRFS's 3-hourly 3 km files post after their run's hour (17 Nov 2026: 62 to 122 minutes), for the door's
#: choice of the newest run a user held at the start.
RRFS_LATENCY_H = 2


def _depth(m: float) -> str:
    return f"{m:g}-{m:g} m below ground"


#: One spec per source: (.idx name, .idx level, decoded key, start variable, soil level index or None, bounds).
#: The decoded key is (discipline, category, parameter) for a surface record and adds the depth in metres for a soil one.
SPECS = {
    "hrrr": tuple((name, "surface", code, var, None, bounds) for name, (code, var, bounds) in RECORDS.items()),
    "rrfs": (
        ("VEG", "surface", (2, 0, 4), "vegfra", None, (0.0, 100.0)),
        ("CNWAT", "surface", (2, 0, 13), "canwat", None, (0.0, None)),
        ("WEASD", "surface", (0, 1, 13), "snow", None, (0.0, None)),
        ("SNOD", "surface", (0, 1, 11), "snowh", None, (0.0, None)),
        ("TMP", "surface", (0, 0, 0), "skintemp", None, (150.0, 350.0)),
        *(("SOILW", _depth(z), (2, 0, 192, z), "smois", k, (0.0, 1.0)) for k, z in enumerate(RRFS_DEPTHS_M)),
        *(("TSOIL", _depth(z), (2, 0, 2, z), "tslb", k, (150.0, 350.0)) for k, z in enumerate(RRFS_DEPTHS_M)),
    ),
}
SOURCES = {
    "hrrr": {"bucket": BUCKET, "what": "HRRR",
             "key": lambda cycle, lead: f"hrrr.{cycle[:8]}/conus/hrrr.t{cycle[8:10]}z.wrfsfcf{lead:02d}.grib2"},
    "rrfs": {"bucket": RRFS_BUCKET, "what": "RRFS",
             "key": lambda cycle, lead: (f"rrfs.{cycle[:8]}/{cycle[8:10]}/rrfs.t{cycle[8:10]}z.2dfld.3km.f{lead:03d}"
                                         ".conus.grib2")},
}
_ALL_CODES = {spec[2] for specs in SPECS.values() for spec in specs} | {LAND}


def rrfs_held(at: str, latency_h: int = RRFS_LATENCY_H) -> tuple[str, int]:
    """(RRFS cycle YYYYMMDDHH, lead) of the newest 3-hourly RRFS run posted by ``at`` (YYYYMMDDHH), valid at ``at``."""
    from datetime import datetime, timedelta  # noqa: PLC0415
    when = datetime.strptime(at, "%Y%m%d%H")
    run = when - timedelta(hours=latency_h)
    run = run.replace(hour=run.hour - run.hour % 3)
    return run.strftime("%Y%m%d%H"), int((when - run).total_seconds() // 3600)


class CarryRefusal(MpasPortError):
    """The carry cannot be made as asked; the start is left untouched."""


def bridge(name: str) -> Path:
    """The engine's Rust tool ``name`` (grib2_inventory, grib2_dump)."""
    roots = []
    if os.environ.get("WOOF_BRIDGE_DIR"):
        roots.append(Path(os.environ["WOOF_BRIDGE_DIR"]))
    for root in roots:
        candidate = root / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    from . import engines  # noqa: PLC0415
    found = engines.gpuwm_program(name)
    if found is not None:
        return found
    roots += [*engines.gpuwm_program_dirs(), Path.home() / ".woof" / "bridges"]
    if os.access(roots[-1] / name, os.X_OK):
        return roots[-1] / name
    raise CarryRefusal(f"the engine's {name} is not found (looked in {', '.join(str(r) for r in roots)}); "
                       "it is shipped with woof's bridges")


def fetch_records(cycle: str, lead: int, out: Path, source: str = "hrrr") -> Path:
    """The land records of ``source``'s run ``cycle`` (YYYYMMDDHH) at ``lead`` hours, from the public bucket, by byte range."""
    row = SOURCES[source]
    key = row["key"](cycle, lead)
    def get(url, rng=None):
        # Tried again: a rented box's link reset one of RRFS's 37 range requests mid-handshake (18 Nov 2026).
        request = urllib.request.Request(url, headers={"User-Agent": CLIENT, **({"Range": f"bytes={rng}"} if rng else {})})
        # The shared retry (woof.hex.net_retry): a body cut short is fetched again too, and an answer that will not
        # change (404, 403, a refused range) stops at once.
        from .net_retry import read_url
        return read_url(request, timeout=120)
    lines = get(f"{row['bucket']}/{key}.idx").decode().splitlines()
    offsets = [int(line.split(":")[1]) for line in lines]
    wanted = {(spec[0], spec[1]) for spec in SPECS[source]} | {("LAND", "surface")}
    chosen = {}
    for i, line in enumerate(lines):
        parts = line.split(":")
        if (parts[3], parts[4]) in wanted and (parts[3], parts[4]) not in chosen and (
                parts[5] == "anl" if lead == 0 else parts[5].startswith(f"{lead} hour fcst")):
            end = offsets[i + 1] - 1 if i + 1 < len(lines) else ""
            chosen[(parts[3], parts[4])] = f"{offsets[i]}-{end}"
    missing = wanted - set(chosen)
    if missing:
        raise CarryRefusal(f"{key}.idx holds no {sorted(missing)}")
    chosen = list(chosen.items())
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with open(part, "wb") as f:
        for _, rng in chosen:
            f.write(get(f"{row['bucket']}/{key}", rng))
    part.replace(out)
    return out


def decode(grib: Path, work: Path) -> tuple[dict, dict]:
    """Fields by (discipline, category, parameter) as (ny, nx) float64, and the grid template, via the engine's Rust tools."""
    inv = subprocess.run([str(bridge("grib2_inventory")), str(grib)], capture_output=True, text=True)
    if inv.returncode != 0:
        raise CarryRefusal(f"grib2_inventory refused {grib}: {inv.stderr.strip()[-300:]}")
    rows = [line.split("\t") for line in inv.stdout.splitlines() if line and not line.startswith("#")]
    head, body = rows[0], rows[1:]
    table = [dict(zip(head, r)) for r in body]

    def key_of(r):
        code = tuple(int(r[k]) for k in ("discipline", "category", "parameter"))
        if r.get("level_type") == "106":  # depth below land surface (m): one key per soil level
            return code + (round(float(r["level_value"]), 4),)
        return code if r.get("level_type", "1") == "1" else code + ("level", r.get("level_type"))
    want = {}
    for r in table:
        want.setdefault(key_of(r), int(r["index"]))
    keep = sorted(want[k] for k in _ALL_CODES if k in want)
    if not keep:
        raise CarryRefusal(f"{grib} holds none of the records the carry reads")
    dump = work / "dump"
    if dump.exists():
        shutil.rmtree(dump)
    run = subprocess.run([str(bridge("grib2_dump")), str(grib), str(dump), *map(str, keep)], capture_output=True, text=True)
    if run.returncode != 0:
        raise CarryRefusal(f"grib2_dump refused {grib}: {run.stderr.strip()[-300:]}")
    grid = table[keep[0]]
    if grid["gdt"] != "30":
        raise CarryRefusal(f"{grib}: grid template {grid['gdt']} is not HRRR's Lambert conformal (30)")
    nx, ny = int(grid["nx"]), int(grid["ny"])
    fields = {}
    for k, idx in want.items():
        if idx in keep:
            raw = np.fromfile(dump / f"field-{idx:04d}.f64le", dtype="<f8")
            if raw.size != nx * ny:
                raise CarryRefusal(f"field {idx} of {grib} has {raw.size} points, not {nx} x {ny}")
            fields[k] = raw.reshape(ny, nx)
    return fields, grid


def lambert_ij(lat, lon, grid, sphere_m: float = R_EARTH):
    """Fractional (i, j) of points on a GRIB2 template-30 grid (scan 0x40: i east, j north) on a sphere of ``sphere_m``."""
    la1, lo1 = math.radians(float(grid["lat1"])), math.radians(float(grid["lon1"]))
    t1, t2 = math.radians(float(grid["latin1"])), math.radians(float(grid["latin2"]))
    lov = math.radians(float(grid["lov"]))
    dx, dy = float(grid["dx"]), float(grid["dy"])
    if abs(t1 - t2) < 1e-10:
        n = math.sin(t1)
    else:
        n = math.log(math.cos(t1) / math.cos(t2)) / math.log(math.tan(math.pi / 4 + t2 / 2) / math.tan(math.pi / 4 + t1 / 2))
    F = math.cos(t1) * math.tan(math.pi / 4 + t1 / 2) ** n / n
    def xy(phi, lam):
        rho = sphere_m * F / np.tan(np.pi / 4 + phi / 2) ** n
        ang = n * (((lam - lov + np.pi) % (2 * np.pi)) - np.pi)
        return rho * np.sin(ang), -rho * np.cos(ang)
    x0, y0 = xy(la1, lo1)
    x, y = xy(np.radians(lat), np.radians(lon))
    return (x - x0) / dx, (y - y0) / dy


def carry(init: Path, grib: Path, *, max_km: float = 6.0, work: Path | None = None, source: str = "hrrr",
          own_depth: bool = True) -> dict:
    """Write ``source``'s land fields into the start ``init`` (in place). Returns the receipt.

    hrrr: HRRR's cover, canopy water and snow depth.  rrfs: RRFS's whole land state (soil moisture and temperature at the
    nine RUC depths, skin temperature, snow water and depth, canopy water, cover)."""
    import netCDF4  # noqa: PLC0415
    if source not in SPECS:
        raise CarryRefusal(f"source {source!r} is not one of {sorted(SPECS)}")
    specs = SPECS[source]
    own = work is None
    work = Path(tempfile.mkdtemp(prefix="surface-carry-")) if own else work
    try:
        fields, grid = decode(grib, work)
    finally:
        if own:
            shutil.rmtree(work, ignore_errors=True)
    if LAND not in fields:
        raise CarryRefusal(f"{grib} holds no LAND record; the carry needs HRRR's own land mask")
    nx, ny = int(grid["nx"]), int(grid["ny"])
    receipt = {"source": source, "grib": str(grib), "max_km": max_km, "fields": {}}
    with NETCDF, netCDF4.Dataset(init, "r+") as d:
        if any(spec[4] is not None for spec in specs):
            if "zs" not in d.variables:
                raise CarryRefusal(f"{init} holds no zs: the soil levels cannot be matched to {source}'s depths")
            zs = np.asarray(d["zs"][:], "f8").reshape(-1, d["zs"].shape[-1])
            depths = np.array(RRFS_DEPTHS_M)
            if zs.shape[-1] != depths.size or float(np.abs(zs - depths).max()) > 1e-4:
                raise CarryRefusal(f"the start's soil depths {np.round(zs[0], 4).tolist()} m are not {source}'s nine RUC "
                                   f"depths {list(RRFS_DEPTHS_M)}; carrying level for level would misplace them")
            receipt["soil_depths_m"] = {"start": np.round(zs[0], 4).tolist(), source: list(RRFS_DEPTHS_M),
                                        "max_difference_m": float(np.abs(zs - depths).max())}
        lat = np.degrees(np.asarray(d["latCell"][:], "f8"))
        lon = np.degrees(np.asarray(d["lonCell"][:], "f8"))
        fi, fj = lambert_ij(lat, lon, grid, SPHERE_M[source])
        i, j = np.rint(fi).astype(np.int64), np.rint(fj).astype(np.int64)
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        ii, jj = np.where(inside, i, 0), np.where(inside, j, 0)
        off_km = np.hypot(fi - i, fj - j) * float(grid["dx"]) / 1000.0
        hland = fields[LAND][jj, ii] > 0.5
        land = np.asarray(d["landmask"][:]) == 1
        if "xice" in d.variables:
            land &= np.asarray(d["xice"][0] if d["xice"].ndim == 2 else d["xice"][:]) < 0.5
        take = inside & hland & land & (off_km <= max_km)
        # a land cell whose nearest HRRR point is water: the nearest HRRR land point within max_km (one ring search)
        need = inside & land & ~hland
        if need.any():
            best = np.full(lat.shape, np.inf); bi = ii.copy(); bj = jj.copy()
            for a in (-2, -1, 0, 1, 2):
                for b in (-2, -1, 0, 1, 2):
                    ci, cj = np.clip(i + a, 0, nx - 1), np.clip(j + b, 0, ny - 1)
                    dist = np.hypot(fi - ci, fj - cj) * float(grid["dx"]) / 1000.0
                    ok = need & (fields[LAND][cj, ci] > 0.5) & (dist < best) & (dist <= max_km)
                    best = np.where(ok, dist, best); bi = np.where(ok, ci, bi); bj = np.where(ok, cj, bj)
            moved = need & np.isfinite(best)
            ii, jj = np.where(moved, bi, ii), np.where(moved, bj, jj)
            take |= moved
        ivg = np.asarray(d["ivgtyp"][:]).astype(int) if "ivgtyp" in d.variables else np.zeros(lat.shape, int)
        # A cell wider than 1.5 HRRR spacings takes the mean of HRRR's land points across its own width (a summed-area
        # table), not one point: variable meshes run to 60 km cells at their rims.
        width_km = np.zeros(lat.shape)
        if "areaCell" in d.variables:
            area = np.asarray(d["areaCell"][:], "f8")
            radius = float(getattr(d, "sphere_radius", 1.0))
            area = area * (R_EARTH ** 2 if radius < 2.0 else 1.0)
            width_km = np.sqrt(area * 2.0 / np.sqrt(3.0)) / 1000.0
        half = np.floor(width_km / (2.0 * float(grid["dx"]) / 1000.0)).astype(np.int64)
        wide = take & (half >= 1)
        receipt.update(cells=int(lat.size), land_cells=int(land.sum()), carried_cells=int(take.sum()),
                       land_cells_outside_hrrr=int((land & ~inside).sum()), carried_as_footprint_mean=int(wide.sum()))
        lmask = (fields[LAND] > 0.5).astype("f8")

        def footprint(values):
            v = np.where(lmask > 0, np.nan_to_num(values), 0.0)
            s = np.pad(v.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            c = np.pad(lmask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            i0, i1 = np.clip(ii - half, 0, nx - 1), np.clip(ii + half, 0, nx - 1) + 1
            j0, j1 = np.clip(jj - half, 0, ny - 1), np.clip(jj + half, 0, ny - 1) + 1
            tot = s[j1, i1] - s[j0, i1] - s[j1, i0] + s[j0, i0]
            cnt = c[j1, i1] - c[j0, i1] - c[j1, i0] + c[j0, i0]
            return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        def read(var, k):
            a = np.asarray(var[:], "f8")
            if k is not None:  # (Time, nCells, nSoilLevels) or (nCells, nSoilLevels)
                return a[0, :, k] if a.ndim == 3 else a[:, k]
            return a[0] if a.ndim == 2 else a

        def write(var, k, new):
            if k is not None:
                if var.ndim == 3:
                    var[0, :, k] = new.astype(var.dtype)
                else:
                    var[:, k] = new.astype(var.dtype)
            elif var.ndim == 2:
                var[0, :] = new.astype(var.dtype)
            else:
                var[:] = new.astype(var.dtype)

        what = SOURCES[source]["what"]
        snow_good = None
        if not own_depth:  # WOOF_HEX_SNOW_DEPTH=mpas: the carried water is laid at 200 kg/m3 below
            specs = [spec for spec in specs if spec[3] != "snowh"]
        for key, _level, code, name, k, (lo, hi) in specs:
            label = name if k is None else f"{name}[{k}]"
            if code not in fields or name not in d.variables:
                receipt["fields"][label] = "not carried: " + (f"no {what} record" if code not in fields else "not in the start")
                continue
            var = d[name]
            old = read(var, k)
            src = fields[code][jj, ii]
            if wide.any():
                src = np.where(wide, footprint(fields[code]), src)
            good = take & np.isfinite(src)
            new = old.copy()
            vals = np.clip(src, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
            new[good] = vals[good]
            if name == "snowh" and "snow" in d.variables:  # the snow water as it now stands (carried or the start's)
                new = np.where(good & (read(d["snow"], None) <= 0.0), 0.0, new)
            if name == "snow":
                snow_good = good
            write(var, k, new)
            by = {}
            if k is None:
                for c in np.unique(ivg[good]):
                    m = good & (ivg == c)
                    by[int(c)] = {"n": int(m.sum()), "before": round(float(old[m].mean()), 3),
                                  "after": round(float(new[m].mean()), 3)}
            receipt["fields"][label] = {f"{source}_record": key if source == "hrrr" else f"{key}:{_level}",
                                        "cells": int(good.sum()),
                                        "mean_before": round(float(old[good].mean()), 4) if good.any() else None,
                                        "mean_after": round(float(new[good].mean()), 4) if good.any() else None,
                                        **({"by_land_class": by} if k is None else {})}
        if not own_depth and snow_good is not None and "snowh" in d.variables:
            write(d["snowh"], None, np.where(snow_good, mpas_depth(read(d["snow"], None)), read(d["snowh"], None)))
            receipt["fields"]["snowh"] = "not carried: MPAS's depth is asked for, the snow water at 200 kg/m3"
        if source in SNOW_PAIR_BOUNDED and snow_good is not None and "snowh" in d.variables:
            water, depth = read(d["snow"], None), read(d["snowh"], None)
            lo, hi = SNOW_DENSITY_KG_M3
            wet = water > 0.0
            bounded = np.where(wet, np.clip(depth, water / hi, water / lo), 0.0)
            new = np.where(snow_good, bounded, depth)
            moved = snow_good & (np.abs(new - depth) > 1e-7 * np.maximum(np.abs(depth), 1e-3))
            write(d["snowh"], None, new)
            receipt["snow_density_bounded"] = {"cells": int(moved.sum()), "range_kg_m3": list(SNOW_DENSITY_KG_M3),
                                               "rule": "depth held inside RUC's density range; no water, no depth"}
        if source == "rrfs":  # its soil is laid over a start whose own soil was repaired, so it is repaired here
            from .frozen_soil import repair_carried  # noqa: PLC0415
            receipt["frozen_soil"] = repair_carried(d, source, take)
        # The snow flag follows the carried snow water by the init's own rule (init_gpu/physics.cu: 1 where snow water
        # >= 10 kg m-2, else 0).  RUC re-derives its snow cover from the depth every step; the flag seeds step one.
        if snow_good is not None and "snowc" in d.variables:
            flag = read(d["snowc"], None)
            new = np.where(snow_good, (read(d["snow"], None) >= 10.0).astype("f8"), flag)
            write(d["snowc"], None, new)
            receipt["fields"]["snowc"] = {"from": "carried snow water >= 10 kg m-2", "cells": int(snow_good.sum()),
                                          "mean_before": round(float(flag[snow_good].mean()), 4) if snow_good.any() else None,
                                          "mean_after": round(float(new[snow_good].mean()), 4) if snow_good.any() else None}
        if "vegfra" in d.variables and "shdmin" in d.variables:
            v = d["vegfra"]
            veg = np.asarray(v[0] if v.ndim == 2 else v[:], "f8")
            receipt["cells_below_shdmin"] = int((take & (veg < np.asarray(d["shdmin"][:], "f8"))).sum())
        # The monthly table, where a route re-reads it (the plain v8.4.2 greenness alarm rewrites vegfra from greenfrac
        # every 24 h with no switch; hrrrv5 reads it only under config_gvf_update = true): the two months the date is
        # interpolated between (values valid mid-month) take the carried cover in carried cells, so a re-read gives
        # the same cover; the other ten months, and so shdmin and shdmax, stay the table's.
        if "vegfra" in d.variables and "greenfrac" in d.variables and isinstance(receipt["fields"].get("vegfra"), dict):
            stamp = ""
            for name in ("initial_time", "xtime"):
                if name in d.variables:
                    stamp = netCDF4.chartostring(np.asarray(d[name][:]).reshape(-1, d[name].shape[-1])[0]).item().strip()
                    break
            if len(stamp) >= 10:
                month, day = int(stamp[5:7]), int(stamp[8:10])
                pair = (month, month % 12 + 1) if day >= 15 else ((month - 2) % 12 + 1, month)
                gf = d["greenfrac"]
                arr = np.asarray(gf[:], "f8")
                cells = take & np.isfinite(veg)
                for m in pair:
                    arr[cells, m - 1] = veg[cells]
                gf[:] = arr.astype(gf.dtype)
                receipt["greenfrac_months_set"] = [int(m) for m in pair]
    out = init.with_name(init.name + ".surface-carry.json")
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


def _snow(init: Path):
    """The start's snow water and depth, one row a cell; None where it holds none."""
    import netCDF4  # noqa: PLC0415
    if not init.is_file():  # the carry itself says that a start is missing
        return None
    with NETCDF, netCDF4.Dataset(init) as d:
        d.set_auto_maskandscale(False)
        if "snow" not in d.variables or "snowh" not in d.variables:
            return None
        return np.stack([np.asarray(d[name][...]).reshape(-1) for name in ("snow", "snowh")])


def _analysis_again(init: Path, before, cycle: str, lead: int) -> dict | None:
    """The observed snow over the US laid again on the cells whose snow the carry wrote; its receipt, or None.

    THE BREAKAGE THIS ENDS: the init took the US snow analysis, then the carry wrote HRRR's own snow over it (Colorado,
    22 Dec 2026 21Z: 85 mm of depth fell to 30), and the start's record still named the analysis. An error stops the
    start, as it does in the init door: a start does not go out on half of its snow."""
    from datetime import datetime, timedelta  # noqa: PLC0415
    from .snow_analysis import observed_snow  # noqa: PLC0415

    after = _snow(init)
    if before is None or after is None or not (wrote := (after != before).any(axis=0)).any():
        return None
    valid = datetime.strptime(cycle, "%Y%m%d%H") + timedelta(hours=int(lead))
    try:
        return observed_snow(init, valid.strftime("%Y-%m-%d_%H:%M:%S"), cells=wrote)
    except Exception as error:
        raise CarryRefusal(f"the snow analysis could not be laid over the carried snow: {error}") from error


def _snow_words(seen: dict | None) -> str:
    return (f"; snow on the ground then from the US analysis of {seen.get('analysis_time')}, carried to the start"
            if seen and seen.get("applied") else "")


#: Rows whose start is HRRR's own state inside HRRR's grid (a blend names its inside row).
HRRR_ROWS = ("hrrr",)


def _ruc_suite(suite) -> bool:
    return bool(suite) and (suite == "hrrrv5" or str(suite).startswith("rrfs"))


def door_carry(init: Path, *, row_id: str, suite, cycle: str, lead: int, word: str = "carry",
               grib: Path | None = None):
    """The init doors' call (init-source and the blend): None where it does not apply, else a receipt entry.
    ``grib``: HRRR's records for this cycle and lead already fetched (the blend fetches them beside the mesh); else
    they are fetched here.

    A failed carry does not stop the start: it says so loudly on stderr and in the receipt ("FALLBACK"), as the
    blend's own fallback does, and the start keeps the table values it was built with."""
    import sys  # noqa: PLC0415
    if row_id not in HRRR_ROWS or not _ruc_suite(suite):
        return None
    if word == "table":
        print("LAND SOURCE: the init's own land, asked for by name (--hrrr-surface table): monthly green cover, zero "
              "canopy water, snow depth made from snow water", file=sys.stderr)
        return {"word": "table", "carried": False}
    if word == "rrfs":
        # Asked for by name, so a failure stops the start: a run labelled with RRFS's land must not carry HRRR's.
        from datetime import datetime, timedelta  # noqa: PLC0415
        at = (datetime.strptime(cycle, "%Y%m%d%H") + timedelta(hours=int(lead))).strftime("%Y%m%d%H")
        rcycle, rlead = rrfs_held(at)
        grib = fetch_records(rcycle, rlead, Path(init).with_name(f"rrfs-land-{rcycle}-f{rlead:03d}.grib2"), source="rrfs")
        before = _snow(Path(init))
        r = carry(Path(init), grib, source="rrfs")
        seen = _analysis_again(Path(init), before, cycle, lead)
        print(f"rrfs land carried into {init} from RRFS {rcycle} +{rlead} h: {r['carried_cells']} land cells, "
              f"{r['land_cells_outside_hrrr']} land cells outside RRFS's grid keep the start's", file=sys.stderr)
        source = f"RRFS {rcycle} +{rlead} h on {r['carried_cells']} land cells{_snow_words(seen)}"
        print(f"LAND SOURCE: {source}", file=sys.stderr)
        return {"word": "rrfs", "carried": True, "grib": str(grib), "rrfs_cycle": rcycle, "rrfs_lead": rlead,
                "land_source": source, **({"observed_snow": seen} if seen else {}),
                "carried_cells": r["carried_cells"], "land_cells_outside": r["land_cells_outside_hrrr"],
                "receipt": str(Path(init).with_name(Path(init).name + ".surface-carry.json"))}
    before = _snow(Path(init))
    try:
        if grib is None or not Path(grib).is_file():
            grib = fetch_records(cycle, lead, Path(init).with_name(f"hrrr-surface-{cycle}-f{lead:02d}.grib2"))
        r = carry(Path(init), grib, own_depth=choice() != ("mpas", DEPTH_ENV))
    except Exception as error:  # noqa: BLE001 - reported, never silent
        source = ("FALLBACK: the init's own land (HRRR soil, skin and snow water through the intermediate; monthly "
                  "green cover, zero canopy water, snow depth made from snow water at 200 kg m-3)")
        print(f"FALLBACK: HRRR surface carry failed ({type(error).__name__}: {error}); this start keeps the monthly "
              "green cover, zero canopy water and the snow depth made from snow water", file=sys.stderr)
        print(f"LAND SOURCE: {source}", file=sys.stderr)
        return {"word": "carry", "carried": False, "failed": f"{type(error).__name__}: {error}", "land_source": source}
    seen = _analysis_again(Path(init), before, cycle, lead)
    summary = {name: (v if isinstance(v, str) else {k: v[k] for k in ("cells", "mean_before", "mean_after")})
               for name, v in r["fields"].items()}
    print(f"hrrr surface carried into {init}: " + "; ".join(
        f"{n} {v['mean_before']} -> {v['mean_after']} over {v['cells']} cells" for n, v in summary.items()
        if not isinstance(v, str)), file=sys.stderr)
    # One line that names the land state, so a start without RRFS's land is never silent (land-start, 21 Nov 2026).
    source = (f"HRRR {cycle} +{int(lead)} h (soil, skin and snow water through the intermediate; cover, canopy water and "
              f"snow water with depth carried from wrfsfc) on {r['carried_cells']} land cells; "
              f"{r['land_cells_outside_hrrr']} land cells outside HRRR's grid keep the outside row's{_snow_words(seen)}")
    print(f"LAND SOURCE: {source}", file=sys.stderr)
    return {"word": "carry", "carried": True, "grib": str(grib), "fields": summary, "land_source": source,
            **({"observed_snow": seen} if seen else {}),
            "receipt": str(Path(init).with_name(Path(init).name + ".surface-carry.json"))}


#: What an HRRR start's land may come from (WOOF_HEX_HRRR_SURFACE): HRRR's live fields, the start's own, RRFS's land.
WORDS = ("carry", "table", "rrfs")


def start_carry(init: Path, *, row_id: str, suite, cycle: str, lead: int) -> dict | None:
    """The region doors' call once their init is written: :func:`door_carry` for a start from HRRR on RUC, with the word
    WOOF_HEX_HRRR_SURFACE names (``carry`` when unset, as the blend rows do; ``table`` keeps the monthly table), recorded
    in the init's provenance with the file's new digest; None where it does not apply.  ``cycle``: YYYY-MM-DDTHH.

    THE BREAKAGE THIS ENDS: a region or country start from HRRR on hrrrv5 or an RRFS suite kept the monthly table's green
    cover (72 % over Iowa on 28 July 2026, where HRRR's live cover had 95 %) and a dry canopy unless the word was set,
    while a blend start from the same HRRR carried HRRR's own.  The numbers are on docs/init-sources.md."""
    from datetime import datetime  # noqa: PLC0415

    word = os.environ.get("WOOF_HEX_HRRR_SURFACE") or "carry"
    if row_id not in HRRR_ROWS or not _ruc_suite(suite):
        return None
    if word not in WORDS:
        raise CarryRefusal(f"WOOF_HEX_HRRR_SURFACE={word!r} is not one of {', '.join(WORDS)}")
    at = datetime.strptime(str(cycle)[:13].replace("_", "T"), "%Y-%m-%dT%H").strftime("%Y%m%d%H")
    carried = door_carry(Path(init), row_id=row_id, suite=suite, cycle=at, lead=int(lead), word=word)
    provenance = Path(init).with_name(Path(init).name + ".provenance.json")
    if carried is not None and provenance.is_file():
        from .init_door import _described  # noqa: PLC0415
        record = json.loads(provenance.read_text(encoding="utf-8"))
        record["hrrr_surface"] = carried
        if carried.get("observed_snow"):  # the snow the start now holds, not the pass the carry wrote over
            record["observed_snow"] = carried["observed_snow"]
        if carried["carried"] and "output" in record:
            record["output"] = _described(Path(init))
        provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return carried


def main(argv=None) -> int:
    import argparse  # noqa: PLC0415
    p = argparse.ArgumentParser(prog="python -m woof.hex.hrrr_surface_carry",
                                description="HRRR's live cover, canopy water and snow depth onto an hrrrv5 start (in place); "
                                            "with --source rrfs, RRFS's whole land state (nine-level soil, skin, snow, "
                                            "canopy water, cover).")
    p.add_argument("init", type=Path)
    p.add_argument("--source", choices=sorted(SPECS), default="hrrr")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--hrrr-sfc", "--sfc", dest="sfc", type=Path,
                   help="a local surface file (or subset) of the source holding its records and LAND")
    g.add_argument("--cycle", help="the source's cycle YYYYMMDDHH; the records are fetched from NOAA's public bucket")
    g.add_argument("--held-at", help="rrfs: YYYYMMDDHH; the newest 3-hourly RRFS run posted by then, valid then")
    p.add_argument("--lead", type=int, default=0)
    p.add_argument("--max-km", type=float, default=6.0)
    a = p.parse_args(argv)
    grib = a.sfc
    if grib is None:
        cycle, lead = (a.cycle, a.lead) if a.held_at is None else rrfs_held(a.held_at)
        grib = fetch_records(cycle, lead, a.init.with_name(f"{a.source}-land-{cycle}-f{lead:03d}.grib2"), source=a.source)
    print(json.dumps(carry(a.init, grib, max_km=a.max_km, source=a.source), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
