"""The gfs_v17 start from ECMWF open data: IFS (ifs, ifs-0p1, ifs-gfs-top, ifs-ens) and AIFS (aifs, aifs-ifs-soil,
aifs-ens, aifs-ens-ifs-soil).  Contract: GFS-V17-EVERY-SOURCE CONTRACT.md (the shared builder, woof.hex.gfs_v17_builder).

What each source hands the builder, read from the init's own decoded files (no new download of its own):

* skin temperature (SKINTEMP), land mask (LANDSEA), terrain (SOILHGT), snow water (SNOW), 2 m temperature (TT at
  2 m) and 2 m specific humidity (from the 2 m dewpoint and surface pressure, Bolton 1980), and the soil layers
  (ST/SM pairs: IFS 0-7, 7-28, 28-100, 100-289 cm; AIFS 0-7 and 7-28 cm only).
* sea-ice concentration: ECMWF open data publishes none, so the init already takes the same cycle's GFS analysis
  ICEC as its surface input; the row reads that file (GFS land points masked out) onto the ECMWF grid.
* IFS only, when the product holds them (open data since late 2025): snow density (rsn), giving the snow depth as
  snow water / density, and sea-ice thickness (sithick).  They are decoded here from the init's own GRIB2 product
  with a two-line Vtable (SNOWDENS, SITHICK), so the init's shared decode is not touched.
* IFS puts 10 m of snow water on every glacier (a model convention, not a snow analysis): it and its spread onto
  the land beside are left out, so GFS land that is not glacier takes the nearest seasonal snow, and GFS's
  permanent-ice points keep GFS's own snow water and depth (the shared builder), as in a gfs start.
* AIFS's snow is the same cycle's GFS snow water (the table's snow_donor product: AIFS publishes no snow), on GFS's
  own 0.25-degree grid; the row puts it on the AIFS grid.  Its depth is that snow water over the GFS analysis's own
  snow density at the point (weasd / snod of the GFS surface donor), so snow water and depth always agree: no depth
  without snow water, no snow water without depth.  (Taking the donor's depth as it stands put 26 mm of snow with
  no snow water on a 3 Dec 2026 cell at a snow edge, and Noah-MP's first step there gave NaN.)
* soil moisture is scaled by soil type: ECMWF's land model (HTESSEL) gives each of its seven soil textures a
  wilting point, field capacity and saturation (IFS documentation, Part IV, chapter 8; Balsamo et al. 2009,
  J. Hydrometeor. 10, 623-643).  Open data carries no soil-texture field, so the texture is the static one of
  ERA5's invariant soil type (slt, parameter 43), fetched once from the NSF NCAR ERA5 public bucket.

Substitutes, each named in the run's first lines: sea-surface temperature (``tref``) is the skin over open water,
ice-surface temperature the skin over ice (ECMWF open data has neither); canopy water and roughness come from the
GFS donor; ozone from the suite's climatology (ECMWF open data has no ozone); frozen-soil liquid from Koren et al.
1999.  AIFS's soil ends at 28 cm: the 28 cm layer is held down to 2 m (``hold-deepest``); the -ifs-soil rows carry
IFS's own deeper layers instead.
"""
from __future__ import annotations

from ..met_names import met_name
import os
import subprocess
from pathlib import Path

import numpy as np

from woof.hex import gfs_v17_builder as B

SURFACE = 200100.0
#: GFS's permanent land ice: IGBP vegetation type 15 in the GFS surface analysis.
GFS_LAND_ICE = B.GFS_LAND_ICE
#: IFS's glacier store, kg m-2: 10 m of water on every glacier point, spread at part strength by the 0.25 degree
#: product onto points that are partly glacier; at or above this is the store (as the era5 row, the same land model).
IFS_GLACIER_SWE = 1000.0

#: HTESSEL soil textures 1-7 (coarse, medium, medium fine, fine, very fine, organic, tropical organic):
#: [0, wilting point, field capacity, saturation] in m3 m-3.  IFS documentation Part IV, chapter 8 (van Genuchten
#: hydraulics by texture); Balsamo et al. 2009.  Index 0 is "no soil" (water) and has no knots.
HTESSEL_KNOTS = np.array([
    [np.nan, np.nan, np.nan, np.nan],
    [0.0, 0.059, 0.244, 0.403],
    [0.0, 0.151, 0.347, 0.439],
    [0.0, 0.133, 0.383, 0.430],
    [0.0, 0.279, 0.448, 0.520],
    [0.0, 0.335, 0.541, 0.614],
    [0.0, 0.267, 0.663, 0.766],
    [0.0, 0.171, 0.323, 0.472],    # tropical organic: IFS's single loamy soil of before the textures
])
SOIL_TYPE_URL = ("https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.invariant/197901/"
                 "e5.oper.invariant.128_043_slt.ll025sc.1979010100_1979010100.nc")

#: The two IFS records the shared decode does not read, decoded by the row from the init's own GRIB2 product.
EXTRA_VTABLE = """\
GRIB1| Level| From |  To  | metgrid  | metgrid | metgrid                                  |GRIB2|GRIB2|GRIB2|GRIB2|
Param| Type |Level1|Level2| Name     | Units   | Description                              |Discp|Catgy|Param|Level|
-----+------+------+------+----------+---------+------------------------------------------+-----------------------+
  33 |  1   |   0  |      | SNOWDENS | kg m-3  | Snow density (ECMWF rsn)                 |  0  |  1  | 61  |  1  |
  98 |  1   |   0  |      | SITHICK  | m       | Sea-ice thickness (ECMWF sithick)        | 10  |  2  |  1  |  1  |
-----+------+------+------+----------+---------+------------------------------------------+-----------------------+
"""


# ------------------------------------------------------------------------------------------------ helpers
def regrid(src_lat, src_lon, data, dst_lat, dst_lon):
    """``data`` (ny, nx) on a regular global lat-lon grid, bilinear onto another one (periodic in longitude),
    using only the finite corners (their weights renormalised); NaN where no corner has a value."""
    src_lat, src_lon = np.asarray(src_lat, np.float64), np.asarray(src_lon, np.float64)
    data = np.asarray(data, np.float64)
    if src_lat[0] > src_lat[-1]:
        src_lat, data = src_lat[::-1], data[::-1]
    nx = src_lon.size
    step = 360.0 / nx
    fx = ((np.asarray(dst_lon, np.float64) - src_lon[0]) % 360.0) / step
    i0 = np.floor(fx).astype(int) % nx
    i1 = (i0 + 1) % nx
    wx = fx - np.floor(fx)
    fy = np.interp(np.asarray(dst_lat, np.float64), src_lat, np.arange(src_lat.size, dtype=np.float64))
    j0 = np.clip(np.floor(fy).astype(int), 0, src_lat.size - 2)
    wy = fy - j0
    num = np.zeros((fy.size, fx.size))
    den = np.zeros_like(num)
    for jj, wj in ((j0, 1.0 - wy), (j0 + 1, wy)):
        for ii, wi in ((i0, 1.0 - wx), (i1, wx)):
            v = data[jj[:, None], ii[None, :]]
            w = wj[:, None] * wi[None, :]
            ok = np.isfinite(v) & (w > 0)
            num += np.where(ok, w * np.where(ok, v, 0.0), 0.0)
            den += np.where(ok, w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _surface_records(path) -> dict:
    return {r.field: r for r in B.met_records(path) if abs(r.level - SURFACE) < 1e-3}


def _slab(path, rec) -> np.ndarray:
    data = B.read_met_slab(path, rec)
    data[np.abs(data) > 1e19] = np.nan
    return data


def _on(path, rec, lat, lon) -> np.ndarray:
    """A record of ``path`` on the grid (lat, lon): read as is when it is that grid, else regridded."""
    data = _slab(path, rec)
    rlat, rlon = B.met_grid(rec)
    if rlat.size == lat.size and rlon.size == lon.size and np.allclose(rlat, lat) and np.allclose(rlon % 360, lon % 360):
        return data
    return regrid(rlat, rlon, data, lat, lon)


def specific_humidity(dewpoint_k, pressure_pa):
    """2 m specific humidity (kg kg-1) from the 2 m dewpoint and surface pressure: vapour pressure over water by
    Bolton (1980), q = 0.622 e / (p - 0.378 e)."""
    td = np.asarray(dewpoint_k, np.float64) - 273.15
    e = 611.2 * np.exp(17.67 * td / (td + 243.5))
    p = np.asarray(pressure_pa, np.float64)
    return 0.622 * e / (p - 0.378 * e)


def snow_depth(weasd, density, fallback=None):
    """Snow depth (m) from snow water (kg m-2) and snow density (kg m-3); no snow is 0 m.  Where there is snow
    water but no positive density the ``fallback`` density is used (default: the row's documented 100 kg m-3), so
    a point with snow water always has a depth: the builder never fills it from a snow-free neighbour."""
    weasd, density = np.asarray(weasd, np.float64), np.asarray(density, np.float64)
    rho = np.where(np.isfinite(density) & (density > 0), density, _DENSITY if fallback is None else fallback)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = weasd / rho
    return np.where(np.isfinite(weasd) & (weasd <= 0), 0.0, depth)


def gfs_snow_density(g_weasd, g_snod):
    """The GFS analysis's own snow density (kg m-3) from its snow water and depth on the same grid; NaN where GFS
    has no snow there (then :func:`snow_depth` takes the documented 100 kg m-3)."""
    g_weasd, g_snod = np.asarray(g_weasd, np.float64), np.asarray(g_snod, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((g_weasd > 0) & (g_snod > 0), g_weasd / g_snod, np.nan)


def ice_thickness(sithick):
    """Sea-ice thickness (m), with no value where the source has no ice (0 m or masked): a point that is ice by the
    concentration but has no IFS ice takes the nearest IFS ice thickness, never 0 m."""
    sithick = np.asarray(sithick, np.float64)
    return np.where(sithick > 0, sithick, np.nan)


def soil_knots_from_texture(texture):
    """(ny, nx, 4) HTESSEL knots of each point's soil texture (1-7); no value where the texture is 0 (water) or
    unknown (the builder then takes the nearest land point's)."""
    t = np.rint(np.nan_to_num(np.asarray(texture, np.float64), nan=0.0)).astype(int)
    t = np.where((t >= 1) & (t <= 7), t, 0)
    return HTESSEL_KNOTS[t]


def soil_texture(lat, lon, *, fetch=None) -> np.ndarray:
    """ERA5's static soil texture on (lat, lon), nearest point (a categorical field is never averaged)."""
    from woof.hex.assets import hex_cache_root
    root = hex_cache_root() / "era5-invariant"
    path = root / "e5.oper.invariant.128_043_slt.ll025sc.nc"
    if not (path.is_file() and path.stat().st_size > 0):
        if B._offline():
            raise FileNotFoundError(f"the ECMWF gfs_v17 rows read ERA5's soil texture ({path}); WOOF_OFFLINE=1 "
                                    f"forbids fetching {SOIL_TYPE_URL}")
        (fetch or B._download)(SOIL_TYPE_URL, path)
    from netCDF4 import Dataset
    with Dataset(path) as d:
        d.set_auto_mask(False)
        name = next(n for n in d.variables if n.lower() == "slt")
        slt = np.asarray(d[name][:], np.float64).reshape(d[name].shape[-2:])
        slat = np.asarray(d["latitude"][:], np.float64)
        slon = np.asarray(d["longitude"][:], np.float64)
    if slat[0] > slat[-1]:
        slat, slt = slat[::-1], slt[::-1]
    j = np.clip(np.rint(np.interp(np.asarray(lat, np.float64), slat, np.arange(slat.size))).astype(int), 0,
                slat.size - 1)
    i = np.rint(((np.asarray(lon, np.float64) - slon[0]) % 360.0) / (360.0 / slon.size)).astype(int) % slon.size
    return slt[j[:, None], i[None, :]]


def gfs_glacier_snow(donor_path, lat, lon):
    """(glacier, weasd, snod) on (lat, lon) from the GFS surface donor: where GFS's own land points are permanent
    ice (vegetation type 15) the GFS analysis's own snow water and depth (bilinear among GFS land points)."""
    from netCDF4 import Dataset
    with Dataset(donor_path) as d:
        d.set_auto_mask(False)
        glat = np.asarray(d["lat"][:, 0] if np.ndim(d["lat"]) == 2 else d["grid_yt"][:], np.float64)
        glon = np.asarray(d["lon"][0, :] if np.ndim(d["lon"]) == 2 else d["grid_xt"][:], np.float64)

        def get(name):
            v = d[name]
            return np.asarray(v[0] if v.ndim == 3 else v[:], np.float64)
        land = np.rint(get("land")) == 1
        ice_land = np.where(land, (np.rint(get("vtype")) == GFS_LAND_ICE).astype(float), np.nan)
        weasd = np.where(land, get("weasd"), np.nan)
        snod = np.where(land, get("snod"), np.nan)
    glacier = regrid(glat, glon, ice_land, lat, lon) >= 0.5
    return glacier, regrid(glat, glon, weasd, lat, lon), regrid(glat, glon, snod, lat, lon)


def product_gribs(receipt: dict) -> list[Path]:
    """The GRIB2 files the init's atmosphere was decoded from (its decode argv)."""
    argv = (receipt.get("decode") or {}).get("argv") or []
    return [Path(a) for a in argv if str(a).endswith(".grib2") and Path(a).is_file()]


def decode_extra(ctx) -> Path | None:
    """SNOWDENS and SITHICK from the init's own GRIB2 product, by the init's own decoder; None when the decoder or
    the product is not there."""
    argv = (ctx.receipt.get("decode") or {}).get("argv") or []
    gribs = product_gribs(ctx.receipt)
    if not gribs:
        return None
    decoder = Path(argv[0]) if argv else None
    if decoder is None or not decoder.is_file():
        # an init made on another machine (or by another install) names a decoder path that is not here: the
        # engine's own decoder reads the same GRIB2.  Found on 3 Dec 2026: without this the IFS snow density and
        # ice thickness were skipped and the start fell back to its substitutes.
        from woof.hex.gfs_v17_start import engine_met_intermediate
        decoder = engine_met_intermediate()
    vtable = Path(ctx.workdir) / "Vtable.ECMWF-gfs_v17-extra"
    vtable.write_text(EXTRA_VTABLE)
    out = Path(ctx.workdir) / met_name("EXTRA", f"{ctx.valid:%Y-%m-%d_%H}")
    run = subprocess.run([str(decoder), "--vtable", str(vtable), "--date", ctx.valid.strftime("%Y-%m-%d_%H:%M:%S"),
                          "--map-source", "ecmwf", "--out", str(out), *map(str, gribs)],
                         capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"decoding the IFS snow density and ice thickness failed (rc {run.returncode}): "
                           f"{run.stderr.strip()[-400:]}")
    return out if out.is_file() and out.stat().st_size > 0 else None


# ------------------------------------------------------------------------------------------------ provide
def provide(ctx) -> B.SourceFields:
    surf = _surface_records(ctx.met)
    if "LANDSEA" not in surf:
        raise ValueError(f"{ctx.met}: no LANDSEA (the source's land mask), which the gfs_v17 builder needs")
    lat, lon = B.met_grid(surf["LANDSEA"])
    fields, notes = {}, []
    for contract, wps in (("tmpsfc", "SKINTEMP"), ("weasd", "SNOW"), ("orog", "SOILHGT")):
        if wps in surf:
            fields[contract] = _on(ctx.met, surf[wps], lat, lon)
    if "TT" in surf:
        fields["tmp2m"] = _on(ctx.met, surf["TT"], lat, lon)
    if "DEWPT" in surf and "PSFC" in surf:
        fields["spfh2m"] = specific_humidity(_on(ctx.met, surf["DEWPT"], lat, lon), _on(ctx.met, surf["PSFC"], lat, lon))
    # sea ice: the init's own surface input (the same cycle's GFS analysis ICEC), GFS land masked out
    sfc_met = (ctx.receipt.get("surface_input") or {}).get("met")
    if sfc_met and Path(sfc_met).is_file():
        srecs = _surface_records(sfc_met)
        if "SEAICE" in srecs:
            ice = _slab(sfc_met, srecs["SEAICE"])
            if "LANDSEA" in srecs:
                ice = np.where(_slab(sfc_met, srecs["LANDSEA"]) >= 0.5, np.nan, ice)
            slat, slon = B.met_grid(srecs["SEAICE"])
            fields["icec"] = np.clip(regrid(slat, slon, ice, lat, lon), 0.0, 1.0)
            notes.append(f"sea-ice concentration from the init's surface input ({Path(sfc_met).name}: the same "
                         "cycle's GFS analysis ICEC; ECMWF open data publishes none)")
    # IFS: snow density and ice thickness from the product, when it carries them
    extra = decode_extra(ctx) if ctx.source.startswith("ifs") else None
    if extra is not None:
        erecs = _surface_records(extra)
        if "SNOWDENS" in erecs and "weasd" in fields:
            fields["snod"] = snow_depth(fields["weasd"], _on(extra, erecs["SNOWDENS"], lat, lon))
            notes.append("snow depth = IFS snow water / IFS snow density (rsn)")
        if "SITHICK" in erecs:
            fields["icetk"] = ice_thickness(_on(extra, erecs["SITHICK"], lat, lon))
            notes.append("sea-ice thickness from IFS sithick")
    if ctx.source.startswith("aifs"):
        notes.append("snow water is the same cycle's GFS analysis WEASD (AIFS publishes no snow)")
        if "weasd" in fields:
            # depth from that snow water and GFS's own density at the point, so the two always agree
            donor_path = B.gfs_surface_donor(ctx.valid, ctx.receipt)[0]
            _, g_weasd, g_snod = gfs_glacier_snow(donor_path, lat, lon)
            rho = gfs_snow_density(g_weasd, g_snod)
            fields["snod"] = snow_depth(fields["weasd"], rho)
            fallback = int((np.isfinite(fields["weasd"]) & (fields["weasd"] > 0) & ~np.isfinite(rho)).sum())
            notes.append("snow depth = that snow water / the GFS analysis's own land snow density at the point "
                         f"(GFS weasd/snod); {fallback:,} snow points with no GFS land snow around them (snow on sea "
                         f"ice, coasts) take {_DENSITY:g} kg m-3 ({_DENSITY_REF.split(';')[0]})")
    sf = B.SourceFields(lat=lat, lon=lon, land_fraction=_slab(ctx.met, surf["LANDSEA"]), fields=fields, notes=notes)
    if not ctx.source.startswith("aifs") and "weasd" in fields:
        # IFS sets every glacier to 10 m of snow water (a model convention, not a snow analysis: 103,920 of its
        # 351,192 land points on 3 Dec 2026 00Z, every one a GFS permanent-ice point), and the 0.25 degree product
        # spreads part of it onto the land beside.  Both are left out: GFS land that is not glacier takes the nearest
        # seasonal snow, and GFS's glaciers keep GFS's own (the builder), as in a gfs start.
        land = np.nan_to_num(sf.land_fraction, nan=0.0) >= 0.5
        glacier = land & (np.nan_to_num(fields["weasd"], nan=0.0) >= IFS_GLACIER_SWE)
        margin = B.leave_out_glacier_store(sf, land, glacier)
        notes.append(f"snow on glaciers: IFS's fixed 10 m of water left out at {int(glacier.sum()):,} land points "
                     f"and its spread at {int(margin.sum()):,} land points beside them; GFS's glaciers keep GFS's own")
    # soil layers
    records = ctx.met_records()
    st, sm = B._soil_pairs(records, "ST"), B._soil_pairs(records, "SM")
    st = [p for p in st if abs(p[2].level - SURFACE) < 1e-3]
    sm = [p for p in sm if abs(p[2].level - SURFACE) < 1e-3]
    if st and sm:
        if [(a, b) for a, b, _ in st] != [(a, b) for a, b, _ in sm]:
            raise ValueError(f"{ctx.met}: soil temperature layers differ from soil moisture layers")
        sf.soil_bounds_m = tuple((a, b) for a, b, _ in st)
        sf.soil_temperature = np.stack([_on(ctx.met, r, lat, lon) for _, _, r in st])
        sf.soil_moisture = np.stack([_on(ctx.met, r, lat, lon) for _, _, r in sm])
        sf.soil_knots = soil_knots_from_texture(soil_texture(lat, lon))
    return sf


#: icec gfs-donor is used only when the init holds no GFS sea-ice surface input (the table gives every ECMWF row one).
_COMMON = {"icec": "gfs-donor", "tref": "skin-over-water", "tisfc": "skin-over-ice", "cnwat": "gfs-donor", "sfcr": "gfs-donor",
           "soil_liquid": "koren-ck0", "ozone": "ozone-climatology"}
#: IFS: snod and icetk are the source's own when the product carries rsn and sithick; else these substitutes.
_IFS = dict(_COMMON, snod="snow-density", icetk="gfs-donor")
#: AIFS: snow depth is provided by the row (GFS snow water over GFS's own density), so it needs no substitute.
_AIFS = dict(_COMMON, icetk="gfs-donor")
_DENSITY = 100.0
_DENSITY_REF = ("the 10:1 snow ratio of the GFS analysis itself on land (3 Dec 2026 00Z sfcanl: median "
                "weasd/snod 100.3 kg m-3 over 902,053 land snow points); for an IFS product without rsn, and for "
                "snow points where the GFS analysis has no snow")


def _row(subs, below, about):
    kw = {"snow_density": _DENSITY, "snow_density_reference": _DENSITY_REF} if subs.get("snod") == "snow-density" else {}
    return B.Row(provide=provide, substitutes=subs, soil_below=below, moisture_scaling="knots", about=about, **kw)


ROWS = {
    "ifs": _row(_IFS, "refuse", "ECMWF IFS HRES open data 0.25 degree, from the init's own decoded file"),
    "ifs-0p1": _row(_IFS, "refuse", "ECMWF IFS HRES open data 0.1 degree, from the init's own decoded file"),
    "ifs-gfs-top": _row(_IFS, "refuse", "ECMWF IFS HRES open data 0.25 degree (GFS above 50 hPa), surface from IFS"),
    "ifs-ens": _row(_IFS, "refuse", "one ECMWF IFS ENS member, open data 0.25 degree"),
    "aifs": _row(_AIFS, "hold-deepest", "ECMWF AIFS single open data 0.25 degree (soil to 28 cm, GFS snow)"),
    "aifs-ifs-soil": _row(_AIFS, "refuse", "ECMWF AIFS single with the same cycle's IFS soil below 28 cm, GFS snow"),
    "aifs-ens": _row(_AIFS, "hold-deepest", "one ECMWF AIFS ENS member (soil to 28 cm, GFS snow)"),
    "aifs-ens-ifs-soil": _row(_AIFS, "refuse", "one ECMWF AIFS ENS member with the same cycle's IFS soil below 28 cm, GFS snow"),
}
