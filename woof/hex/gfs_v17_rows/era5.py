"""gfs_v17 rows for ERA5: ``era5`` (Google's keyless ARCO copy) and ``era5-cds`` (Copernicus CDS).

Both are the same reanalysis at 0.25 degree, so one ``provide`` serves both (contract: GFS-V17-EVERY-SOURCE
CONTRACT.md).  What each contract field is made of, field by field:

* skin temperature, land-sea mask, sea ice, sea-surface temperature, snow water, terrain, 2 m temperature and
  humidity, and the four HTESSEL soil layers (0-7, 7-28, 28-100, 100-289 cm): the init's own decoded file (the same
  file the atmosphere was made from).  Snow water is ERA5's ``sd`` (metres of water over the whole grid box) times
  1000; the decode does that already, so no extra scale (ERA5 puts 10 m of water on its glaciers, and the decoded
  maximum is exactly 10,000 kg m-2).
* snow depth: the snow water divided by ERA5's own snow density ``rsn`` (kg m-3);
* canopy water: ERA5's skin reservoir ``src`` (metres of water held on leaves and the bare-ground skin) times 1000;
* ozone: ERA5's ozone mass mixing ratio on its 37 pressure levels, 1000 to 1 hPa;
* soil moisture scaling: HTESSEL's own wilting point, field capacity and saturation for each point's ERA5 soil
  texture ``slt`` (IFS documentation Part IV Table 8.9, Balsamo et al. 2009), read from the engine's own table
  (``woof/data/hydro/init-state-sources.v1.json``), so moisture keeps its place between those points when it moves
  to Noah-MP's STATSGO soils.

The init's decoded file does not carry the last four, so the row reads them for the same hour from the keyless ARCO
store (the engine's Rust Zarr reader for ozone, snow density and skin reservoir; one invariant chunk for the soil
texture, whose units the reader's table does not list).  A CDS init that already decoded snow density uses its own.

Substitutes (each named in the run's first lines):
* ``tisfc`` <- skin over ice: ERA5's skin temperature is the ice surface's own over sea ice;
* ``icetk`` <- GFS donor: ERA5 runs a fixed 1.5 m ice slab, so its ice has no analysed thickness;
* ``sfcr`` <- GFS donor: roughness belongs to the land model that uses it (ERA5's carries its orographic part);
* ``soil_liquid`` <- koren-ck0: ERA5's soil water is total water (liquid and ice together).

Where ERA5 has no sea-surface temperature at a water point (2,900 of 686,392 water points on 27 Nov 2026: small
inland waters), ``tref`` takes ERA5's skin temperature there, the same rule the contract's ``skin-over-water`` uses.
Without it those points would take the nearest ocean point's temperature, which can be hundreds of kilometres away.

Snow where ERA5's land model has none of its own (measured on 27 Nov 2026 00Z against the GFS surface analysis):
* sea ice: ERA5's sea ice carries no snow layer (``sd`` is 0 at 123,343 of its 127,809 ice points), while GFS's ice
  holds a median 55 kg m-2. Bare ice in polar night loses its insulation, so the row puts GFS's own snow on ice
  (water and depth, from the nearest GFS ice point) at ERA5's ice points, and no snow on open water;
* glaciers: ERA5 holds a fixed 10 m of water on every glacier point, a stand-in, not an analysis (115,939 land
  points), and the 0.25 degree decode spreads part of it onto the points that are partly glacier (4,801 more above
  1,000 kg m-2 on 27 Nov 2026 00Z) and the land beside them. All of it is left out
  (:func:`woof.hex.gfs_v17_builder.leave_out_glacier_store`): GFS land that is not glacier takes the nearest seasonal
  snow, and GFS's glacier points keep GFS's own snow, as in a gfs start.  Before (27 Nov 2026 00Z, 60 km, 6 h) the
  row put 600 kg m-2 on the glacier points and passed the spread on, and 126 cells held more than 500 kg m-2 above
  the gfs start, up to 4,984.
"""
from __future__ import annotations

from ..met_names import met_name
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from woof.hex.gfs_v17_builder import Ozone, Row, leave_out_glacier_store, met_fields, write_met

#: ERA5's four soil layers (HTESSEL), metres: the decode names them ST/SM000007 ... 100289.
ERA5_SOIL_BOUNDS_M = ((0.0, 0.07), (0.07, 0.28), (0.28, 1.0), (1.0, 2.89))
#: The extra ERA5 fields this row reads from the ARCO store when the init's decoded file lacks them:
#: ARCO name -> (output name, declared units, on pressure levels).
ARCO_EXTRAS = {"ozone_mass_mixing_ratio": ("O3MR", "kg kg-1", True),
               "snow_density": ("SNOW_DEN", "kg m-3", False),
               "skin_reservoir_content": ("SKINRES", "m", False)}
ARCO_EPOCH = datetime(1940, 1, 1, tzinfo=timezone.utc)     # the store's first hour (time index 0)
#: ERA5's glacier store, kg m-2: 10 m of water on every glacier point, which the 0.25 degree decode spreads at part
#: strength onto points that are partly glacier.  ERA5's seasonal snow stays far below it: on 27 Nov 2026 00Z its land
#: held 237 points at 300 to 600 kg m-2, 91 at 600 to 1,000, 302 at 1,000 to 2,000, 4,499 at 2,000 to 9,999 (Alaska,
#: the Canadian Arctic, Svalbard, the Karakoram, the Antarctic Peninsula) and 115,939 at 10,000.  At or above this is
#: the store (a point at least a tenth glacier).
ERA5_GLACIER_SWE = 1000.0
SEA, LAND, ICE, MIN_SEAICE = 1, 2, 4, 0.15


def _arco_store() -> str:
    from woof.era5_arco import ARCO_STORE
    return ARCO_STORE


def _offline() -> bool:
    return os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def fetch_arco_extras(valid: datetime, names, out: Path) -> Path:
    """The ERA5 fields ``names`` (keys of ARCO_EXTRAS) at ``valid``, global, through the engine's Rust Zarr reader."""
    from woof import fetch
    from woof.zarr_bridge import extract_regular_zarr
    if _offline():
        raise FileNotFoundError(f"gfs_v17 start from ERA5: {', '.join(names)} come from the ARCO store "
                                f"({_arco_store()}) and WOOF_OFFLINE=1 forbids fetching them")
    fields = [{"source": n, "output": ARCO_EXTRAS[n][0], "units": ARCO_EXTRAS[n][1], "pressure": ARCO_EXTRAS[n][2]}
              for n in names]
    request = {"store": _arco_store(), "times": [valid.strftime("%Y-%m-%dT%H:00:00Z")], "area": [-90, 0, 90, 360],
               "expected_levels_hpa": list(fetch.ERA5_PRESSURE_LEVELS_HPA), "fields": fields}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)     # the reader refuses a file that is there, so a start made again in one folder stopped here
    extract_regular_zarr(request, request_path=out.with_suffix(".request.json"), output=out, progress=lambda _: None)
    return out


def _get(url: str) -> bytes:
    # Fetched again on a transient failure or a body cut short (woof.hex.net_retry); a 404 stops at once.
    from ..net_retry import read_url
    return read_url(url, timeout=120)


def arco_soil_type(valid: datetime, get=_get) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lat, lon, slt) of ERA5's soil texture class (0 = none, 1..7): one chunk of the store's invariant field."""
    import numcodecs
    if _offline():
        raise FileNotFoundError(f"gfs_v17 start from ERA5: the soil texture comes from the ARCO store "
                                f"({_arco_store()}) and WOOF_OFFLINE=1 forbids fetching it")
    store = _arco_store()
    meta = json.loads(get(f"{store}/.zmetadata"))["metadata"]

    def array(name, key):
        info = meta[f"{name}/.zarray"]
        codec = numcodecs.get_codec(info["compressor"])
        data = np.frombuffer(codec.decode(get(f"{store}/{name}/{key}")), dtype=info["dtype"])
        return data.reshape(info["chunks"]).astype(np.float64)
    hour = int((valid - ARCO_EPOCH).total_seconds() // 3600)
    return array("latitude", "0"), array("longitude", "0"), array("soil_type", f"{hour}.0.0")[0]


def on_grid(src_lat, src_lon, data, lat, lon) -> np.ndarray:
    """``data`` (..., ny_src, nx_src) on a regular grid, picked at the points of (lat, lon) that the grid holds
    exactly (same spacing, any order or longitude origin).  Refuses a grid that does not hold them."""
    src_lat, src_lon = np.asarray(src_lat, np.float64), np.asarray(src_lon, np.float64)
    dlat, dlon = src_lat[1] - src_lat[0], src_lon[1] - src_lon[0]
    i = np.rint((np.asarray(lat, np.float64) - src_lat[0]) / dlat).astype(int)
    j = np.rint(((np.asarray(lon, np.float64) - src_lon[0]) % 360.0) / dlon).astype(int) % src_lon.size
    if (i.min() < 0 or i.max() >= src_lat.size or np.abs(src_lat[i] - lat).max() > 1e-4
            or np.abs(((src_lon[j] - lon + 180.0) % 360.0) - 180.0).max() > 1e-4):
        raise ValueError("gfs_v17 start from ERA5: the extra fields are on another grid than the init's decoded file")
    return np.asarray(data)[..., i, :][..., j]


def htessel_knots() -> tuple[dict, int, str]:
    """{ERA5 soil class: (wilting point, field capacity, saturation)}, the fallback class and the citation, from the
    engine's own HTESSEL table."""
    import woof
    path = Path(woof.__file__).resolve().parent / "data" / "hydro" / "init-state-sources.v1.json"
    found = []

    def walk(node):
        if isinstance(node, dict):
            classes = node.get("classes")
            if isinstance(classes, dict) and classes and all(
                    isinstance(v, dict) and {"theta_sat", "theta_cap", "theta_pwp"} <= set(v) for v in classes.values()):
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(json.loads(path.read_text()))
    if len(found) != 1:
        raise ValueError(f"{path}: expected one HTESSEL soil class table, found {len(found)}")
    node = found[0]
    table = {int(k): (v["theta_pwp"], v["theta_cap"], v["theta_sat"]) for k, v in node["classes"].items()}
    return table, int(node.get("fallback_class", 2)), node.get("citation", str(path))


def soil_knots(slt, land) -> tuple[np.ndarray, dict]:
    """(ny, nx, 4) knots [0, wilting, field capacity, saturation] for each land point's ERA5 soil class; a land
    point whose class has no row (ERA5 class 7, or 0 under its glaciers) takes the table's fallback class, and the
    count is reported; water is NaN."""
    table, fallback, citation = htessel_knots()
    slt = np.rint(np.nan_to_num(np.asarray(slt, np.float64), nan=0.0)).astype(int)
    land = np.asarray(land, bool)
    known = np.isin(slt, list(table))
    cls = np.where(known, slt, fallback)
    knots = np.full(slt.shape + (4,), np.nan)
    for k, (pwp, cap, sat) in table.items():
        sel = land & (cls == k)
        knots[sel] = (0.0, pwp, cap, sat)
    info = {"land_points": int(land.sum()), "fallback_class": fallback,
            "land_points_on_fallback": int((land & ~known).sum()), "citation": citation}
    return knots, info


def write_ozone(path: Path, valid: datetime, src_lat, src_lon, levels_hpa, o3) -> Path:
    """ERA5 ozone (nlev, ny, nx) as a WPS intermediate O3MR on isobaric levels, south to north from 0 E."""
    lat, lon = np.asarray(src_lat, np.float64), np.asarray(src_lon, np.float64) % 360.0
    o3 = np.asarray(o3, np.float64)
    if lat[0] > lat[-1]:
        lat, o3 = lat[::-1], o3[:, ::-1, :]
    shift = int(np.argmin(lon))
    lon, o3 = np.roll(lon, -shift), np.roll(o3, -shift, axis=2)
    if not np.all(np.isfinite(o3)) or o3.min() <= 0:
        raise ValueError("gfs_v17 start from ERA5: the ozone has missing or non-positive values")
    return write_met(path, "O3MR", "kg kg-1", "ozone mass mixing ratio, ERA5", valid.strftime("%Y-%m-%d_%H:%M:%S"),
                     np.asarray(levels_hpa, np.float64) * 100.0, float(lat[0]), float(lat[1] - lat[0]),
                     float(lon[0]), float(lon[1] - lon[0]), o3)


def gfs_snow_on_ice(valid, receipt, lat, lon, points, *, remap=None, donor=None):
    """(weasd, snod in m) of GFS's own snow on sea ice at the (lat, lon) grid points ``points`` (bool (ny, nx)),
    from the nearest GFS ice point of the GFS surface analysis the builder also reads; and the donor's file name."""
    from netCDF4 import Dataset
    from woof.hex import gfs_v17_builder as B
    remap = remap or B.remap_masked
    path = (donor or B.gfs_surface_donor(valid, receipt))[0]
    with Dataset(path) as d:
        d.set_auto_mask(False)
        dlat = np.asarray(d["grid_yt"][:], np.float64)
        dlon = np.asarray(d["grid_xt"][:], np.float64)
        if np.ndim(d["lat"]) == 2 and abs(dlat[0]) < 2 and dlat.size > 1 and np.all(np.diff(dlat) == 1):
            dlat, dlon = np.asarray(d["lat"][:, 0], np.float64), np.asarray(d["lon"][0, :], np.float64)
        get = lambda n: np.asarray(d[n][0] if d[n].ndim == 3 else d[n][:], np.float64)
        kind = np.rint(np.nan_to_num(get("land"), nan=0.0)).astype(int)
        gtype = np.where(kind == 1, LAND, np.where(kind == 2, ICE, SEA)).astype(np.uint8)
        weasd, snod = get("weasd"), get("snod")
    iy, ix = np.nonzero(points)
    want = np.full(iy.size, ICE, np.uint8)
    out = []
    for values in (weasd, snod):
        vals, how = remap(np.asarray(lat)[iy], np.asarray(lon)[ix], want, dlat, dlon, gtype, values)
        if (how == 2).any():
            raise ValueError("gfs_v17 start from ERA5: the GFS surface analysis has no sea ice to take snow on ice from")
        out.append(vals)
    return out[0], out[1], Path(path).name


def provide(ctx, *, fetch_extras=fetch_arco_extras, soil_type=arco_soil_type, remap=None, donor=None):
    from netCDF4 import Dataset
    sf = met_fields(ctx, {"tmp2m": "TT", "spfh2m": "SPECHUMD", "snod": None, "cnwat": None})
    if tuple(sf.soil_bounds_m) != ERA5_SOIL_BOUNDS_M:
        raise ValueError(f"gfs_v17 start from ERA5: the decoded soil layers are {sf.soil_bounds_m}, "
                         f"not ERA5's {ERA5_SOIL_BOUNDS_M}")
    land = np.nan_to_num(sf.land_fraction, nan=0.0) >= 0.5
    weasd = np.where(np.isfinite(sf.fields["weasd"]), np.maximum(sf.fields["weasd"], 0.0), np.nan)
    sf.fields["weasd"] = weasd
    # Sea-surface temperature: ERA5 leaves it out at some small inland waters; skin temperature there (see above).
    if "tref" in sf.fields:
        tref = sf.fields["tref"]
        gap = ~land & ~np.isfinite(tref) & np.isfinite(sf.fields["tmpsfc"])
        tref[gap] = sf.fields["tmpsfc"][gap]
        sf.notes.append(f"sea-surface temperature: ERA5's sst; its skin temperature at {int(gap.sum())} water points "
                        "where ERA5 has no sst (small inland waters)")
    # The extra fields: the init's decoded file where it has them (a CDS init decodes snow density), else ARCO.
    have = {r.field for r in ctx.met_records()}
    local = {"snow_density": "SNOW_DEN"}
    wanted = [n for n in ARCO_EXTRAS if not (n in local and local[n] in have)]
    extras = {}
    if wanted:
        path = fetch_extras(ctx.valid, wanted, Path(ctx.workdir) / "era5-arco-extras.nc")
        with Dataset(path) as d:
            d.set_auto_mask(False)
            elat, elon = np.asarray(d["latitude"][:], np.float64), np.asarray(d["longitude"][:], np.float64)
            levels = np.asarray(d["level"][:], np.float64) if "level" in d.variables else None
            for name in wanted:
                out = ARCO_EXTRAS[name][0]
                data = np.asarray(d[out][0], np.float64)
                miss = f"missing__{out}"
                if miss in d.variables:
                    data = np.where(np.asarray(d[miss][0]) != 0, np.nan, data)
                extras[name] = (elat, elon, data)
        sf.notes.append(f"from the ERA5 ARCO store, same hour: {', '.join(wanted)} (the init's decoded file lacks them)")
    if "snow_density" in extras:
        elat, elon, data = extras["snow_density"]
        rho = on_grid(elat, elon, data, sf.lat, sf.lon)
    else:
        rho = ctx.read_met("SNOW_DEN")[2]
        rho[np.abs(rho) > 1e19] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        snod = np.where(weasd > 0, weasd / rho, np.where(np.isfinite(weasd), 0.0, np.nan))
    # Snow where ERA5's land model has none of its own (see above): glaciers, sea ice, open water.
    glacier = land & (np.nan_to_num(weasd, nan=0.0) >= ERA5_GLACIER_SWE)
    sf.fields["weasd"], sf.fields["snod"] = weasd, snod
    margin = leave_out_glacier_store(sf, land, glacier)
    ice =~land & (np.nan_to_num(sf.fields.get("icec", np.zeros_like(weasd)), nan=0.0) >= MIN_SEAICE)
    sea = ~land & ~ice
    weasd[sea], snod[sea] = 0.0, 0.0
    if ice.any():
        weasd[ice], snod[ice], donor_name = gfs_snow_on_ice(ctx.valid, ctx.receipt, sf.lat, sf.lon, ice,
                                                            remap=remap, donor=donor)
        sf.notes.append(f"snow on sea ice: GFS's own, from the nearest GFS ice point of {donor_name}, at "
                        f"{int(ice.sum())} ERA5 ice points (ERA5's sea ice carries no snow)")
    sf.notes.append(f"snow on glaciers: ERA5's fixed 10 m of water left out at {int(glacier.sum())} land points and "
                    f"its spread at {int(margin.sum())} land points beside them (more than GFS's land ceiling within "
                    "1 degree): GFS land that is not glacier takes the nearest seasonal snow, GFS's glaciers keep "
                    "GFS's own")
    sf.fields["weasd"], sf.fields["snod"] = weasd, snod
    elat, elon, data = extras["skin_reservoir_content"]
    sf.fields["cnwat"] = np.maximum(on_grid(elat, elon, data, sf.lat, sf.lon), 0.0) * 1000.0
    elat, elon, o3 = extras["ozone_mass_mixing_ratio"]
    ozone = write_ozone(Path(ctx.workdir) / met_name("O3ERA5", f"{ctx.valid:%Y-%m-%d_%H}"), ctx.valid, elat, elon, levels, o3)
    sf.ozone = Ozone("met", ozone)
    # Soil texture -> HTESSEL knots for the moisture scaling.
    slat, slon, slt = soil_type(ctx.valid)
    sf.soil_knots, info = soil_knots(on_grid(slat, slon, slt, sf.lat, sf.lon), land)
    sf.notes.append(f"soil moisture scaled from HTESSEL's own soils (ERA5 soil texture, {info['citation']}); "
                    f"{info['land_points_on_fallback']} of {info['land_points']} land points have no texture class "
                    f"in that table and use class {info['fallback_class']}")
    return sf


_SUBSTITUTES = {"tisfc": "skin-over-ice", "icetk": "gfs-donor", "sfcr": "gfs-donor", "soil_liquid": "koren-ck0"}

ROWS = {
    "era5": Row(provide=provide, substitutes=dict(_SUBSTITUTES), soil_below="refuse", moisture_scaling="knots",
                about="ERA5 (ARCO): surface and soil from the init's own decoded file; ozone, snow density, canopy "
                      "water and soil texture from the same ERA5 hour"),
    "era5-cds": Row(provide=provide, substitutes=dict(_SUBSTITUTES), soil_below="refuse", moisture_scaling="knots",
                    about="ERA5 (CDS): surface and soil from the init's own decoded file; ozone, canopy water and soil "
                          "texture from the same ERA5 hour in the keyless ARCO copy"),
}
