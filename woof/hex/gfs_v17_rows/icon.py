"""The gfs_v17 start from DWD ICON global (row ``icon``): ICON's own surface and TERRA soil through the shared builder.

ICON's init door remaps the native icosahedral records to a 0.25 degree grid and decodes them with
``Vtable.ICON.rw`` (map source ``dwd``).  This row reads that decoded file (``ctx.met``) and hands the builder:

* skin temperature ``SKINTEMP`` (ICON's T_G: the tile-weighted surface temperature, so over the marginal ice zone it
  mixes ice and open water), the land mask ``LANDSEA`` (FR_LAND flagged at 0.5; lakes are water), sea-ice fraction
  ``SEAICE`` (FR_ICE), snow water ``SNOW`` (W_SNOW, kg m-2, as published: the decoded SNOW / SNOWH density has a
  median of 200 kg m-3 on 4 Dec 2026 00Z, so it is not doubled the way the ncep-gfs rule doubles it), snow depth
  ``SNOWH`` (H_SNOW, m), terrain ``SOILHGT`` (HSURF), 2 m temperature (``TT`` at the surface) and 2 m specific
  humidity from the decoded 2 m ``RH`` with ``TT`` and ``PSFC``;
* TERRA's soil: eight layers 0-1, 1-3, 3-9, 9-27, 27-81, 81-243, 243-729 and 729-2187 cm (the bounds are the icon
  object's own ``soil_layers`` set in ``init-sources.v1.json``), temperature T_SO at each layer's mid-point node
  (``SOILTnnn``) and total water W_SO turned volumetric (``SOILMnnn``, liquid plus ice).  ``nnn`` is the layer's
  thickness in cm, 999 for the deepest;
* the moisture knots of TERRA's soil type at each point (``ICONSOIL``: ICON's own SOILTYP, fetched and decoded by the
  icon object for this row), so the builder can scale moisture by soil type.

What ICON does not give, and what stands in (named in the run's first lines): sea-surface temperature (open-water
skin), ice surface temperature (skin over ice), ice thickness, canopy water and roughness (the GFS surface donor),
frozen-soil liquid (Koren et al. 1999 from total water and temperature), ozone (the suite's own climatology: ICON's
open data has no ozone), and snow on sea ice (the GFS donor's: ICON's sea ice carries no snow, and starting GFS v17's
sea ice bare warmed the Arctic ice skin 1.7 K in 6 h on 4 Dec 2026 00Z).  ICON's glacier snow is the ice sheet's
store, not seasonal snow, so it is left out (on 4 Dec it put up to 5,000 kg m-2 of snow on 19 GFS land cells that
are not glacier).  So is the ice sheet's snow at its margin: ICON land of other soil types within 1 degree of ice-type
land that holds more than GFS's own land snow ceiling (600 kg m-2, the most the GFS analysis holds on any land point,
glacier or not).  On 4 Dec 2026 00Z that was 672 source points, all at ice-sheet and icefield edges (Greenland, the
Canadian Arctic, Svalbard, Novaya Zemlya, Alaska, one on the Antarctic Peninsula); handed over, they put 600 to
1,800 kg m-2 on 13 GFS tundra cells (the GFS analysis: 24 to 70) and up to 5,000 on GFS glacier cells (GFS: 600).  Snow on land whose skin is above
freezing covers only part of the point (a snow surface is never above freezing), so there the snow is the GFS
analysis's (on 4 Dec 2026 00Z: 4,341 source points, 1.9 % of ICON's snow water; handed over, the summer Andes' thin
snow on warm soil cooled the top soil layer 10 to 15 K in the first hour).  Open water holds no snow (ICON's coastal
water points carry their land tile's snow, up to 4,420 kg m-2 on 4 Dec 2026 00Z).

TERRA's soil types 1 (ice) and 2 (rock) hold no soil water (W_SO is 0 at every layer on 121,178 of the 0.25 degree
land points on 4 Dec 2026 00Z, almost all on Antarctica and Greenland).  Their moisture is handed over as missing, so
a GFS land point next to them takes the nearest real soil instead of a soil drier than air-dry.  GFS's own glaciers
(vegetation type 15) are set to ice by the engine's Noah-MP cold start whatever the source says.
"""
from __future__ import annotations

import numpy as np

from woof.hex import gfs_v17_builder as B
from woof.hex.gfs_v17_builder import Row, SourceFields, met_fields, table_rows

#: TERRA's soil water knots by ICON soil type (SOILTYP 1..10): [0, wilting point, field capacity, pore volume],
#: m3 m-3.  From the published TERRA soil-type table (Doms et al. 2011, "A Description of the Nonhydrostatic
#: Regional COSMO Model, Part II: Physical Parameterization", the soil-type table of the TERRA chapter; ICON's TERRA
#: uses the same table).  Types 1 ice, 2 rock, 9 sea water and 10 sea ice hold no soil water: NaN.
TERRA_KNOTS = {
    3: (0.0, 0.042, 0.196, 0.364),   # sand
    4: (0.0, 0.100, 0.260, 0.445),   # sandy loam
    5: (0.0, 0.110, 0.340, 0.455),   # loam
    6: (0.0, 0.185, 0.370, 0.475),   # clay loam
    7: (0.0, 0.257, 0.463, 0.507),   # clay
    8: (0.0, 0.265, 0.763, 0.863),   # peat
}
#: ICON soil types that hold no soil water (ice, rock): their moisture is handed over as missing.
NO_SOIL_WATER = (1, 2)
#: ICON soil type 1: ice (glaciers and ice sheets).  Their snow is the ice sheet, not seasonal snow.
GLACIER = 1
#: 0 degrees C in K: no snow surface is warmer.
FREEZING = 273.15
#: GFS's own land snow ceiling (kg m-2) and how far from ICON's ice-type land its store reaches (degrees): the
#: shared builder's (woof.hex.gfs_v17_builder.leave_out_glacier_store).
GFS_LAND_SNOW_CEILING, ICE_MARGIN_DEG = B.GFS_LAND_SNOW_CEILING, B.ICE_MARGIN_DEG
#: The WPS name the icon object decodes ICON's SOILTYP under (a name no other part of the init reads).
SOIL_TYPE_FIELD = "ICONSOIL"


def soil_layers() -> tuple[tuple[float, float], ...]:
    """TERRA's layers (top, bottom) in metres, from the icon object's ``soil_layers`` set."""
    layers = table_rows()["icon"]["sets"]["soil_layers"]
    return tuple((float(layer["top_m"]), float(layer["bottom_m"])) for layer in layers)


def layer_suffix(top: float, bottom: float) -> str:
    """The decoded name's suffix of a TERRA layer: its thickness in cm, three digits, 999 for anything thicker."""
    return f"{min(int(round((bottom - top) * 100.0)), 999):03d}"


def specific_humidity(rh_percent, t_k, p_pa):
    """2 m specific humidity (kg kg-1) from relative humidity over water (%), temperature (K) and surface pressure
    (Pa): vapour pressure from Bolton's (1980) saturation formula, then q = 0.622 e / (p - 0.378 e)."""
    t_c = np.asarray(t_k, np.float64) - 273.15
    es = 611.2 * np.exp(17.67 * t_c / (t_c + 243.5))
    e = np.clip(np.asarray(rh_percent, np.float64), 0.0, 100.0) / 100.0 * es
    p = np.asarray(p_pa, np.float64)
    return 0.622 * e / (p - 0.378 * e)


def soil_knots(soil_type) -> np.ndarray:
    """(ny, nx, 4) TERRA knots for ICON's soil type at each point; NaN where the type holds no soil water."""
    soil_type = np.rint(np.nan_to_num(np.asarray(soil_type, np.float64), nan=0.0)).astype(int)
    knots = np.full(soil_type.shape + (4,), np.nan)
    for kind, values in TERRA_KNOTS.items():
        knots[soil_type == kind] = values
    return knots


def provide(ctx) -> SourceFields:
    sf = met_fields(ctx, {"tmp2m": "TT"})
    land = np.nan_to_num(sf.land_fraction, nan=0.0) >= 0.5
    _, _, rh = ctx.read_met("RH")
    _, _, t2 = ctx.read_met("TT")
    _, _, ps = ctx.read_met("PSFC")
    sf.fields["spfh2m"] = specific_humidity(rh, t2, ps)
    bounds = soil_layers()
    temperature, moisture = [], []
    for top, bottom in bounds:
        suffix = layer_suffix(top, bottom)
        temperature.append(ctx.read_met(f"SOILT{suffix}")[2])
        moisture.append(ctx.read_met(f"SOILM{suffix}")[2])
    temperature, moisture = np.stack(temperature), np.stack(moisture)
    # The decoded soil is 0 over water (not missing): only land carries soil.
    temperature[:, ~land] = np.nan
    moisture[:, ~land] = np.nan
    _, _, soil_type = ctx.read_met(SOIL_TYPE_FIELD)
    knots = soil_knots(soil_type)
    knots[~land] = np.nan
    no_water = land & np.isin(np.rint(soil_type).astype(int), NO_SOIL_WATER)
    moisture[:, no_water] = np.nan
    sf.soil_bounds_m = bounds
    sf.soil_temperature, sf.soil_moisture, sf.soil_knots = temperature, moisture, knots
    sf.notes.append(f"ICON soil types ice and rock (no soil water) on {int(no_water.sum())} of {int(land.sum())} "
                    "source land points: their moisture is missing, so nearby GFS land takes the nearest real soil;")
    glacier = land & (np.rint(soil_type).astype(int) == GLACIER)
    margin = B.leave_out_glacier_store(sf, land, glacier)
    sf.notes.append(f"ICON glacier snow (soil type ice, {int(glacier.sum())} source land points) is the ice sheet's "
                    "store, not seasonal snow: it is left out, so GFS land beside a glacier takes the nearest "
                    "seasonal snow (GFS's own glaciers keep GFS's own snow, as in a gfs start);")
    sf.notes.append(f"ICON ice-sheet snow at the margin (other soil types within {ICE_MARGIN_DEG:g} degree of ice, more "
                    f"than GFS's land ceiling {GFS_LAND_SNOW_CEILING:g} kg m-2) on {int(margin.sum())} source land points: "
                    "left out the same way;")
    partial_snow_cover(ctx, sf, land)
    no_snow_on_open_water(sf, land)
    snow_on_sea_ice(ctx, sf, land)
    return sf


def gfs_snow_nearest(ctx, sf: SourceFields, points, gfs_type: int):
    """Put the GFS surface donor's own snow (weasd, snod) at ``points``: each takes the nearest GFS point whose
    surface type is ``gfs_type`` (1 land, 2 ice).  Returns (donor file, its hours before the start), or None."""
    from netCDF4 import Dataset
    from scipy.spatial import cKDTree
    from woof.hex.gfs_v17_builder import gfs_surface_donor
    if not points.any():
        return None
    path, offset, _ = gfs_surface_donor(ctx.valid, ctx.receipt)
    with Dataset(path) as d:
        d.set_auto_mask(False)
        get = lambda n: np.asarray(d[n][0] if d[n].ndim == 3 else d[n][:], np.float64)
        kind = np.rint(get("land")) == gfs_type
        glat, glon = np.asarray(d["lat"][:], np.float64), np.asarray(d["lon"][:], np.float64)
        if glat.ndim == 1:
            glat, glon = np.meshgrid(glat, glon, indexing="ij")
        snow = {name: get(name)[kind] for name in ("weasd", "snod")}
    if not kind.any():
        return None

    def xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    lat2, lon2 = np.meshgrid(sf.lat, sf.lon, indexing="ij")
    _, nearest = cKDTree(xyz(glat[kind], glon[kind])).query(xyz(lat2[points], lon2[points]))
    for name in ("weasd", "snod"):
        if name in sf.fields:
            sf.fields[name][points] = snow[name][nearest]
    return path, offset


def partial_snow_cover(ctx, sf: SourceFields, land) -> None:
    """ICON's skin T_G mixes its snow and snow-free tiles, and a snow surface is never above freezing, so land with
    snow whose skin is above freezing is only partly snow-covered: its grid-mean snow lies beside warm bare soil.
    Handed over, GFS v17's Noah-MP lays that snow over the whole column and the warm top soil layer drops 10 to 15 K in
    the first hour (76 GFS land cells over 5 K on 4 Dec 2026 00Z, most in the summer Andes: ICON 4 to 9 kg m-2 of snow
    on 284 to 294 K soil, where the GFS analysis has none).  At those points snow is taken from the GFS surface donor,
    GFS's own analysis of observed snow cover: each takes the snow of the nearest GFS land point."""
    weasd, skin = sf.fields.get("weasd"), sf.fields.get("tmpsfc")
    if weasd is None or skin is None:
        return
    points = land & np.isfinite(weasd) & (weasd > 0.0) & (np.nan_to_num(skin, nan=0.0) > FREEZING)
    got = gfs_snow_nearest(ctx, sf, points, 1)
    if got:
        sf.notes.append(f"snow on land with its skin above freezing (part snow-covered) <- gfs-donor ({got[0].name}, "
                        f"{got[1]:g} h before the start): {int(points.sum())} source land points take the nearest GFS "
                        "land point's snow;")


def no_snow_on_open_water(sf: SourceFields, land) -> None:
    """Open water holds no snow.  ICON's coastal water points (land fraction under 0.5) carry their land tile's snow in
    W_SNOW, glacier store included: on 4 Dec 2026 00Z, 3,323 open-water points held snow, up to 4,420 kg m-2, and put up
    to 1,935 kg m-2 on GFS sea cells along Antarctica in the start (GFS: 0), seen on the 0 h snow map."""
    from woof.hex.gfs_v17_builder import MIN_SEAICE
    ice = (~land) & (np.nan_to_num(sf.fields.get("icec", np.zeros_like(sf.land_fraction)), nan=0.0) >= MIN_SEAICE)
    water = (~land) & (~ice)
    for name in ("weasd", "snod"):
        if name in sf.fields:
            sf.fields[name][water] = 0.0
    sf.notes.append(f"open water holds no snow: ICON's land-tile snow on {int(water.sum())} open-water points set to 0;")


def snow_on_sea_ice(ctx, sf: SourceFields, land) -> None:
    """ICON's sea ice carries no snow, so its W_SNOW and H_SNOW are about 0 over sea ice. Handing that over
    starts GFS v17's sea ice bare: on 4 Dec 2026 00Z the Arctic ice skin warmed 1.7 K in 6 h (the GFS start
    cooled 1.4 K), with 4.7 kg m-2 of snow on the ice against the GFS analysis's 41. Snow on sea ice is therefore taken
    from the GFS surface donor: each ICON ice point takes the snow of the nearest GFS ice point."""
    from woof.hex.gfs_v17_builder import MIN_SEAICE
    ice = (~land) & (np.nan_to_num(sf.fields.get("icec", np.zeros_like(sf.land_fraction)), nan=0.0) >= MIN_SEAICE)
    got = gfs_snow_nearest(ctx, sf, ice, 2)
    if got:
        sf.notes.append(f"snow on sea ice <- gfs-donor ({got[0].name}, {got[1]:g} h before the start): ICON's sea ice "
                        f"carries no snow; {int(ice.sum())} source ice points take the nearest GFS ice point's snow;")

ROWS = {
    "icon": Row(provide=provide,
                substitutes={"tref": "skin-over-water", "tisfc": "skin-over-ice", "icetk": "gfs-donor",
                             "cnwat": "gfs-donor", "sfcr": "gfs-donor", "soil_liquid": "koren-ck0",
                             "ozone": "ozone-climatology"},
                about="DWD ICON global: T_G skin, FR_ICE, W_SNOW/H_SNOW, 2 m T and humidity, TERRA's eight soil "
                      "layers with moisture scaled from TERRA's soil-type knots"),
}
