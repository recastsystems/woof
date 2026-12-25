"""The gfs_v17 start from any init source: one table-driven builder (contract: GFS-V17-EVERY-SOURCE CONTRACT.md).

The engine's start program (``woof.gfs_v17_start``) reads two inputs: a surface donor shaped like the GFS surface
analysis (``gfs.tHHz.sfcanl.nc``: 1-D ``grid_yt``/``grid_xt`` and the sfcanl's variables) and ozone (O3MR on isobaric
levels, a WPS intermediate or a GRIB2 file).  The gfs and gfs-rrfs sources hand it the real GFS files (their row is
``passthrough``; :mod:`woof.hex.gfs_v17_start` does that exactly as before).  Every other source is a row in its own
file under :mod:`woof.hex.gfs_v17_rows`, named by the ``gfs_v17_start`` column of ``data/init-sources.v1.json``; the
row hands this builder the fields it has (:class:`SourceFields`) and names a substitute for each one it lacks.  The
builder then, on one path for every source:

* takes the GFS surface donor of the start time (the GFS sfcanl, NOAA's public bucket) for GFS's fixed land fields
  and for the fields the row names ``gfs-donor``;
* remaps the source's fields onto the donor's grid by surface type on the card (the engine's own
  ``remap_gauss_masked`` kernel: bilinear among points of the same type, else the nearest point of that type);
* puts the source's soil layers on GFS's four by depth overlap and scales soil moisture by soil type
  (:func:`woof.hex.cycle.soil_wetness.remap_relative_wetness`, the source model's knots to Noah-MP STATSGO's);
* applies the named substitutes and writes ozone from the source or from the suite's own ozone climatology;
* keeps GFS's own snow water and depth on GFS's glacier points (vegetation type 15), as the gfs start has them,
  whatever the source holds there, and never hands a source's glacier store to GFS land that is not glacier (a row
  marks its land-ice points with :func:`leave_out_glacier_store`);
* says what it used in the run's first lines and in ``<physics-init>.gfs_v17_sources.json``.

Nothing is filled silently: a field the row neither provides nor names a substitute for stops the start, naming it.
"""
from __future__ import annotations

from .met_names import met_name
import importlib
import json
import math
import os
import shutil
import struct
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

SCHEMA = "gpuwm-hex.gfs-v17-sources/v1"
CONTRACT_VERSION = 1

#: GFS's four soil layers (top, bottom) in metres: the Noah / Noah-MP layers GFS v17 runs (lsoil_lsm 4).
GFS_SOIL_BOUNDS_M = ((0.0, 0.1), (0.1, 0.4), (0.4, 1.0), (1.0, 2.0))
#: GFS v17's min_seaice: a water point is ice at this concentration or more (the engine uses the same value).
MIN_SEAICE = 0.15
#: Snow density (kg m-3) giving a depth to snow water that has none (the ecmwf row's documented fallback).
FALLBACK_SNOW_DENSITY = 100.0
#: GFS's permanent land ice: IGBP vegetation type 15 in the GFS surface analysis (the engine's Noah-MP ISICE).
GFS_LAND_ICE = 15
#: Snow fields a GFS glacier point keeps from the GFS surface donor whatever the source holds there.  THE BREAKAGE
#: THIS PREVENTS (27 Nov 2026 00Z, 60 km, 6 h): sources that store their land ice as snow water (ERA5 and IFS 10 m,
#: ICON's ice sheet) put up to 4,984 kg m-2 more snow than the gfs start on 126 cells (era5), 8 (ifs), 2 (icon).
GLACIER_KEEPS_DONOR = ("weasd", "snod")
#: GFS's own land snow ceiling, kg m-2: the most snow water the GFS analysis holds on any land point (its glacier
#: points and its deepest seasonal snow both read 600 in the GFS start of 4 Dec 2026 00Z).  More than this beside a
#: source's land ice is the ice's store spilling past the source's ice mask.
GFS_LAND_SNOW_CEILING = 600.0
#: How far from a source's land ice that store reaches into its other land, degrees: a 0.25 degree decode mixes the
#: native cells around each point, so the ice's 10 m of water reaches the points next to it at part strength.  On
#: ICON 4 Dec 2026 00Z, 0.5 degree held 660 of 672 such points and 1 degree all of them.
ICE_MARGIN_DEG = 1.0
#: The GFS surface donor may be at most this many hours before the start (GFS cycles every 6 h).
DONOR_MAX_OFFSET_H = 6
DONOR_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{yyyymmdd}/{hh}/atmos/gfs.t{hh}z.sfcanl.nc"
#: The first cycle whose surface analysis NOAA's bucket keeps as netCDF (GFS v16's first cycle; the bucket's older
#: cycles hold GFS v15's nemsio files, which nothing here reads).  Checked 4 Dec 2026: 2021-03-22 12Z is there,
#: 2021-03-20 00Z and 2021-02-01 00Z are not.
DONOR_FIRST = datetime(2021, 3, 22, 12, tzinfo=timezone.utc)
#: A start before DONOR_FIRST takes the donor of the same month, day and hour from the nearest year the bucket holds
#: (its fixed land fields, monthly vegetation, albedos and tg3 are climatology), trying at most this many years.
DONOR_OTHER_YEARS = 12
#: The NSST profile of a donor from another year is not this day's: it is set to GFS's NSST cold start
#: (nstf_name(2) = 1; woof.ocean.nsst.cold_start: no warm layer, no cool skin, xz = z_w_max = 20 m, the rest 0),
#: and the previous step's precipitation diagnostics to none.  sfcanl names.
NSST_COLD_START = {"xt": 0.0, "xs": 0.0, "xu": 0.0, "xv": 0.0, "xz": 20.0, "zm": 0.0, "xtts": 0.0, "xzts": 0.0,
                   "dtcool": 0.0, "zc": 0.0, "c0": 0.0, "cd": 0.0, "w0": 0.0, "wd": 0.0, "dconv": 0.0, "ifd": 0.0,
                   "qrain": 0.0, "tprcp": 0.0, "crain": 0.0}

SEA, LAND, ICE = 1, 2, 4   # surface-type bits, as the engine's kernel reads them (1 << slmsk)

#: State the row should provide: name -> (units, surface class of the remap, substitute rules it may name).
#: The names are the GFS surface analysis's own.  Classes: own (the donor point's own type), land, water (sea or
#: ice), ice, any.
STATE_FIELDS = {
    "tmpsfc": ("K", "own", ()),
    "icec": ("1", "water", ("gfs-donor",)),
    "tref": ("K", "water", ("skin-over-water",)),
    "tisfc": ("K", "ice", ("skin-over-ice",)),
    "icetk": ("m", "ice", ("gfs-donor",)),
    "weasd": ("kg m-2", "own", ()),
    "snod": ("m", "own", ("snow-density", "gfs-donor")),
    "cnwat": ("kg m-2", "land", ("gfs-donor",)),
    "orog": ("m", "any", ("gfs-donor",)),
    "tmp2m": ("K", "own", ("gfs-donor",)),
    "spfh2m": ("kg kg-1", "own", ("gfs-donor",)),
    "sfcr": ("m", "own", ("gfs-donor",)),
}
#: Layered and special state: the soil and ozone.  soil_liquid and ozone have substitutes; the others are required.
LAYERED_FIELDS = {
    "soil_temperature": ("K", ()),
    "soil_moisture": ("m3 m-3", ()),
    "soil_liquid": ("m3 m-3", ("koren-ck0",)),
    "ozone": ("kg kg-1", ("ozone-climatology",)),
}
#: Always from the GFS surface donor unless the row provides them itself: GFS's fixed climatology and its own model
#: diagnostics, which no other centre's analysis carries.
DONOR_FIELDS = ("vtype", "sotyp", "sltyp", "veg", "shdmin", "shdmax", "snoalb", "alvsf", "alvwf", "alnsf", "alnwf",
                "facsf", "facwf", "tg3",
                "zc", "c0", "cd", "w0", "wd", "xt", "xs", "xu", "xv", "xz", "xtts", "xzts", "dconv", "dtcool", "qrain",
                "f10m", "ffmm", "ffhh", "fricv", "tprcp", "crain")
#: Donor fields that live on ice points (ice-layer temperatures in soilt1/soilt2 and the ice fields): a point that
#: becomes ice takes them from the nearest GFS ice point.
ICE_DONOR_FIELDS = ("icetk", "tisfc", "soilt1", "soilt2")
#: Donor fields read on each point's own surface type: a water point whose type changed (sea to ice or ice to sea)
#: takes them from the nearest GFS point of its new type. THE BREAKAGE THIS PREVENTS (4 Dec, 60 km self-check): water
#: that was ice in the GFS analysis but sea in the source kept the ice roughness, 0.01 m, as sea roughness on 5,396
#: cells (GFS's own sea roughness there is at most 0.0025 m).
OWN_DONOR_FIELDS = ("sfcr", "tmp2m", "spfh2m", "f10m", "ffmm", "ffhh", "fricv", "tprcp", "crain",
                    "alvsf", "alvwf", "alnsf", "alnwf", "facsf", "facwf")
SUBSTITUTE_RULES = ("gfs-donor", "skin-over-water", "skin-over-ice", "snow-density", "koren-ck0", "ozone-climatology")


class SourceRowMissing(ValueError):
    """The source has no gfs_v17 row yet."""


def leave_out_glacier_store(sf: "SourceFields", land, glacier) -> np.ndarray:
    """A source's land ice holds the ice as snow water (ERA5 and IFS put 10 m of water on every glacier point; ICON's
    ice sheet carries its store in W_SNOW): a land-model convention, not seasonal snow, and not what GFS v17's land
    model holds on a glacier.  Mark it missing in ``sf.fields`` (weasd, snod) at the ``glacier`` points and at land
    within ``ICE_MARGIN_DEG`` of them holding more than ``GFS_LAND_SNOW_CEILING``, so GFS land that is not glacier
    takes the nearest seasonal snow, and GFS's glaciers keep GFS's own (:func:`build_donor`).  Returns the margin
    points left out (the glacier points are ``glacier`` itself)."""
    from scipy.ndimage import maximum_filter
    land, glacier = np.asarray(land, bool), np.asarray(glacier, bool) & np.asarray(land, bool)
    lat, lon = np.asarray(sf.lat, np.float64), np.asarray(sf.lon, np.float64)
    step = min(abs(lat[1] - lat[0]) if lat.size > 1 else 180.0, abs(lon[1] - lon[0]) if lon.size > 1 else 360.0)
    reach = int(np.ceil(ICE_MARGIN_DEG / step - 1e-9))
    near = maximum_filter(glacier.astype(np.uint8), size=2 * reach + 1, mode=("nearest", "wrap")) > 0
    weasd = sf.fields.get("weasd")
    margin = np.zeros_like(near)
    if weasd is not None:
        margin = land & ~glacier & near & (np.nan_to_num(weasd, nan=0.0) > GFS_LAND_SNOW_CEILING)
    for name in ("weasd", "snod"):
        if name in sf.fields:
            sf.fields[name][glacier | margin] = np.nan
    return margin


@dataclass(frozen=True)
class Ozone:
    """Where the source's ozone is: ``kind`` "met" (WPS intermediate with O3MR on isobaric levels) or "grib"
    (GRIB2 holding O3MR records the engine decodes)."""
    kind: str
    path: Path

    def __post_init__(self):
        if self.kind not in ("met", "grib"):
            raise ValueError(f"Ozone kind must be 'met' or 'grib', not {self.kind!r}")


@dataclass
class SourceFields:
    """What a source hands the builder: its fields on its own regular lat-lon grid, in the contract's units."""
    lat: np.ndarray                      # (ny,) degrees, either order
    lon: np.ndarray                      # (nx,) degrees, regular, global (step 360/nx)
    land_fraction: np.ndarray            # (ny, nx), land where >= 0.5
    fields: dict = field(default_factory=dict)        # name -> (ny, nx) float64, NaN where missing
    soil_bounds_m: tuple = ()                         # ((top, bottom), ...) metres, positive down
    soil_temperature: np.ndarray | None = None        # (nl, ny, nx) K
    soil_moisture: np.ndarray | None = None           # (nl, ny, nx) m3 m-3, liquid + frozen
    soil_liquid: np.ndarray | None = None             # (nl, ny, nx) m3 m-3
    soil_knots: np.ndarray | None = None              # (ny, nx, 4): 0, wilting, reference, saturation (m3 m-3)
    ozone: Ozone | None = None
    notes: list = field(default_factory=list)         # lines the row wants in the first lines

    def check(self) -> None:
        lat, lon = np.asarray(self.lat, np.float64), np.asarray(self.lon, np.float64)
        if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
            raise ValueError("SourceFields: lat and lon must be 1-D with at least two points")
        step = np.diff(lon)
        if not np.allclose(step, 360.0 / lon.size, rtol=0, atol=1e-6 * 360.0):
            raise ValueError(f"SourceFields: lon must be regular and global (step 360/{lon.size}); "
                             f"steps run {step.min():.6f} to {step.max():.6f}")
        shape = (lat.size, lon.size)
        if np.shape(self.land_fraction) != shape:
            raise ValueError(f"SourceFields: land_fraction has shape {np.shape(self.land_fraction)}, grid is {shape}")
        for name, data in self.fields.items():
            if name not in STATE_FIELDS and name not in DONOR_FIELDS:
                raise ValueError(f"SourceFields: {name!r} is not a contract field")
            if np.shape(data) != shape:
                raise ValueError(f"SourceFields: {name} has shape {np.shape(data)}, grid is {shape}")
        nl = len(self.soil_bounds_m)
        for name in ("soil_temperature", "soil_moisture", "soil_liquid"):
            data = getattr(self, name)
            if data is not None and np.shape(data) != (nl,) + shape:
                raise ValueError(f"SourceFields: {name} has shape {np.shape(data)}, expected {(nl,) + shape}")
        if self.soil_knots is not None and np.shape(self.soil_knots) != shape + (4,):
            raise ValueError(f"SourceFields: soil_knots has shape {np.shape(self.soil_knots)}, expected {shape + (4,)}")
        for top, bottom in self.soil_bounds_m:
            if not (0.0 <= top < bottom):
                raise ValueError(f"SourceFields: soil layer ({top}, {bottom}) m is not top < bottom, positive down")


@dataclass(frozen=True)
class Row:
    """One source's row.  ``provide(ctx) -> SourceFields``; ``substitutes`` names the rule for every contract field
    the source lacks; ``soil_below`` says what fills GFS soil depth below the source's deepest layer ("refuse",
    "hold-deepest", "gfs-donor"); ``moisture_scaling`` "knots" (needs soil_knots) or "none"."""
    provide: Callable | None = None
    substitutes: dict = field(default_factory=dict)
    soil_below: str = "refuse"
    moisture_scaling: str = "knots"
    snow_density: float | None = None     # kg m-3, for substitutes["snod"] == "snow-density"
    snow_density_reference: str = ""
    passthrough: bool = False             # the GFS analysis itself (gfs, gfs-rrfs): woof.hex.gfs_v17_start's own path
    about: str = ""

    def __post_init__(self):
        if self.passthrough:
            return
        if self.provide is None:
            raise ValueError("a gfs_v17 row needs provide(ctx) unless it is passthrough")
        for name, rule in self.substitutes.items():
            allowed = STATE_FIELDS.get(name, (None, None, ()))[2] or LAYERED_FIELDS.get(name, (None, ()))[1]
            if rule not in allowed:
                raise ValueError(f"substitute {rule!r} for {name!r} is not offered (allowed: {allowed or 'none'})")
        if self.soil_below not in ("refuse", "hold-deepest", "gfs-donor"):
            raise ValueError(f"soil_below must be refuse, hold-deepest or gfs-donor, not {self.soil_below!r}")
        if self.moisture_scaling not in ("knots", "none"):
            raise ValueError(f"moisture_scaling must be knots or none, not {self.moisture_scaling!r}")
        if self.substitutes.get("snod") == "snow-density" and not (self.snow_density and self.snow_density_reference):
            raise ValueError("substitute snow-density needs snow_density (kg m-3) and snow_density_reference")


# ------------------------------------------------------------------------------------------------ the table
def table_rows() -> dict:
    from .init_sources import load_table
    return {row["id"]: row for row in load_table()["sources"]}


def canonical_source(source: str, table: dict | None = None) -> str:
    """The row id a source name stands for: itself, or the row that lists it among its other names.

    THE BREAKAGE THIS PREVENTS (0.7.14): ``global --source ecmwf`` was not found here, where ``--source ifs`` was, so
    the same globe from the same analysis ran convection_permitting under one name and gfs_v17 under the other."""
    from .init_sources import _norm
    table = table if table is not None else table_rows()
    if source in table:
        return source
    wanted = _norm(str(source))
    return next((name for name, row in table.items()
                 if wanted in {_norm(word) for word in (name, *(row.get("aliases") or ()))}), source)


def row_for(source: str, table: dict | None = None) -> Row:
    """The gfs_v17 row of ``source``, from the file its ``gfs_v17_start`` column names."""
    table = table if table is not None else table_rows()
    source = canonical_source(source, table)
    entry = table.get(source)
    if entry is None:
        raise SourceRowMissing(f"the gfs_v17 start: {source!r} is not a row of init-sources.v1.json")
    column = entry.get("gfs_v17_start") or {}
    module_name = column.get("row")
    if not module_name:
        raise SourceRowMissing(f"the gfs_v17 start has no row for source {source!r}: "
                               f"{column.get('why') or 'its gfs_v17_start column names none'}")
    try:
        module = importlib.import_module(f"woof.hex.gfs_v17_rows.{module_name}")
    except ModuleNotFoundError as error:
        if error.name != f"woof.hex.gfs_v17_rows.{module_name}":
            raise
        raise SourceRowMissing(f"the gfs_v17 start has no row for source {source!r} yet "
                               f"(woof/hex/gfs_v17_rows/{module_name}.py is not in this build)") from None
    rows = getattr(module, "ROWS", {})
    if source not in rows:
        raise SourceRowMissing(f"woof/hex/gfs_v17_rows/{module_name}.py has no row for source {source!r}")
    return rows[source]


# ------------------------------------------------------------------------------------------------ WPS intermediate
@dataclass(frozen=True)
class MetRecord:
    field: str
    level: float
    units: str
    nx: int
    ny: int
    iproj: int
    geo: tuple          # (lat0, lon0, dlat, dlon) for iproj 0; raw proj floats otherwise
    offset: int         # byte offset of the slab's body
    endian: str


def met_records(path) -> list[MetRecord]:
    """Every record of a WPS intermediate file (version 5), without reading the slabs."""
    out = []
    with open(path, "rb") as fh:
        head = fh.read(4)
        if len(head) < 4:
            raise ValueError(f"{path}: empty WPS intermediate")
        endian = ">" if struct.unpack(">i", head)[0] == 4 else "<"
        fh.seek(0)

        def record(read=True):
            marker = fh.read(4)
            if len(marker) < 4:
                return None, None
            (size,) = struct.unpack(endian + "i", marker)
            at = fh.tell()
            body = fh.read(size) if read else fh.seek(size, 1)
            fh.read(4)
            return (body if read else None), at

        while True:
            version, _ = record()
            if version is None:
                break
            h, _ = record()
            name = h[60:69].decode().strip()
            units = h[69:94].decode().strip()
            xlvl = struct.unpack(endian + "f", h[140:144])[0]
            nx, ny, iproj = struct.unpack(endian + "3i", h[-12:])
            p, _ = record()
            geo = struct.unpack(endian + "4f", p[8:24]) if iproj == 0 else tuple(
                struct.unpack(endian + f"{(len(p) - 8) // 4}f", p[8:8 + 4 * ((len(p) - 8) // 4)]))
            record()  # is_wind_grid_rel
            _, at = record(read=False)
            out.append(MetRecord(name, float(xlvl), units, nx, ny, iproj, tuple(float(g) for g in geo), at, endian))
    return out


def read_met_slab(path, rec: MetRecord) -> np.ndarray:
    with open(path, "rb") as fh:
        fh.seek(rec.offset)
        data = np.frombuffer(fh.read(4 * rec.nx * rec.ny), dtype=rec.endian + "f4")
    return data.reshape(rec.ny, rec.nx).astype(np.float64)


def met_grid(rec: MetRecord) -> tuple[np.ndarray, np.ndarray]:
    """(lat (ny,), lon (nx,)) degrees of a lat-lon (projection 0) record."""
    if rec.iproj != 0:
        raise ValueError(f"{rec.field}: projection {rec.iproj}; the gfs_v17 builder reads lat-lon records "
                         "(a row on another grid hands over its own lat-lon fields)")
    lat0, lon0, dlat, dlon = rec.geo
    return lat0 + dlat * np.arange(rec.ny), lon0 + dlon * np.arange(rec.nx)


def write_met(path, field_name: str, units: str, desc: str, hdate: str, levels_pa, lat0: float, dlat: float,
              lon0: float, dlon: float, slabs: np.ndarray, map_source: str = "woof hex gfs_v17") -> Path:
    """A WPS intermediate (version 5, big-endian, lat-lon) holding one field on ``levels_pa``; ``slabs`` (nlev, ny, nx)."""
    slabs = np.asarray(slabs, dtype=">f4")
    nlev, ny, nx = slabs.shape
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")

    def rec(fh, body: bytes):
        fh.write(struct.pack(">i", len(body)))
        fh.write(body)
        fh.write(struct.pack(">i", len(body)))

    try:
        with open(tmp, "wb") as fh:
            for k in range(nlev):
                rec(fh, struct.pack(">i", 5))
                rec(fh, hdate.ljust(24)[:24].encode() + struct.pack(">f", 0.0) + map_source.ljust(32)[:32].encode()
                    + field_name.ljust(9)[:9].encode() + units.ljust(25)[:25].encode() + desc.ljust(46)[:46].encode()
                    + struct.pack(">f", float(levels_pa[k])) + struct.pack(">3i", nx, ny, 0))
                rec(fh, b"SWCORNER" + struct.pack(">5f", lat0, lon0, dlat, dlon, 6367.47))
                rec(fh, struct.pack(">i", 0))
                rec(fh, slabs[k].tobytes())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# ------------------------------------------------------------------------------------------------ context
@dataclass
class Context:
    """What a row's provide() is given."""
    source: str
    receipt: dict
    init: Path
    met: Path | None
    valid: datetime
    workdir: Path
    say: Callable = print
    _records: list | None = None

    def met_records(self) -> list[MetRecord]:
        if self.met is None:
            raise ValueError(f"the init of source {self.source!r} records no decoded WPS intermediate")
        if self._records is None:
            self._records = met_records(self.met)
        return self._records

    def read_met(self, field_name: str, level: float = 200100.0):
        """(lat, lon, data) of one record of the init's decoded WPS intermediate; level 200100 is the surface."""
        for rec in self.met_records():
            if rec.field == field_name and abs(rec.level - level) < 1e-3:
                lat, lon = met_grid(rec)
                return lat, lon, read_met_slab(self.met, rec)
        raise KeyError(f"{self.met}: no {field_name} at level {level:g}")


#: Standard WPS names for the contract fields (the init door's decoders write these for every source).
MET_DEFAULTS = {"tmpsfc": "SKINTEMP", "land_fraction": "LANDSEA", "icec": "SEAICE", "tref": "SST", "weasd": "SNOW",
                "snod": "SNOWH", "cnwat": "CANWAT", "orog": "SOILHGT"}


def _soil_pairs(records, prefix: str) -> list[tuple[float, float, MetRecord]]:
    """WPS soil records ``<prefix><top cm 3 digits><bottom cm 3 digits>`` (e.g. ST000010), shallow first."""
    out = []
    for rec in records:
        name = rec.field
        if name.startswith(prefix) and len(name) == len(prefix) + 6 and name[len(prefix):].isdigit():
            top, bottom = int(name[len(prefix):len(prefix) + 3]), int(name[len(prefix) + 3:])
            if bottom > top:
                out.append((top / 100.0, bottom / 100.0, rec))
    return sorted(out, key=lambda t: t[0])


def met_fields(ctx: Context, mapping: dict | None = None, *, soil_prefixes=("ST", "SM"), ozone="O3MR",
               snow_scale: float = 1.0) -> SourceFields:
    """The shared reader: the contract fields from the init's own decoded WPS intermediate (standard WPS names,
    overridable by ``mapping``: contract name -> WPS name, or None to skip).  Fields absent from the file are left
    out (the row names their substitutes).  Soil: the ``ST``/``SM`` depth pairs; ozone: O3MR on isobaric levels.

    ``snow_scale`` multiplies the decoded SNOW to give the snow water equivalent: the ncep-gfs decode rule writes
    SNOW as twice the analysis weasd (measured 4 Dec on GFS 3 Dec 00Z: median ratio 2.000 over 21,968 snow points
    against the same cycle's sfcanl), so a row decoded with that rule passes 0.5."""
    names = dict(MET_DEFAULTS)
    names.update(mapping or {})
    records = ctx.met_records()
    surface = {r.field: r for r in records if abs(r.level - 200100.0) < 1e-3}
    land_name = names["land_fraction"]
    if land_name not in surface:
        raise ValueError(f"{ctx.met}: no {land_name} (the source's land-sea mask), which the gfs_v17 builder needs")
    ref = surface[land_name]
    lat, lon = met_grid(ref)
    fields = {}
    for contract, wps in names.items():
        if contract == "land_fraction" or not wps or wps not in surface:
            continue
        rec = surface[wps]
        if (rec.nx, rec.ny, rec.geo) != (ref.nx, ref.ny, ref.geo):
            raise ValueError(f"{ctx.met}: {wps} is on another grid than {land_name}")
        data = read_met_slab(ctx.met, rec)
        data[np.abs(data) > 1e19] = np.nan
        fields[contract] = data * snow_scale if contract == "weasd" else data
    sf = SourceFields(lat=lat, lon=lon, land_fraction=read_met_slab(ctx.met, ref), fields=fields)
    st, sm = (_soil_pairs(records, p) for p in soil_prefixes)
    if st or sm:
        bounds_t = [(a, b) for a, b, _ in st]
        bounds_m = [(a, b) for a, b, _ in sm]
        if bounds_t != bounds_m:
            raise ValueError(f"{ctx.met}: soil temperature layers {bounds_t} differ from moisture layers {bounds_m}")
        sf.soil_bounds_m = tuple(bounds_t)

        def stack(pairs):
            arr = np.stack([read_met_slab(ctx.met, r) for _, _, r in pairs])
            arr[np.abs(arr) > 1e19] = np.nan
            return arr
        sf.soil_temperature, sf.soil_moisture = stack(st), stack(sm)
    if ozone and any(r.field == ozone and r.level < 200000.0 for r in records):
        if ozone != "O3MR":
            raise ValueError("the engine reads ozone as O3MR; decode the source's ozone under that WPS name")
        sf.ozone = Ozone("met", Path(ctx.met))
    return sf


# ------------------------------------------------------------------------------------------------ soil
def soil_layer_weights(src_bounds, tgt_bounds=GFS_SOIL_BOUNDS_M, below: str = "refuse"):
    """(weights (ntgt, nsrc), donor_layers): each target layer as the depth-overlap mean of the source layers.
    Depth below the deepest source layer: ``refuse`` stops, ``hold-deepest`` gives it to the deepest source layer,
    ``gfs-donor`` leaves it to the donor (returned in donor_layers as the uncovered fraction of each target layer)."""
    src = [(float(a), float(b)) for a, b in src_bounds]
    if not src:
        raise ValueError("the source has no soil layers")
    if abs(src[0][0]) > 1e-9:
        raise ValueError(f"the source's soil starts at {src[0][0]} m, not at the surface")
    for (a0, b0), (a1, b1) in zip(src, src[1:]):
        if abs(b0 - a1) > 1e-9:
            raise ValueError(f"the source's soil layers are not contiguous: ({a0}, {b0}) then ({a1}, {b1})")
    deepest = src[-1][1]
    w = np.zeros((len(tgt_bounds), len(src)))
    donor = np.zeros(len(tgt_bounds))
    for i, (ta, tb) in enumerate(tgt_bounds):
        for j, (sa, sb) in enumerate(src):
            w[i, j] = max(0.0, min(tb, sb) - max(ta, sa))
        missing = max(0.0, tb - max(ta, deepest))
        if missing > 1e-12:
            if below == "refuse":
                raise ValueError(f"the source's soil ends at {deepest} m; GFS's layer {ta}-{tb} m reaches {tb} m "
                                 "(the row's soil_below is refuse)")
            if below == "hold-deepest":
                w[i, -1] += missing
            elif below == "gfs-donor":
                donor[i] = missing / (tb - ta)
            else:
                raise ValueError(f"soil_below {below!r}")
        w[i] /= (tb - ta)
    return w, donor


def koren_liquid(smc, stc, bexp, smcmax, psisat):
    """Liquid soil water of frozen soil: Noah's explicit form (Koren et al. 1999, CK = 0), the supercooled liquid
    water a soil of this type holds at this temperature, never more than its total water; unfrozen soil is all
    liquid.  psisat is the saturated matric potential magnitude (m), positive."""
    smc, stc = np.asarray(smc, np.float64), np.asarray(stc, np.float64)
    hlice, grav, t0 = 3.335e5, 9.81, 273.15
    frozen = stc < t0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = (hlice / (grav * (-np.asarray(psisat, np.float64)))) * ((stc - t0) / stc)
        fk = np.power(ratio, -1.0 / np.asarray(bexp, np.float64)) * np.asarray(smcmax, np.float64)
    fk = np.maximum(np.nan_to_num(fk, nan=0.02, posinf=0.02), 0.02)
    return np.where(frozen, np.minimum(fk, smc), smc)


def noahmp_soil_table(path) -> dict:
    """STATSGO soil parameters by type (index 0 = type 1) from the engine's noahmptable.tbl: knots [0, WLTSMC,
    REFSMC, MAXSMC] and BB, SATPSI for the frozen-soil liquid."""
    import re
    text = Path(path).read_text()
    m = re.search(r"&noahmp_soil_stas_parameters(.*?)\n\s*/", text, re.S | re.I)
    if not m:
        raise ValueError(f"{path}: no noahmp_soil_stas_parameters group")
    body = "\n".join(line.split("!")[0] for line in m.group(1).splitlines())
    vals = {}
    for km in re.finditer(r"([A-Za-z_]\w*)\s*=\s*(.*?)(?=(?:[A-Za-z_]\w*\s*=)|\Z)", body, re.S):
        vals[km.group(1).upper()] = [float(t.replace("d", "e").replace("D", "e"))
                                     for t in re.split(r"[,\s]+", km.group(2).strip()) if t]
    n = len(vals["MAXSMC"])
    knots = np.zeros((n, 4))
    knots[:, 1], knots[:, 2], knots[:, 3] = vals["WLTSMC"][:n], vals["REFSMC"][:n], vals["MAXSMC"][:n]
    return {"knots": knots, "bexp": np.array(vals["BB"][:n]), "psisat": np.array(vals["SATPSI"][:n])}


# ------------------------------------------------------------------------------------------------ ozone climatology
def ozone_climatology_met(valid: datetime, out: Path) -> tuple[Path, dict]:
    """The suite's ozone climatology as O3MR on isobaric levels: coefficient 6 (the climatological ozone mixing
    ratio the scheme relaxes toward) of ``ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77``, the photochemistry's own
    forcing file, at ``valid`` by the scheme's own time rule (gfs_rjday, bracketing months), on a 1 degree grid."""
    from woof.core import gfs_photochem as gp
    from woof.core.gfs_radiation_fix import resolve_photochem_file
    path = Path(resolve_photochem_file(gp.OZONE_FORCING))
    forcing = gp.read_forcing(path)
    if forcing.ncf != 6:
        raise ValueError(f"{path}: {forcing.ncf} coefficients, the 2015 ozone forcing has 6")
    _, n1, n2, tx1, tx2 = gp.time_indices(forcing, gp.gfs_rjday(valid))
    prof = tx1 * forcing.data[n1 - 1, 5] + tx2 * forcing.data[n2 - 1, 5]     # (nlev, nlat)
    lat_f = np.asarray(forcing.lat, np.float64)
    order = np.argsort(lat_f)
    lat = np.arange(-90.0, 90.0 + 0.5, 1.0)
    lon = np.arange(0.0, 360.0, 1.0)
    slabs = np.empty((forcing.nlev, lat.size, lon.size))
    for k in range(forcing.nlev):
        slabs[k] = np.interp(lat, lat_f[order], prof[k][order])[:, None]
    levels_pa = np.asarray(forcing.pres, np.float64) * 100.0
    hdate = valid.strftime("%Y-%m-%d_%H:%M:%S")
    write_met(out, "O3MR", "kg kg-1", "ozone climatology, GFS 2015 photochemistry", hdate, levels_pa,
              -90.0, 1.0, 0.0, 1.0, slabs)
    return out, {"file": str(path), "levels": int(forcing.nlev), "months": [int(n1), int(n2)],
                 "weights": [float(tx1), float(tx2)], "max_kg_per_kg": float(np.max(prof))}


# ------------------------------------------------------------------------------------------------ GFS surface donor
def _offline() -> bool:
    return os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def gfs_surface_donor(valid: datetime, receipt: dict, *, fetch=None) -> tuple[Path, float, str]:
    """(path, hours before the start, url) of the GFS surface analysis the builder takes GFS's fixed fields and the
    named substitutes from: a cold-soil-donor product the init already holds, else the GFS sfcanl of the start
    time or of the newest GFS cycle up to DONOR_MAX_OFFSET_H hours before it, fetched once into the hex cache."""
    for product in receipt.get("products") or []:
        name = Path(product.get("file") or "").name
        if name.endswith("sfcanl.nc") and Path(product["file"]).is_file():
            return Path(product["file"]), 0.0, product.get("url") or ""
    from .assets import hex_cache_root
    root = hex_cache_root() / "gfs-sfcanl"
    first = valid.replace(minute=0, second=0, microsecond=0)
    first = first - timedelta(hours=first.hour % 6)
    tried = []
    cycle = first
    while (valid - cycle) <= timedelta(hours=DONOR_MAX_OFFSET_H):
        url = DONOR_URL.format(yyyymmdd=cycle.strftime("%Y%m%d"), hh=cycle.strftime("%H"))
        out = root / cycle.strftime("%Y%m%d%H") / f"gfs.t{cycle:%H}z.sfcanl.nc"
        offset = (valid - cycle).total_seconds() / 3600.0
        if out.is_file() and out.stat().st_size > 0:
            return out, offset, url
        if not _offline():
            try:
                (fetch or _download)(url, out)
                return out, offset, url
            except Exception as error:   # a cycle not posted or not kept: try the one before, then stop
                tried.append(f"{url} ({type(error).__name__}: {error})")
        else:
            tried.append(f"{out} (WOOF_OFFLINE=1 forbids fetching {url})")
        cycle -= timedelta(hours=6)
    if valid < DONOR_FIRST:
        return gfs_surface_donor_other_year(valid, fetch=fetch, tried=tried)
    raise FileNotFoundError(f"the gfs_v17 start needs the GFS surface analysis of {valid:%Y-%m-%d %H}Z or up to "
                            f"{DONOR_MAX_OFFSET_H} h before it for GFS's fixed land fields; none found: "
                            + "; ".join(tried))


def other_year_cycles(valid: datetime, now: datetime | None = None) -> list[datetime]:
    """The cycles a start older than DONOR_FIRST may take its donor from: the same month, day and hour (29 February
    as the 28th) in the nearest years from DONOR_FIRST on, nearest first, none in the future."""
    now = now or datetime.now(timezone.utc)
    hour = valid.hour - valid.hour % 6
    out = []
    for year in range(DONOR_FIRST.year, DONOR_FIRST.year + DONOR_OTHER_YEARS):
        day = 28 if (valid.month, valid.day) == (2, 29) else valid.day
        cycle = datetime(year, valid.month, day, hour, tzinfo=timezone.utc)
        if DONOR_FIRST <= cycle <= now - timedelta(hours=DONOR_MAX_OFFSET_H):
            out.append(cycle)
    return out


def gfs_surface_donor_other_year(valid: datetime, *, fetch=None, tried=None) -> tuple[Path, float, str]:
    """(path, hours before the start (negative: a later year), url) of the donor for a start older than DONOR_FIRST.
    THE BREAKAGE THIS PREVENTS: every gfs_v17 start before 22 Mar 2021 stopped (cfs reaches back to 2011, gfs-gdex
    to 2015, era5 to 1940), though only GFS's fixed climatology and the NSST profile come from the donor."""
    tried = list(tried or [])
    from .assets import hex_cache_root
    root = hex_cache_root() / "gfs-sfcanl"
    for cycle in other_year_cycles(valid):
        url = DONOR_URL.format(yyyymmdd=cycle.strftime("%Y%m%d"), hh=cycle.strftime("%H"))
        out = root / cycle.strftime("%Y%m%d%H") / f"gfs.t{cycle:%H}z.sfcanl.nc"
        offset = (valid - cycle).total_seconds() / 3600.0
        if out.is_file() and out.stat().st_size > 0:
            return out, offset, url
        if _offline():
            tried.append(f"{out} (WOOF_OFFLINE=1 forbids fetching {url})")
            continue
        try:
            (fetch or _download)(url, out)
            return out, offset, url
        except Exception as error:
            tried.append(f"{url} ({type(error).__name__}: {error})")
    raise FileNotFoundError(f"the gfs_v17 start of {valid:%Y-%m-%d %H}Z is older than the first GFS netCDF surface "
                            f"analysis ({DONOR_FIRST:%Y-%m-%d %H}Z) and no same-day analysis of a later year was "
                            "found: " + "; ".join(tried))


def donor_from_other_year(offset_h: float) -> bool:
    """Whether a donor offset (hours before the start) means another year's analysis."""
    return offset_h < 0 or offset_h > DONOR_MAX_OFFSET_H


def nsst_cold_start(path: Path) -> list[str]:
    """Set the donor file's NSST profile and previous-step precipitation to GFS's cold start (NSST_COLD_START) in
    place.  Returns the variables set."""
    from netCDF4 import Dataset
    done = []
    with Dataset(path, "a") as d:
        for name, value in NSST_COLD_START.items():
            if name in d.variables:
                v = d[name]
                v[:] = np.full(v.shape, value, dtype=v.dtype)
                done.append(name)
    return done


def _download(url: str, out: Path) -> Path:
    import urllib.request
    from .gfs_v17_start import _o3mr_retrying
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")

    def _fetch() -> None:
        with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
            shutil.copyfileobj(response, fh, length=1 << 22)

    try:
        # Tried again on a transient failure (a reset, a dropped connection, a timeout, HTTP 408/425/429/5xx), as the
        # gfs_v17 start's own fetches are; any other answer stops at once.
        _o3mr_retrying(_fetch)
        if tmp.stat().st_size == 0:
            raise ValueError(f"{url} returned 0 B")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


# ------------------------------------------------------------------------------------------------ remap on the card
@lru_cache(maxsize=1)
def _packs_in_force():
    """Hex's kernel packs serve this process from here on. THE BREAKAGE THIS PREVENTS (22 Dec 2026): in an ensemble's parent
    process this remap is the first kernel, before anything had loaded the packs, so every new install compiled it."""
    import cupy
    from .cuda_backend import aot
    aot.install(cupy)


def remap_masked(dst_lat, dst_lon, dst_want, src_lat, src_lon, src_type, src_values):
    """Values of ``src_values`` (ny, nx; NaN = no value) at the destination points (degrees), surface-type aware:
    bilinear among the source points whose type bit is in the destination's ``want``, else the nearest such point.
    The engine's own kernel (``woof.gfs_v17_start``'s ``remap_gauss_masked``) on the card.
    Returns (values, how) with how 0 bilinear, 1 nearest, 2 none."""
    import cupy as cp
    from woof.gfs_v17_start import _module
    _packs_in_force()
    mod = _module("double")
    src_values = np.asarray(src_values, np.float64)
    ny, nx = src_values.shape
    valid = np.isfinite(src_values)
    stype = np.where(valid, np.asarray(src_type, np.uint8), 0).astype(np.uint8)
    src_lon = np.asarray(src_lon, np.float64)
    n = int(np.size(dst_lat))
    if n == 0:
        return np.zeros(0), np.zeros(0, np.int32)
    out = cp.empty((1, n), dtype=cp.float64)
    how = cp.empty(n, dtype=cp.int32)
    block = 256
    mod.get_function("remap_gauss_masked")(
        ((n + block - 1) // block,), (block,),
        (np.int32(n), cp.asarray(np.radians(np.asarray(dst_lat, np.float64))),
         cp.asarray(np.radians(np.asarray(dst_lon, np.float64))), cp.asarray(np.asarray(dst_want, np.uint8)),
         np.int32(nx), np.int32(ny), cp.asarray(np.asarray(src_lat, np.float64)), np.float64(src_lon[0]),
         np.float64(360.0 / nx), cp.asarray(stype), np.int32(1), cp.asarray(np.where(valid, src_values, 0.0)),
         np.int32(0), np.int32(max(nx, ny)), out, how))
    return cp.asnumpy(out[0]), cp.asnumpy(how)


# ------------------------------------------------------------------------------------------------ the builder
@dataclass
class Built:
    donor: Path
    ozone_argv: list
    ozone_file: Path
    report: dict


def check_substitutes(row: Row, sf: SourceFields) -> dict:
    """Every contract field is either provided or has a named substitute; returns {field: rule} of those used."""
    used, missing = {}, []
    for name in STATE_FIELDS:
        if name in sf.fields:
            continue
        rule = row.substitutes.get(name)
        if rule is None:
            missing.append(name)
        else:
            used[name] = rule
    if sf.soil_temperature is None or sf.soil_moisture is None:
        missing.append("soil_temperature/soil_moisture")
    if sf.soil_liquid is None:
        if "soil_liquid" in row.substitutes:
            used["soil_liquid"] = row.substitutes["soil_liquid"]
        else:
            missing.append("soil_liquid")
    if sf.ozone is None:
        if "ozone" in row.substitutes:
            used["ozone"] = row.substitutes["ozone"]
        else:
            missing.append("ozone")
    if row.moisture_scaling == "knots" and sf.soil_moisture is not None and sf.soil_knots is None:
        missing.append("soil_knots (the row's moisture_scaling is knots)")
    if missing:
        raise ValueError("the gfs_v17 start: the source provides no " + ", ".join(missing)
                         + " and its row names no substitute (contract: GFS-V17-EVERY-SOURCE CONTRACT.md)")
    return used


def _source_types(sf: SourceFields) -> np.ndarray:
    land = np.nan_to_num(np.asarray(sf.land_fraction, np.float64), nan=0.0) >= 0.5
    ice = np.zeros_like(land)
    if "icec" in sf.fields:
        ice = (~land) & (np.nan_to_num(sf.fields["icec"], nan=0.0) >= MIN_SEAICE)
    return np.where(land, LAND, np.where(ice, ICE, SEA)).astype(np.uint8)


def build_donor(row: Row, sf: SourceFields, donor_src: Path, out: Path, *, remap=None, soil_table=None,
                say=print) -> dict:
    """Write ``out``: a copy of the GFS surface donor with the source's state put in.  Returns the report."""
    from netCDF4 import Dataset
    remap = remap or remap_masked
    sf.check()
    used = check_substitutes(row, sf)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    shutil.copyfile(donor_src, tmp)
    report = {"substitutes": used, "provided": sorted(sf.fields), "remap": {}}
    try:
        with Dataset(tmp, "a") as d:
            d.set_auto_mask(False)
            dlat = np.asarray(d["grid_yt"][:], np.float64)
            dlon = np.asarray(d["grid_xt"][:], np.float64)
            if np.ndim(d["lat"]) == 2 and abs(dlat[0]) < 2 and dlat.size > 1 and np.all(np.diff(dlat) == 1):
                dlat = np.asarray(d["lat"][:, 0], np.float64)
                dlon = np.asarray(d["lon"][0, :], np.float64)
            ny, nx = dlat.size, dlon.size
            plat = np.repeat(dlat, nx)
            plon = np.tile(dlon, ny)

            def get(name):
                v = d[name]
                return np.asarray(v[0] if v.ndim == 3 else v[:], np.float64)

            def put(name, data):
                v = d[name]
                data = np.asarray(data, np.float32).reshape(ny, nx)
                if v.ndim == 3:
                    v[0] = data
                else:
                    v[:] = data

            gfs_land = np.rint(np.nan_to_num(get("land"), nan=0.0)).astype(int).ravel()
            is_land = gfs_land == 1
            gfs_glacier = np.zeros_like(is_land)
            if "vtype" in d.variables:
                gfs_glacier = is_land & (np.rint(np.nan_to_num(get("vtype").ravel(), nan=0.0)).astype(int)
                                         == GFS_LAND_ICE)
            src_type = _source_types(sf)
            has_src_ice = bool((src_type == ICE).any())

            def remap_field(values, idx, want, label):
                vals, how = remap(plat[idx], plon[idx], want, sf.lat, sf.lon, src_type, values)
                report["remap"][label] = {"bilinear": int((how == 0).sum()), "nearest": int((how == 1).sum()),
                                          "none": int((how == 2).sum())}
                return vals

            water_idx = np.flatnonzero(~is_land)
            land_idx = np.flatnonzero(is_land)
            # 1. ice concentration over water decides the donor's ice points (GFS land stays land)
            if "icec" in sf.fields:
                icec = get("icec").ravel()
                icec[water_idx] = np.clip(remap_field(sf.fields["icec"], water_idx,
                                                      np.full(water_idx.size, SEA | ICE, np.uint8), "icec"), 0.0, 1.0)
                icec[land_idx] = 0.0
            else:
                icec = np.where(is_land, 0.0, np.nan_to_num(get("icec").ravel(), nan=0.0))
            is_ice = (~is_land) & (icec >= MIN_SEAICE)
            new_land = np.where(is_land, 1, np.where(is_ice, 2, 0))
            gfs_ice = gfs_land == 2
            new_ice_idx = np.flatnonzero(is_ice & ~gfs_ice)
            report["donor_points"] = {"land": int(is_land.sum()), "ice": int(is_ice.sum()),
                                      "ice_not_ice_in_gfs": int(new_ice_idx.size),
                                      "ice_in_gfs_not_now": int((gfs_ice & ~is_ice).sum())}
            put("icec", icec)
            put("land", new_land)
            own_want = np.where(is_land, LAND, np.where(is_ice, ICE if has_src_ice else SEA | ICE, SEA)).astype(np.uint8)
            all_idx = np.arange(ny * nx)
            # 2. donor fields at water points whose type changed: the nearest GFS point of the new type
            gfs_type = np.where(gfs_land == 1, LAND, np.where(gfs_ice, ICE, SEA)).astype(np.uint8).reshape(ny, nx)
            if new_ice_idx.size and gfs_ice.any():
                for name in ICE_DONOR_FIELDS:
                    if name in sf.fields:
                        continue
                    data = get(name)
                    vals, how = remap(plat[new_ice_idx], plon[new_ice_idx], np.full(new_ice_idx.size, ICE, np.uint8),
                                      dlat, dlon, gfs_type, data)
                    flat = data.ravel()
                    flat[new_ice_idx] = vals
                    put(name, flat)
            flipped_idx = np.flatnonzero((~is_land) & (is_ice != gfs_ice))
            if flipped_idx.size:
                want_new = np.where(is_ice[flipped_idx], ICE, SEA).astype(np.uint8)
                for name in OWN_DONOR_FIELDS:
                    if name in sf.fields or name not in d.variables:
                        continue
                    data = get(name)
                    vals, how = remap(plat[flipped_idx], plon[flipped_idx], want_new, dlat, dlon, gfs_type, data)
                    flat = data.ravel()
                    keep = how != 2          # no GFS point of the new type anywhere: keep the value it had
                    flat[flipped_idx[keep]] = vals[keep]
                    put(name, flat)
                report["donor_points"]["water_type_changed"] = int(flipped_idx.size)
            # 3. the source's surface state
            for name, (_, cls, _) in STATE_FIELDS.items():
                if name == "icec" or name not in sf.fields:
                    continue
                flat = get(name).ravel()
                if cls == "land":
                    idx, want = land_idx, np.full(land_idx.size, LAND, np.uint8)
                elif cls == "water":
                    idx, want = water_idx, np.full(water_idx.size, SEA | ICE, np.uint8)
                elif cls == "ice":
                    idx = np.flatnonzero(is_ice)
                    want = np.full(idx.size, ICE if has_src_ice else SEA | ICE, np.uint8)
                elif cls == "any":
                    idx, want = all_idx, np.full(all_idx.size, SEA | LAND | ICE, np.uint8)
                else:
                    idx, want = all_idx, own_want
                if name in GLACIER_KEEPS_DONOR:
                    # GFS's glaciers keep GFS's own snow, as in the gfs start (see GLACIER_KEEPS_DONOR)
                    keep = gfs_glacier[idx]
                    idx, want = idx[~keep], want[~keep]
                flat[idx] = remap_field(sf.fields[name], idx, want, name)
                put(name, flat)
            report["donor_points"]["glacier_keeps_gfs_snow"] = int(gfs_glacier.sum())
            # 4. substitutes drawn from the source's own fields
            tmpsfc = get("tmpsfc").ravel()
            if used.get("tref") == "skin-over-water":
                tref = get("tref").ravel()
                sea = (~is_land) & (~is_ice)
                tref[sea] = tmpsfc[sea]
                put("tref", tref)
            if used.get("tisfc") == "skin-over-ice":
                tisfc = get("tisfc").ravel()
                tisfc[is_ice] = tmpsfc[is_ice]
                put("tisfc", tisfc)
            if used.get("snod") == "snow-density":
                snod = get("snod").ravel()
                free = ~gfs_glacier
                snod[free] = get("weasd").ravel()[free] / float(row.snow_density)
                put("snod", snod)
            # 4b. snow depth agrees with snow water. A depth taken from elsewhere (the GFS donor) can hold depth with
            # no snow water, or snow water with no depth, at snow edges; Noah-MP then makes a snow layer with no ice
            # and the first physics step is NaN (found on the 3 Dec 2026 00Z 60 km aifs start).
            weasd, snod = get("weasd").ravel(), get("snod").ravel()
            no_water = ~(weasd > 0) & (snod != 0)
            no_depth = (weasd > 0) & ~(snod > 0)
            if no_water.any() or no_depth.any():
                snod = np.where(no_water, 0.0, np.where(no_depth, weasd / FALLBACK_SNOW_DENSITY, snod))
                put("snod", snod)
            report["snow_depth_made_to_agree"] = {"depth_without_snow_water_set_to_0": int(no_water.sum()),
                                                  "snow_water_without_depth_at_100_kg_m3": int(no_depth.sum())}
            # 5. soil: layers to GFS's four, moisture by soil type, liquid
            report["soil"] = _put_soil(row, sf, d, get, put, land_idx, plat, plon, remap_field, soil_table, used)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return report


def _put_soil(row, sf, d, get, put, land_idx, plat, plon, remap_field, soil_table, used) -> dict:
    from .cycle.soil_wetness import remap_relative_wetness
    w, donor_frac = soil_layer_weights(sf.soil_bounds_m, GFS_SOIL_BOUNDS_M, row.soil_below)
    nl = len(sf.soil_bounds_m)
    want = np.full(land_idx.size, LAND, np.uint8)
    on_donor = {}
    for label, stack in (("soil_temperature", sf.soil_temperature), ("soil_moisture", sf.soil_moisture),
                         ("soil_liquid", sf.soil_liquid)):
        if stack is None:
            continue
        on_donor[label] = np.stack([remap_field(stack[k], land_idx, want, f"{label}{k + 1}") for k in range(nl)])
    knots_src = None
    if row.moisture_scaling == "knots":
        knots_src = np.stack([remap_field(sf.soil_knots[..., q], land_idx, want, f"soil_knots{q}")
                              for q in range(4)], axis=1)
    sotyp = np.rint(np.nan_to_num(get("sotyp").ravel()[land_idx], nan=0.0)).astype(int)
    table = soil_table
    nsoil = table["knots"].shape[0]
    ok = (sotyp >= 1) & (sotyp <= nsoil)
    tgt_knots = np.zeros((land_idx.size, 4))
    tgt_knots[ok] = table["knots"][sotyp[ok] - 1]
    result = {"source_layers_m": [list(b) for b in sf.soil_bounds_m], "gfs_layers_m": [list(b) for b in GFS_SOIL_BOUNDS_M],
              "soil_below": row.soil_below, "moisture_scaling": row.moisture_scaling,
              "land_points": int(land_idx.size), "land_points_without_statsgo_type": int((~ok).sum())}
    stc_all, smc_all, src_w, gfs_w_all = [], [], [], []
    frac_src = 1.0 - np.asarray(donor_frac, np.float64)            # (4,): the part of each GFS layer the source gives
    for i in range(len(GFS_SOIL_BOUNDS_M)):
        gfs_t, gfs_w, gfs_l = (get(f"{p}{i + 1}").ravel()[land_idx] for p in ("soilt", "soilw", "soill"))
        stc = w[i] @ on_donor["soil_temperature"] + donor_frac[i] * gfs_t
        part = w[i] @ on_donor["soil_moisture"]
        smc = part + donor_frac[i] * gfs_w
        stc_all.append(stc)
        smc_all.append(smc)
        # the source's own mean over the part it gives (0 where the GFS donor gives the whole layer)
        src_w.append(part / frac_src[i] if frac_src[i] > 0 else np.zeros_like(part))
        gfs_w_all.append(gfs_w)
    stc_all, smc_all = np.stack(stc_all), np.stack(smc_all)       # (4, nland)
    src_w, gfs_w_all = np.stack(src_w), np.stack(gfs_w_all)
    scaled = smc_all.copy()
    if row.moisture_scaling == "knots":
        # Only the source's part is scaled from the source's knots to the target's; the GFS donor's part (soil_below
        # "gfs-donor") is already on the target's soil types and is mixed in after, unscaled.
        good = ok & np.all(np.isfinite(knots_src), axis=1) & np.all(np.isfinite(src_w), axis=0)
        good &= (knots_src[:, 0] == 0) & np.all(np.diff(knots_src, axis=1) > 0, axis=1) & (knots_src[:, 3] <= 1)
        good &= np.all(np.diff(tgt_knots, axis=1) > 0, axis=1)
        src_clip = np.clip(src_w[:, good], 0.0, knots_src[good, 3][None, :])
        mapped, info = remap_relative_wetness(src_clip.T, knots_src[good], tgt_knots[good])
        scaled[:, good] = frac_src[:, None] * mapped.T + (1.0 - frac_src)[:, None] * gfs_w_all[:, good]
        result["moisture_scaled_points"] = int(good.sum())
        result["moisture_unscaled_points"] = int((~good).sum())
        result["moisture_clipped_to_source_saturation"] = int(np.count_nonzero(src_clip != src_w[:, good]))
        result["scaling"] = {k: info[k] for k in ("schema", "method", "max_abs_change")}
    satur = np.where(ok, tgt_knots[:, 3], np.nan)
    scaled = np.where(np.isfinite(satur)[None, :], np.minimum(scaled, satur[None, :]), scaled)
    scaled = np.maximum(scaled, 0.0)
    if "soil_liquid" in on_donor:
        frac = np.ones_like(smc_all)
        for i in range(len(GFS_SOIL_BOUNDS_M)):
            liq = w[i] @ on_donor["soil_liquid"] + donor_frac[i] * get(f"soill{i + 1}").ravel()[land_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                frac[i] = np.where(smc_all[i] > 0, np.clip(liq / smc_all[i], 0.0, 1.0), 1.0)
        liquid = scaled * frac
        result["liquid"] = "the source's liquid fraction kept on the scaled total"
    else:
        bexp = np.where(ok, table["bexp"][np.clip(sotyp, 1, nsoil) - 1], np.nan)
        psis = np.where(ok, table["psisat"][np.clip(sotyp, 1, nsoil) - 1], np.nan)
        smax = np.where(ok, tgt_knots[:, 3], np.nan)
        liquid = np.stack([np.where(ok, koren_liquid(scaled[i], stc_all[i], bexp, smax, psis), scaled[i])
                           for i in range(len(GFS_SOIL_BOUNDS_M))])
        result["liquid"] = "koren-ck0 (Noah's frozen-soil liquid, Koren et al. 1999) from the scaled total and temperature"
    bad = ~(np.isfinite(stc_all) & np.isfinite(scaled) & np.isfinite(liquid))
    if bad.any():
        raise ValueError(f"the gfs_v17 builder: {int(bad.any(axis=0).sum())} GFS land points have no soil value "
                         "after the remap (the source has no land soil anywhere near them)")
    for i in range(len(GFS_SOIL_BOUNDS_M)):
        for prefix, data in (("soilt", stc_all[i]), ("soilw", scaled[i]), ("soill", liquid[i])):
            flat = get(f"{prefix}{i + 1}").ravel()
            flat[land_idx] = data
            put(f"{prefix}{i + 1}", flat)
    return result


def build_inputs(source: str, init: Path, destination: Path, date: str, *, receipt: dict | None = None,
                 say=None, row: Row | None = None, remap=None, donor=None) -> Built:
    """The donor and ozone the engine's start reads, for a non-passthrough source; and the first-lines report."""
    say = say or (lambda text: print(text, file=sys.stderr, flush=True))
    init, destination = Path(init), Path(destination)
    if receipt is None:
        receipt = json.loads(init.with_name("init-source-receipt.json").read_text())
    row = row or row_for(source)
    if row.passthrough:
        raise ValueError(f"{source} is a passthrough row: woof.hex.gfs_v17_start hands its GFS files over itself")
    valid = datetime.strptime(date[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    workdir = destination.with_name(destination.name + ".gfs_v17_sources")
    workdir.mkdir(parents=True, exist_ok=True)
    met = (receipt.get("decode") or {}).get("met")
    ctx = Context(source=source, receipt=receipt, init=init, met=Path(met) if met else None, valid=valid,
                  workdir=workdir, say=say)
    sf = row.provide(ctx)
    donor_path, offset_h, donor_url = donor or gfs_surface_donor(valid, receipt)
    other_year = donor_from_other_year(offset_h)
    import woof
    table = noahmp_soil_table(Path(woof.__file__).resolve().parent / "data" / "gfs_v17" / "noahmptable.tbl")
    out = destination.with_name(destination.name + ".gfs_v17_donor.nc")
    report = build_donor(row, sf, Path(donor_path), out, remap=remap, soil_table=table, say=say)
    nsst = nsst_cold_start(out) if other_year else []
    if sf.ozone is not None:
        ozone_file = sf.ozone.path
        ozone_argv = ["--ozone-met" if sf.ozone.kind == "met" else "--pgrb", str(ozone_file)]
        report["ozone"] = {"from": "source", "kind": sf.ozone.kind, "file": str(ozone_file)}
    else:
        ozone_file, info = ozone_climatology_met(valid, workdir / met_name("O3CLIM", f"{valid:%Y-%m-%d_%H}"))
        ozone_argv = ["--ozone-met", str(ozone_file)]
        report["ozone"] = {"from": "ozone-climatology", **info}
    report.update(schema=SCHEMA, contract=CONTRACT_VERSION, source=source, valid=date, row_about=row.about,
                  gfs_donor={"file": str(donor_path), "url": donor_url, "hours_before_start": offset_h,
                             **({"other_year": True, "cold_started": nsst} if other_year else {})},
                  donor_out=str(out), notes=list(sf.notes))
    for line in first_lines(report):
        say(line)
    destination.with_name(destination.name + ".gfs_v17_sources.json").write_text(json.dumps(report, indent=1) + "\n")
    return Built(donor=out, ozone_argv=ozone_argv, ozone_file=Path(ozone_file), report=report)


def first_lines(report: dict) -> list[str]:
    """The lines a run prints first about where its gfs_v17 start came from."""
    src = report["source"]
    head = f"gfs_v17 start from {src}:"
    donor = report["gfs_donor"]
    lines = [f"{head} the source's own {', '.join(report['provided']) or 'no surface fields'}, soil and "
             + ("ozone" if report["ozone"]["from"] == "source" else "no ozone") + ";"]
    subs = report["substitutes"]
    if subs:
        lines.append(f"{head} substitutes: " + ", ".join(f"{k} <- {v}" for k, v in sorted(subs.items())) + ";")
    else:
        lines.append(f"{head} no substitutes;")
    if donor.get("other_year"):
        cycle = Path(donor["file"]).parent.name
        lines.append(f"{head} the start is older than the first GFS netCDF surface analysis "
                     f"({DONOR_FIRST:%Y-%m-%d %H}Z): GFS's fixed land fields and surface diagnostics"
                     + (" and the gfs-donor substitutes" if "gfs-donor" in subs.values() else "")
                     + f" from {Path(donor['file']).name} of {cycle[:4]}-{cycle[4:6]}-{cycle[6:8]} {cycle[8:]}Z, the "
                     "same day and hour of the nearest year the bucket holds; NSST profile cold-started (no warm "
                     "layer, no cool skin);")
    else:
        lines.append(f"{head} GFS's fixed land fields, NSST profile and surface diagnostics"
                     + (" and the gfs-donor substitutes" if "gfs-donor" in subs.values() else "")
                     + f" from {Path(donor['file']).name} ({donor['hours_before_start']:g} h before the start);")
    agree = report.get("snow_depth_made_to_agree") or {}
    if any(agree.values()):
        lines.append(f"{head} snow depth made to agree with snow water: "
                     f"{agree.get('depth_without_snow_water_set_to_0', 0)} points of depth with no snow water set to "
                     f"0 m, {agree.get('snow_water_without_depth_at_100_kg_m3', 0)} points of snow water with no "
                     f"depth given depth at {FALLBACK_SNOW_DENSITY:g} kg m-3;")
    glaciers = (report.get("donor_points") or {}).get("glacier_keeps_gfs_snow", 0)
    if glaciers:
        lines.append(f"{head} snow water and depth on GFS's {glaciers} glacier points are GFS's own, as in a gfs "
                     "start;")
    soil = report["soil"]
    lines.append(f"{head} soil {soil['source_layers_m']} m -> GFS {soil['gfs_layers_m']} m, below the source: "
                 f"{soil['soil_below']}, moisture scaling: "
                 + ("by soil type (source knots to Noah-MP STATSGO)" if soil["moisture_scaling"] == "knots"
                    else "none (handed over unscaled, capped at the target's saturation)")
                 + f", liquid: {soil['liquid']};")
    oz = report["ozone"]
    lines.append(f"{head} ozone " + (f"from the source ({Path(oz['file']).name})" if oz["from"] == "source" else
                                     f"from the suite's climatology ({Path(oz['file']).name}, months {oz['months']})")
                 + ".")
    lines.extend(f"{head} {note}" for note in report.get("notes") or [])
    return lines
