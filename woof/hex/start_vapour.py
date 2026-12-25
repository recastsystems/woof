"""A start's water vapour as its source has it, in place of two saturation curves that do not agree.

MPAS's init makes vapour from relative humidity: the mixing ratio is the RH times the saturation mixing ratio over water
of its own polynomial (rslf). The sources mean something else by the number. NCEP's RH is specific humidity over
saturation specific humidity, over ice below -20 C and part ice up to 0 C; ECMWF's and DWD's is vapour pressure over
saturation vapour pressure, ECMWF's part ice from 0 to -23 C, DWD's over water. WPS's reader turns the ice part into
water with NCEP's rule, for ECMWF too, on a third curve (Bolton). A start so had more water than its source everywhere
warm: 0.15 kg/m2 in the global mean column from GFS (19 Dec 2026), 0.31 from IFS (16 Aug 2026), 5 to 11 % at 100 hPa.

This runs on the decoded first guess. On every pressure level the RH becomes the one from which rslf gives the source's
own mixing ratio: from the file's specific humidity where it carries one, else from its RH on the publisher's own curve.
The init and the boundary files then read it as they always did. Strict numerics keeps the reader's RH, so a comparison
with MPAS-A or NOAA's fork is as it was. The 2 m humidity is left alone.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

#: The saturation curve of each ``decode.map_source`` label's published RH.
CURVES = {"ncep-gfs": "ncep", "ncep-gefs": "ncep", "ncep-cdas-cfsv2": "ncep", "ecmwf": "ecmwf", "dwd": "dwd"}
#: WPS writes a point without a value as -1e30; its surface and sea-level slabs carry these level codes.
_MISSING, _OFF_COLUMN = 1.0e20, (200100.0, 201300.0)
#: Where a WPS record holds its level: past the version record (12 bytes), a marker, and 140 bytes of the header.
_LEVEL_AT = 12 + 4 + 140
#: MPAS's polynomial for saturation over water (Pa, by T - 273.16), and its bound on it as a share of the pressure.
_RSLF = (0.611583699e03, 0.444606896e02, 0.143177157e01, 0.264224321e-1, 0.299291081e-3, 0.203154182e-5,
         0.702620698e-8, 0.379534310e-11, -0.321582393e-13)
_RSLF_SHARE = 0.15


def rslf(p, t):
    """MPAS's saturation mixing ratio over water (mpas_atmphys_functions.F)."""
    x = np.maximum(np.asarray(t, np.float64) - 273.16, -80.0)
    es = np.zeros_like(x)
    for coefficient in reversed(_RSLF):
        es = coefficient + x * es
    es = np.minimum(es, _RSLF_SHARE * p)
    return 0.622 * es / (p - es)


def _fpvs(t):
    """NCEP's saturation vapour pressure (Pa): funcphys fpvsnew, water from 273.16 K, ice to 253.16 K, linear between."""
    ttp, rv, cvap = 273.16, 461.5, 1846.0

    def over(heat, condensed):
        slope = (condensed - cvap) / rv
        return 610.78 * (ttp / t) ** slope * np.exp((slope + heat / (rv * ttp)) * (1.0 - ttp / t))

    water, ice = over(2.5e6, 4185.5), over(2.5e6 + 3.3358e5, 2106.0)
    share = np.clip((t - (ttp - 20.0)) / 20.0, 0.0, 1.0)
    return share * water + (1.0 - share) * ice


def _ecmwf(t):
    """ECMWF's saturation vapour pressure (Pa; IFS documentation, part IV, chapter 12): quadratic between 250.16 and 273.16 K."""
    share = np.clip((t - 250.16) / 23.0, 0.0, 1.0) ** 2
    water = 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))
    ice = 611.21 * np.exp(22.587 * (t - 273.16) / (t + 0.7))
    return share * water + (1.0 - share) * ice


def _dwd(t):
    """ICON's saturation vapour pressure over water (Pa; sat_pres_water)."""
    return 610.78 * np.exp(17.269 * (t - 273.16) / (t - 35.86))


def _wps_ice_factor(t):
    """What WPS's fix_gfs_rh multiplied the published RH by."""
    ice = 0.01 * np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)
    water = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 273.15 + 243.5))
    share = np.clip((273.15 - t) / 20.0, 0.0, 1.0)
    return np.where(t > 273.15, 1.0, (share * ice + (1.0 - share) * water) / water)


def mixing_ratio(curve: str, p: float, t, rh):
    """The mixing ratio a published RH (%) stands for, nan where the curve reaches the pressure (the stratosphere)."""
    es = {"ncep": _fpvs, "ecmwf": _ecmwf, "dwd": _dwd}[curve](t)
    eps = 287.05 / 461.5 if curve == "ncep" else 287.0597 / 461.525
    part = np.maximum(rh, 0.0) / 100.0
    if curve == "ncep":
        q = part * eps * es / (p - (1.0 - eps) * es)
        found = q / (1.0 - q)
    else:
        found = eps * part * es / (p - part * es)
    return np.where(es < _RSLF_SHARE * p, found, np.nan)


def rewrite(met, map_source: str, *, over_ice_undone: bool, levels=None) -> dict:
    """Rewrite the pressure-level RH of ``met`` in place; the receipt.

    ``over_ice_undone``: the reader turned the RH below 0 C into RH over water, which is taken back before a curve reads
    it. ``levels``: only these (Pa), a donor's; else every pressure level."""
    from .wps_intermediate import WpsIntermediateReader
    path, slabs = Path(met), {}
    wanted = None if levels is None else {float(level) for level in levels}
    with WpsIntermediateReader(path) as reader:
        for field in reader.iter_fields(include={"RH", "TT", "SPECHUMD"}, load_values=False):
            level, count = float(field.level), field.nx * field.ny
            if level not in _OFF_COLUMN and (wanted is None or level in wanted):
                slabs[field.field, level] = (reader._handle.tell() - 4 - 4 * count, count)
        dtype = np.dtype(f"{reader.endian}f4")
    curve = CURVES.get(map_source)
    done = {"specific humidity": 0, "relative humidity": 0}
    with path.open("r+b") as handle:
        def read(name, level):
            offset, count = slabs[name, level]
            handle.seek(offset)
            return np.frombuffer(handle.read(4 * count), dtype=dtype).astype(np.float64)

        for level in sorted(level for name, level in slabs if name == "RH"):
            basis = "specific humidity" if ("SPECHUMD", level) in slabs else "relative humidity"
            if ("TT", level) not in slabs or (basis == "relative humidity" and curve is None):
                continue
            rh, t = read("RH", level), read("TT", level)
            known = (np.abs(rh) < _MISSING) & (t > 100.0) & (t < 400.0)
            t = np.where(known, t, 273.16)
            if basis == "specific humidity":
                q = read("SPECHUMD", level)
                known &= np.abs(q) < 1.0
                q = np.where(known, np.maximum(q, 0.0), 0.0)
                vapour = q / (1.0 - q)
            else:
                vapour = mixing_ratio(curve, level, t, rh / _wps_ice_factor(t) if over_ice_undone else rh)
            new = np.where(known & np.isfinite(vapour), 100.0 * vapour / rslf(level, t), rh)
            handle.seek(slabs["RH", level][0])
            handle.write(new.astype(dtype).tobytes())
            done[basis] += 1
    return {"schema": "hex.start-vapour/v1", "applied": any(done.values()), "curve": curve,
            "levels_from": {name: count for name, count in done.items() if count}}


def carry_up(met) -> dict | None:
    """Give each level above the highest one with specific humidity that level's values; the receipt, or None.

    AIFS publishes temperature, wind and height up to 10 hPa and humidity up to 50. The init reads a level without a
    field as zero, so vapour fell off in a straight line from 20.6 km to nothing at 31 km."""
    from .wps_intermediate import WpsIntermediateReader
    path, found = Path(met), {"TT": {}, "SPECHUMD": {}}
    with WpsIntermediateReader(path) as reader:
        for field in reader.iter_fields(include=set(found), load_values=False):
            if float(field.level) not in _OFF_COLUMN:
                found[field.field][float(field.level)] = (field.record_offset, reader._handle.tell())
        big = reader.endian
    if not found["SPECHUMD"]:
        return None
    top = min(found["SPECHUMD"])
    above = sorted((level for level in found["TT"] if level < top), reverse=True)
    if not above:
        return None
    start, end = found["SPECHUMD"][top]
    with path.open("r+b") as handle:
        handle.seek(start)
        record = bytearray(handle.read(end - start))
        handle.seek(0, 2)
        for level in above:
            record[_LEVEL_AT:_LEVEL_AT + 4] = struct.pack(f"{big}f", level)
            handle.write(record)
    return {"schema": "hex.start-vapour/v1", "applied": True, "specific_humidity_carried_from_pa": top, "to_pa": above}


def _reads_specific(row: dict) -> bool:
    return str((row.get("first_guess") or {}).get("use_spechumd", "no")).lower() == "yes"


def from_source(row: dict, met, rules) -> dict | None:
    """The table road's start: the RH its init reads gives the source's own vapour, and an init that reads specific
    humidity has it on every level. Under strict numerics the reader's file stays."""
    from . import numerics
    if _reads_specific(row):
        return None if numerics.is_strict() else carry_up(met)
    if numerics.is_strict():
        return {"applied": False, "why": "strict numerics (the reference's own RH)"}
    undone = any(rule.get("rule") == "rh_over_ice_to_liquid" and rule.get("applied") for rule in rules)
    return rewrite(met, row["decode"]["map_source"], over_ice_undone=undone)


def own_levels(row: dict, met) -> dict:
    """{level: (TT, RH)} of the source's levels a donor is about to blend, for :func:`from_donor`."""
    from . import numerics
    from .wps_intermediate import WpsIntermediateReader
    if numerics.is_strict() or _reads_specific(row):
        return {}
    bottom, found = float(row["upper_air_donor"]["blend"]["bottom_pa"]), {}
    with WpsIntermediateReader(Path(met)) as reader:
        for field in reader.iter_fields(include={"TT", "RH"}, load_values=False):
            level = float(field.level)
            if level < bottom:
                reader._handle.seek(-4 - 4 * field.nx * field.ny, 1)
                values = np.frombuffer(reader._handle.read(4 * field.nx * field.ny), dtype=f"{reader.endian}f4")
                reader._handle.seek(4, 1)
                found.setdefault(level, {})[field.field] = values.astype(np.float64)
    return {level: (kept["TT"], kept["RH"]) for level, kept in found.items() if len(kept) == 2}


def _blended(met, own: dict, weights: dict) -> int:
    """Give each level the donor filled in part the two sources' own vapour in the blend's shares; the count of levels.

    The blend is of temperature and of the RH each file carries, the source's already in rslf's terms and GFS's as
    published. The donor's own two are taken back out of it (the source's are in ``own``) and read on GFS's curve."""
    from .wps_intermediate import WpsIntermediateReader
    path, slabs = Path(met), {}
    with WpsIntermediateReader(path) as reader:
        for field in reader.iter_fields(include={"TT", "RH"}, load_values=False):
            if float(field.level) in weights:
                count = field.nx * field.ny
                slabs[field.field, float(field.level)] = (reader._handle.tell() - 4 - 4 * count, count)
        dtype = np.dtype(f"{reader.endian}f4")
    done = 0
    with path.open("r+b") as handle:
        for level, w in weights.items():
            if level not in own or ("TT", level) not in slabs or ("RH", level) not in slabs:
                continue
            now = {}
            for name in ("TT", "RH"):
                offset, count = slabs[name, level]
                handle.seek(offset)
                now[name] = np.frombuffer(handle.read(4 * count), dtype=dtype).astype(np.float64)
            t_own, rh_own = own[level]
            known = (np.abs(rh_own) < _MISSING) & (np.abs(now["RH"]) < _MISSING) & (t_own > 100.0) & (t_own < 400.0)
            t_own, rh_own = np.where(known, t_own, 273.16), np.where(known, rh_own, 0.0)
            t = np.where(known, now["TT"], 273.16)
            donor_t = np.clip((t - (1.0 - w) * t_own) / w, 100.0, 400.0)
            donor_rh = np.maximum((np.where(known, now["RH"], 0.0) - (1.0 - w) * rh_own) / w, 0.0)
            vapour = ((1.0 - w) * rh_own / 100.0 * rslf(level, t_own) + w * mixing_ratio("ncep", level, donor_t, donor_rh))
            new = np.where(known & np.isfinite(vapour), 100.0 * vapour / rslf(level, t), now["RH"])
            handle.seek(slabs["RH", level][0])
            handle.write(new.astype(dtype).tobytes())
            done += 1
    return done


def from_donor(row: dict, met, donor: dict, own: dict | None = None) -> dict | None:
    """The same for the levels a GFS donor put above the source's top, which carry GFS's humidity as published, and for
    those it blended with the source's (``own``, :func:`own_levels` read before the blend).

    THE BREAKAGE THIS PREVENTS: the GFS part of a blended level was read as RH over water. ICON-D2's 250 hPa level, 45 %
    of it GFS's, held 23 to 33 % too much vapour."""
    from . import numerics
    if numerics.is_strict() or _reads_specific(row):
        return None
    shares = {float(item["level_pa"]): float(item["donor_weight"]) for item in donor.get("blended_levels", ())}
    levels = [*(level for level, w in shares.items() if w >= 1.0), *donor.get("appended_levels_pa", ())]
    if not levels:
        return None
    receipt = rewrite(met, "ncep-gfs", over_ice_undone=False, levels=levels)
    blended = _blended(met, own or {}, {level: w for level, w in shares.items() if 0.0 < w < 1.0})
    return {**receipt, **({"blended_levels": blended} if blended else {})}
