"""The cloud and precipitation a source publishes, as its start and its edges take them.

``[ingest] cloud_fields`` decides (:func:`woof.case_data.cloud_fields_choice`): "source" keeps what the files hold,
"wrf" leaves out what the source's WPS Vtable does not read.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from woof.core import constants as c

#: The masses ERA5 publishes by pressure level: cloud water, rain, cloud ice and snow (it has no graupel).  Google's
#: ARCO store has the two cloud masses alone; the Climate Data Store has the four.
ERA5_CLOUD = ("QC", "QR", "QI", "QS")
#: Sources (mapping names) whose published pressure holds the weight of the cloud and rain they publish.  The dry air of a
#: start is that pressure less all of the water, not less the vapour alone; the model adds the cloud's weight itself.
#: THE BREAKAGE THIS PREVENTS: HRRR's cloud and rain weighed twice, 214 Pa too much surface pressure on average and
#: 519 Pa at most in its 1,000 wettest columns (21 May 2024 12Z f01).  HRRR and RAP are one model, WRF-ARW, whose pressure
#: supports all of its water.  A source enters once its pressure has been measured so on its own model levels.
CONDENSATE_IN_PRESSURE = frozenset({
    "noaa-hrrr-native-hybrid-grib2", "noaa-hrrr-conus-pressure-grib2-native", "noaa-hrrr-alaska-pressure-grib2-native",
    "noaa-rap-awp130-hybrid-grib2", "noaa-rap-north-america-13km-rotated-hybrid-grib2",
    "noaa-rap-north-america-pressure-grib2-native",
    "noaa-rap-north-america-13km-rotated-pressure-grib2-condensate-and-rh2-state",
})
_WORDS = {"QC": "cloud water", "QR": "rain", "QI": "cloud ice", "QS": "snow"}
_SAID: set[tuple] = set()


def _say(key, text) -> None:
    from woof.explain import warn

    if key not in _SAID:
        _SAID.add(key)
        warn(text)


def era5_cloud(snapshot, choice):
    """An ERA5 snapshot that declares the cloud, rain and snow it holds, or holds none under "wrf".

    THE BREAKAGE THIS PREVENTS: ERA5's cloud was not read, so a run started under a clear sky and its edges brought in
    no cloud and no rain.
    """

    held = tuple(name for name in ERA5_CLOUD if name in snapshot.fields)
    if choice != "wrf":
        if not held:
            _say(("era5-none",),
                 "this ERA5 file holds no cloud water, cloud ice, rain or snow: the run starts with a clear sky and its "
                 "edges carry water vapour only. A file fetched again has them (`woof fetch --source era5`, with "
                 "--force where the file is there already)")
        elif len(held) < len(ERA5_CLOUD):
            lacks = " and ".join(_WORDS[name] for name in ERA5_CLOUD if name not in held)
            _say(("era5-some", held), f"this ERA5 file holds no {lacks}: they start at zero"
                                      + (" (Google's archive has none; the Climate Data Store has them)"
                                         if held == ("QC", "QI") else ""))
        # ERA5's packing leaves values just below zero (cloud ice to -1.5e-11 kg/kg at 107,348 of 1.8 million points on
        # 3 April 1974).  They mean none; the start refused them, so every such run stopped.
        below = {name: np.maximum(snapshot.fields[name], 0) for name in held if (snapshot.fields[name] < 0).any()}
        if below:
            snapshot = snapshot.with_fields(below)
        return snapshot if snapshot.analyzed_species == held or not held else replace(snapshot, analyzed_species=held)
    if not held:
        return snapshot
    return replace(snapshot, fields={name: value for name, value in snapshot.fields.items() if name not in held},
                   analyzed_species=() if getattr(snapshot, "specific_humidity_authority", False) else None)


def snapshot_boundary_species(snapshot) -> tuple[str, ...]:
    """The state masses an edge frame of this snapshot carries."""

    return tuple(name.lower() for name in snapshot.analyzed_species or ())


#: Cloud and rain a source publishes for the whole column only, by canonical name, and the snapshot's name for it.  A
#: mapping that declares one of the amounts gives its start and its edges the masses named beside it.
COLUMN_CLOUD_FIELDS = {
    "cloud_liquid_water_path": "TQC", "cloud_ice_path": "TQI", "rain_water_path": "TQR", "snow_water_path": "TQS",
    "total_water_path": "TQW", "water_vapour_path": "TQV",
    "total_cloud_cover": "CLDT", "low_cloud_cover": "CLDL", "medium_cloud_cover": "CLDM", "high_cloud_cover": "CLDH",
}
_COLUMN_MASSES = {"cloud_liquid_water_path": ("QC",), "cloud_ice_path": ("QI",), "rain_water_path": ("QR",),
                  "snow_water_path": ("QS",), "total_water_path": ("QC", "QI")}
_COLUMN_NONE = ("this source file holds no cloud water or cloud ice: the run starts with a clear sky and its edges carry "
                "water vapour only")
#: A cell gets cloud where the source's cover is at least this; where the source publishes no cover (ECMWF's cycles
#: before 2026), where the column holds at least this much cloud, kg/m2.
COVERED, COVERED_AMOUNT = 0.5, 0.05
#: Cloud goes into layers at least this saturated and within this of the column's moistest one.
SATURATED, WITHIN = 0.8, 0.15
#: ECMWF's height bands by pressure over surface pressure: low above the first number, high below the second.
BANDS = (0.8, 0.45)
#: Layers looked at: above the lowest 200 m, below the 150 hPa surface.
LOWEST_M, TOP_PA = 200.0, 15000.0
#: kg/kg.  A layer takes no more cloud than MOST and no more rain or snow than MOST_FALLING.
MOST, LEAST, MOST_FALLING, LEAST_FALLING = 5.0e-4, 1.0e-5, 5.0e-3, 1.0e-6
_CELLS_AT_ONCE = 6_000_000
#: Mappings whose cloud and rain WPS and the releases before 3.0.20 did not read, by name: under ``cloud_fields =
#: "wrf"`` their starts are clear and their edges carry vapour alone.
WRF_READS_NONE = frozenset({
    "ecmwf-open-data-ifs-oper-0p25-grib2-native", "ecmwf-ens-open-indexed-perturbed-member",
    "dwd-icon-eu-regular-latlon-pressure-grib2",
    "dwd-icon-global-13km-remapped-pressure-grib2",
    "ncep-gefs-atmos-member-pgrb2a-plus-pgrb2b-half-degree",
    "ncep-gefs-v11-flat-one-degree-member-pgrb2a-plus-pgrb2b",
    "ncep-gefs-v11-one-degree-member-pgrb2a-plus-pgrb2b",
    "ncep-narr-221-pressure-grib1",
    "noaa-rap-north-america-pressure-grib2-native",
})
#: Mappings whose start carries the five masses under "wrf" too and whose edges then carry vapour alone, as both did in
#: every release before the edges took them.
WRF_EDGES_NONE = frozenset({
    "noaa-rrfs-conus-pressure-plus-surface-grib2-native-condensate-and-rh2-state",
    "noaa-rrfs-ak-pressure-plus-surface-grib2-native-condensate-and-rh2-state",
    "noaa-rrfs-hi-pressure-plus-surface-grib2-native-condensate-and-rh2-state",
    "noaa-rrfs-pr-pressure-plus-surface-grib2-native-condensate-and-rh2-state",
    "noaa-rap-north-america-13km-rotated-pressure-grib2-condensate-and-rh2-state",
})


def left_out(source_id, choice) -> bool:
    """Whether ``cloud_fields`` leaves a mapped source's cloud and rain out of its start and its edges."""

    return choice == "wrf" and source_id in WRF_READS_NONE


def edges_left_out(source_id, choice) -> bool:
    """Whether ``cloud_fields`` leaves a mapped source's cloud and rain out of its edges."""

    return left_out(source_id, choice) or choice == "wrf" and source_id in WRF_EDGES_NONE


def edge_species(mapping, choice) -> tuple[str, ...]:
    """The masses the edges of a run from this mapping carry under ``cloud_fields``."""

    from woof.boundary_fields import mapping_boundary_species

    if edges_left_out(mapping.get("name"), choice):
        return ()
    species = mapping_boundary_species(mapping)
    if not species:
        _say(("source-none", mapping.get("name")),
             "this source publishes no cloud water, cloud ice, rain or snow: the edges of the run carry water vapour "
             "only, and a start read from it alone has a clear sky")
    return species


#: What is left of a column's water when these are taken from the first is its snow.  ECMWF publishes these five and no
#: snow.  Its total water and vapour come in steps of 0.25 kg/m2, so the remainder of one cell is uncertain by a tenth
#: of that: it is averaged over 3 by 3 cells, and less than SNOW_LEAST kg/m2 counts as none.
SNOW_BALANCE = ("total_water_path", "water_vapour_path", "cloud_liquid_water_path", "cloud_ice_path", "rain_water_path")
SNOW_LEAST = 0.05


def snow_remainder(total, *others):
    """The column's snow, kg/m2: its water less its vapour, cloud and rain.

    THE BREAKAGE THIS PREVENTS (3.0.20 before release): an ECMWF start had rain and no snow above it.  The rain fell out
    in a quarter of an hour with nothing to feed it: over Europe on 19 December 2026 the area above 10 dBZ went from 34 %
    to 4 % in 15 minutes and was back at 16 % after an hour and a half.  The files' own remainder is 83 g/m2 there,
    the snow the forecast had made for itself by hour 3 is 84.
    """

    left = np.asarray(total, dtype=np.float64) - sum(np.asarray(other, dtype=np.float64) for other in others)
    for axis in (0, 1):
        ends = np.pad(left, [(1, 1) if axis == here else (0, 0) for here in (0, 1)], mode="edge")
        left = sum(np.take(ends, range(low, low + left.shape[axis]), axis=axis) for low in (0, 1, 2)) / 3.0
    return np.where(left >= SNOW_LEAST, left, 0.0)


def column_field_items(canonical, source_id=None):
    """(snapshot name, values) of each column amount and cover a decoded frame holds.

    ``source_id`` is the mapping's name: one whose cloud is in these fields alone, and holds none, is said once.
    """

    if source_id in WRF_READS_NONE and not any(name in canonical for name in (*_COLUMN_MASSES, "cloud_water_mixing_ratio")):
        _say(("column-none",), _COLUMN_NONE)
    for name, output in COLUMN_CLOUD_FIELDS.items():
        if name in canonical:
            yield output, np.asarray(canonical[name].values, dtype=np.float64)
    if "snow_water_path" not in canonical and all(name in canonical for name in SNOW_BALANCE):
        yield "TQS", snow_remainder(*(canonical[name].values for name in SNOW_BALANCE))


def column_masses(declared) -> tuple[str, ...]:
    """The masses the column amounts among the canonical names ``declared`` give."""

    names = {mass for canonical, masses in _COLUMN_MASSES.items() if canonical in declared for mass in masses}
    if all(name in declared for name in SNOW_BALANCE):
        names.add("QS")
    if "total_water_path" in declared and "water_vapour_path" not in declared:
        names -= {"QC", "QI"} - {"QC" if "cloud_liquid_water_path" in declared else "",
                                 "QI" if "cloud_ice_path" in declared else ""}
    return tuple(name for name in ("QC", "QR", "QI", "QS") if name in names)


def saturation(temperature, pressure, xp=np):
    """(saturation mixing ratio, liquid share): over water above 0 C, over ice below -20 C, shared between."""

    liquid = xp.clip((temperature - 253.15) / 20.0, 0.0, 1.0)
    water = 611.2 * xp.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    ice = 611.2 * xp.exp(21.8745584 * (temperature - 273.16) / (temperature - 7.66))
    vapour = xp.minimum(liquid * water + (1.0 - liquid) * ice, 0.5 * pressure)
    return 0.622 * vapour / (pressure - vapour), liquid


def cloud_by_layer(*, amount, cover, temperature, pressure, qv, mass, height, surface_pressure, xp=np):
    """(cloud water, cloud ice, vapour) of each layer, kg/kg, the first axis upward.

    ``amount`` is the column's cloud in kg/m2, one array for water and ice together or a pair; ``cover`` is one array
    for the whole column or three, low, middle and high.  Each band with a cover of at least a half has its cloud in its
    moistest layers, the more the moister and, by the square root of what the air can hold, the warmer: by moisture alone
    most of the water hung as ice near the top.  Those layers are brought to saturation, without which the cloud
    evaporates in the first steps.  woof hex's column_cloud.py has the same rule.
    """

    held, liquid = saturation(temperature, pressure, xp)
    moist = xp.where((height > LOWEST_M) & (pressure > TOP_PA), qv / held, 0.0)
    weight, level = xp.zeros_like(moist), pressure / surface_pressure
    bands = ([xp.ones(moist.shape, dtype=bool)] if len(cover) == 1 else
             [level > BANDS[0], (level <= BANDS[0]) & (level > BANDS[1]), level <= BANDS[1]])
    share = xp.zeros_like(surface_pressure)
    for band, part in zip(bands, cover):
        here = xp.where(band & (moist >= SATURATED), moist, 0.0)
        least = xp.maximum(here.max(axis=0) - WITHIN, 0.0)
        weight += xp.where(here > least, (here - least) ** 2, 0.0) * xp.sqrt(held) * mass * (part >= COVERED)
        share = xp.maximum(share, part)

    def spread(part, total):
        return total * part / xp.maximum(part.sum(axis=0), 1.0e-30) / mass

    amount = [value / xp.maximum(share, COVERED) for value in amount]
    if len(amount) == 1:
        cloud = spread(weight, amount[0])
        water, ice = liquid * cloud, (1.0 - liquid) * cloud
    else:
        water, ice = spread(weight * liquid, amount[0]), spread(weight * (1.0 - liquid), amount[1])
    total = water + ice
    keep = xp.where(total > LEAST, xp.minimum(1.0, MOST / xp.maximum(total, LEAST)), 0.0)
    return water * keep, ice * keep, xp.where(keep > 0.0, xp.maximum(qv, held), qv)


def falling_by_layer(*, path, cloud, falls_here, mass, moist=None, xp=np):
    """Rain or snow of each layer, kg/kg: ``path`` kg/m2 at one mixing ratio in the layers ``falls_here``.

    That is the warm layers for rain and the cold ones for snow, from the top of the column's cloud down.  Where the
    start could hold no cloud rain is in all of its layers, and snow, given how saturated each layer is (``moist``, 0
    where none can be), from the highest layer that is SATURATED or within WITHIN of the moistest one down.

    THE BREAKAGE THIS PREVENTS (3.0.20 before release): the snow of a column without cloud filled all of its cold layers
    up to the model top.  Over the Alps on 21 December 2026 that was 48 % of the columns with snow: 24 of their 84 g/m2
    lay above 300 hPa in air at 3 to 12 % humidity over ice, drew cold cloud on the first infrared map where the source
    has none, and doubled the vapour up there within 15 minutes.
    """

    def down_from(layers):
        return xp.flip(xp.cumsum(xp.flip(layers, axis=0), axis=0), axis=0) > 0

    chosen = falls_here & down_from(cloud > 0.0)
    without = falls_here
    if moist is not None:
        here = xp.where(falls_here, moist, 0.0)
        damp = (here > 0.0) & (here >= xp.minimum(here.max(axis=0) - WITHIN, SATURATED))
        without = xp.where(damp.any(axis=0), falls_here & down_from(damp), falls_here)
    chosen = xp.where(chosen.any(axis=0), chosen, without)
    ratio = xp.maximum(path, 0.0) / xp.maximum((mass * chosen).sum(axis=0), 1.0e-30)
    return xp.where(chosen & (ratio > LEAST_FALLING), xp.minimum(ratio, MOST_FALLING), 0.0)


def column_cloud_names(fields) -> tuple[str, ...]:
    """The column amounts and covers a snapshot's fields hold."""

    return tuple(name for name in COLUMN_CLOUD_FIELDS.values() if name in fields)


def merged_column_cloud(parts):
    """One receipt from those of a domain's row blocks; None when no cloud was placed."""

    parts = [part for part in parts if part]
    if not parts:
        return None
    cells = sum(part["columns"] for part in parts)

    def mean(read):
        return round(sum(read(part) * part["columns"] for part in parts) / cells, 2)

    return {**parts[0], "columns": cells, "columns_given_cloud": sum(part["columns_given_cloud"] for part in parts),
            "mean_cloud_g_m2": {name: mean(lambda part: part["mean_cloud_g_m2"][name]) for name in ("source", "start")},
            "mean_vapour_added_g_m2": mean(lambda part: part["mean_vapour_added_g_m2"])}


def place_column_cloud(fields, *, temperature, pressure, qv, dry_mass, coord, xp=np, halo=0):
    """The column amounts in ``fields`` as masses by layer; (masses, vapour, receipt) or None when there is nothing.

    ``temperature``, ``pressure`` and ``qv`` are a start's or an edge frame's own columns.  ``xp`` is the array library
    the work runs in; what is returned is where ``qv`` is.  The first ``halo`` rows belong to the row block before this
    one: they are placed and left out of the receipt's sums.
    """

    apart, together = ("TQC", "TQI"), ("TQW", "TQV")
    amount = apart if all(n in fields for n in apart) else together if all(n in fields for n in together) else None
    cover = next((names for names in (("CLDL", "CLDM", "CLDH"), ("CLDT",)) if all(n in fields for n in names)), None)
    falling = [(name, mass) for name, mass in (("TQR", "QR"), ("TQS", "QS")) if name in fields]
    clouds = amount is not None
    if not clouds and not falling:
        if any(n in fields for n in COLUMN_CLOUD_FIELDS.values()):
            _say(("column-none",), _COLUMN_NONE)
        return None
    on_host = isinstance(qv, np.ndarray)
    home = np if on_host else xp
    nz, ny, nx = qv.shape
    placed = {name: home.zeros(qv.shape, dtype=home.float32)
              for name in ((("QC", "QI") if clouds else ()) + tuple(mass for _, mass in falling))}
    vapour, totals = qv.copy(), dict.fromkeys(("cells", "source", "start", "vapour"), 0.0)
    line = lambda values: xp.asarray(np.asarray(values, dtype=np.float64))[:, None, None]
    c1h, c2h, thick = line(coord.c1h), line(coord.c2h), -line(coord.dnw)
    step = max(1, _CELLS_AT_ONCE // max(1, nz * nx))
    for low in range(0, ny, step):
        rows = slice(low, min(low + step, ny))
        up = lambda values: xp.asarray(values[..., rows, :], dtype=xp.float64)
        t, p, q = up(temperature), up(pressure), up(qv)
        mass = (c1h * up(dry_mass) + c2h) * thick / c.G
        deep = mass * c.RD * t * (1.0 + c.RVOVRD * q) / p
        height = xp.cumsum(deep, axis=0) - 0.5 * deep
        surface = p[0] + 0.5 * mass[0] * (1.0 + q[0]) * c.G
        read = lambda name: xp.nan_to_num(up(fields[name]))
        cloud = xp.zeros_like(q)
        result = {}
        if clouds:
            parts = ([xp.maximum(read("TQC"), 0.0), xp.maximum(read("TQI"), 0.0)] if amount is apart
                     else [xp.maximum(read("TQW") - read("TQV"), 0.0)])
            covers = ([read(name) for name in cover] if cover else
                      [(sum(parts) >= COVERED_AMOUNT).astype(xp.float64)])
            result["QC"], result["QI"], moistened = cloud_by_layer(
                amount=parts, cover=covers, temperature=t, pressure=p, qv=q, mass=mass,
                height=height, surface_pressure=surface, xp=xp)
            cloud = result["QC"] + result["QI"]
            own = slice(max(0, halo - low), None)
            held = (cloud * mass).sum(axis=0)[own]
            totals["cells"] += float((held > 0.005).sum())
            totals["source"] += float(sum(part[own].sum() for part in parts))
            totals["start"] += float(held.sum())
            totals["vapour"] += float(((moistened - q) * mass)[:, own].sum())
            vapour[:, rows, :] = moistened.get() if on_host and xp is not np else moistened
        for name, kind in falling:
            snow = kind == "QS"
            result[kind] = falling_by_layer(
                path=read(name), cloud=cloud, mass=mass, xp=xp, falls_here=(t <= 273.15) if snow else (t > 273.15),
                moist=xp.where(p > TOP_PA, q / saturation(t, p, xp)[0], 0.0) if snow else None)
        for name, values in result.items():
            values = values.astype(xp.float32)
            placed[name][:, rows, :] = values.get() if on_host and xp is not np else values
    cells = float((ny - halo) * nx)
    return placed, vapour, {
        "schema": "gpuwm-column-cloud-v1", "read": [*(amount or ()), *(cover or ()), *(name for name, _ in falling)],
        "columns": int(cells), "columns_given_cloud": int(totals["cells"]),
        "mean_cloud_g_m2": {"source": round(1000.0 * totals["source"] / cells, 2),
                            "start": round(1000.0 * totals["start"] / cells, 2)},
        "mean_vapour_added_g_m2": round(1000.0 * totals["vapour"] / cells, 2)}
