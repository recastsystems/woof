"""RUC's nine soil levels from a source's four soil layers.

The RRFS start program does this step itself (NOAA's ``init_soil_properties_ruc`` at MPAS-Model 1d6e370e and 44c0849),
with two lines that leave the column with less water: the new column's water is the last level's alone instead of the sum
over the levels, and the 3 m point replaces the depth of the third layer instead of following the fourth. The start
program ships with woof, so hex does the step here for every woof it runs on: the program is given the four layers
under the names of RUC's own levels, which it interpolates to the cells and copies, and this module builds the nine
levels from them. ``1d6e370e`` names the program's own arithmetic, unchanged, for comparison with NOAA's code.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF
from .soil_handover import RUC_DEPTHS_M, RUC_NAMES, _LAYER, _soil_name, node_bounds

STEPS = ("corrected", "1d6e370e")
STEP_ENV = "WOOF_HEX_RUC_SOIL_STEP"
#: Noah's four layers (cm): the column the step is written for.
NOAH_LAYERS_CM = ((0, 10), (10, 40), (40, 100), (100, 200))


def step_choice(row, named=None):
    """(step, chosen by) for a producer row: the caller's word, then the environment's, then the row's."""
    for word, by in ((named, "--ruc-soil-step"), (os.environ.get(STEP_ENV), STEP_ENV),
                     (row["soil"].get("four_layer_step"), "the producer row")):
        if word:
            if word not in STEPS:
                raise ValueError(f"{by} {word!r} is not one of {', '.join(STEPS)}")
            return word, by
    raise ValueError("the producer row names no four_layer_step")


def carry_layers(met, out):
    """Copy ``met`` with its four soil layers under RUC's first four level names; the layers (cm), top down.

    The start program interpolates nine levels to the cells exactly as it does four layers, and then copies them, so
    the first four come out as the layers at each cell. The other five repeat the deepest layer and are not read.
    """
    from .mpasphys.rrfs.cold_start_rrfs import _wps_groups

    met, out, pairs = Path(met), Path(out), {}
    with met.open("rb") as handle:
        for name, version, _, parts in _wps_groups(handle):
            found = _LAYER.fullmatch(name)
            if found and int(found.group(2)) < int(found.group(3)):
                pairs.setdefault((int(found.group(2)), int(found.group(3))), {})[found.group(1)] = (version, parts)
    layers = sorted(pairs)
    if (len(layers) != 4 or layers[0][0] != 0 or any(a[1] != b[0] for a, b in zip(layers, layers[1:]))
            or any(set(pairs[k]) != {"ST", "SM"} for k in layers)):
        raise ValueError(f"{met.name}: the soil layers {layers} are not four that follow each other from the surface "
                         f"down, each with temperature and water; {STEP_ENV}=1d6e370e starts without this step")
    out.parent.mkdir(parents=True, exist_ok=True)
    with met.open("rb") as source, out.open("wb") as sink:
        for name, _, _, parts in _wps_groups(source):
            if not _soil_name(name):
                sink.writelines(parts)
        for level, names in enumerate(RUC_NAMES):
            for kind, name in zip(("ST", "SM"), names):
                version, parts = pairs[layers[min(level, 3)]][kind]
                metadata = bytearray(parts[1])
                at = 4 + 24 + 4 + (0 if version == 3 else 32)
                metadata[at:at + 9] = name.encode("ascii").ljust(9)
                if version != 3:
                    metadata[at - 32:at] = b"NCEP RAP Model".ljust(32)    # the program's word for RUC's level names
                sink.writelines([parts[0], bytes(metadata), *parts[2:]])
    return layers


def on_noah_layers(temperature, water, layers):
    """Four layers (layers, cells) moved to Noah's depths: the water of each depth kept, temperature linear in depth."""
    if tuple(layers) == NOAH_LAYERS_CM:
        return temperature, water
    have, want = (np.array([0.0, *(bottom for _, bottom in rows)]) for rows in (layers, NOAH_LAYERS_CM))
    share = np.maximum(0.0, np.minimum(want[1:, None], have[None, 1:]) - np.maximum(want[:-1, None], have[None, :-1]))
    share[:, -1] += np.maximum(0.0, want[1:] - np.maximum(want[:-1], have[-1]))
    middle, target = 0.5 * (have[:-1] + have[1:]), 0.5 * (want[:-1] + want[1:])
    upper = np.clip(np.searchsorted(middle, target, side="right"), 1, 3)
    weight = np.clip((target - middle[upper - 1]) / (middle[upper] - middle[upper - 1]), 0.0, 1.0)[:, None]
    return ((1.0 - weight) * temperature[upper - 1] + weight * temperature[upper],
            share @ water / np.diff(want)[:, None])


def nine_levels(skin, deep, temperature, water, *, step="corrected"):
    """RUC's nine levels (levels, cells) of temperature and water from Noah's four layers, in binary32.

    Each layer's value is held at its lower edge, with the skin above and the deep-soil temperature at 3 m. The water
    between them is scaled to the four layers' amount divided by 0.9, and a top that dries upward is dried further by
    day, as WRF's and NOAA's starts do.
    """
    f = np.float32
    skin, deep, temperature, water = (np.asarray(v, dtype=f) for v in (skin, deep, temperature, water))
    depth = np.array([0, 10, 40, 100, 200, 0], dtype=f) / f(100)
    depth[{"corrected": 5, "1d6e370e": 3}[step]] = f(3)
    t = np.concatenate([skin[None], temperature, deep[None]])
    top = (water[0] - water[1]) / f(30) * f(10) + water[0]
    w = np.concatenate([top[None], water, water[3:]])
    bucket = ((water[0] * f(0.1) + water[1] * f(0.2)) + water[2] * f(0.7)) + water[3] * f(1)
    nodes = RUC_DEPTHS_M.astype(f)
    edges = (nodes[1:] + nodes[:-1]) * f(0.5)
    thick = np.diff(np.concatenate([[f(0)], edges, nodes[-1:]]).astype(f))
    out_t, out_w = np.zeros((9, skin.size), f), np.zeros((9, skin.size), f)
    for i, z in enumerate(nodes):
        k = next(k for k in range(5) if depth[k] <= z <= depth[k + 1])
        over, under, span = depth[k + 1] - z, z - depth[k], depth[k + 1] - depth[k]
        out_t[i] = (t[k] * over + t[k + 1] * under) / span
        out_w[i] = (w[k] * over + w[k + 1] * under) / span
    held = np.zeros(skin.size, f)
    for i in range(8):
        held = (bucket if step == "1d6e370e" else held) + out_w[i] * thick[i]
    for i in range(8):
        out_w[i] = np.maximum(f(0.02), out_w[i] * bucket / (f(0.9) * held))
    drier_upward = (out_w[1] > out_w[0]) & (out_w[2] > out_w[1])
    for i, factor in enumerate((0.75, 0.8, 0.85, 0.9, 0.95)):
        out_w[i] = np.where(drier_upward, f(factor) * out_w[i], out_w[i])
    return out_t, out_w


def build_levels(init, layers, *, source_model, spacing_deg=None, convert=True):
    """Build the nine levels of a start whose first four hold the source's layers; the receipt's record of it.

    Water on ECMWF's soils is moved first to the soils RUC runs on: their wilting point lies above Noah's, so water
    placed for Noah leaves RUC's plants without any. Sea ice and open water keep what the start program gave them.
    """
    from netCDF4 import Dataset
    from .cycle.land_state import read
    from .cycle.soil_wetness import reads_as_published, source_water_on

    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_mask(False)
        land = np.asarray(read(data["landmask"])) == 1
        land &= np.asarray(read(data["seaice"])) <= 0
        soil = np.asarray(read(data["isltyp"]), dtype=np.int64)[land]
        temperature, water = (np.asarray(read(data[name]))[land, :4].T for name in ("tslb", "smois"))
        record = {"moisture": "as published"}
        if not reads_as_published(source_model):
            record = {"moisture": "as published: --soil-remap off"}
            if convert:
                place = [np.degrees(np.asarray(read(data[name]), dtype=np.float64))[land] for name in ("latCell", "lonCell")]
                water, conversion = source_water_on("ruc", water.astype(np.float64), soil, source_model=source_model,
                                                    land=soil != 14, latitude=place[0], longitude=place[1],
                                                    spacing_deg=spacing_deg)
                record = {"moisture": "moved to RUC's soils, then to its levels", "conversion": conversion}
        temperature, water = on_noah_layers(temperature, water, layers)
        new = nine_levels(np.asarray(read(data["skintemp"]))[land], np.asarray(read(data["tmn"]))[land], temperature, water)
        for name, values in zip(("tslb", "smois"), new):
            whole = np.asarray(read(data[name])).copy()
            whole[land] = values.T
            data[name][...] = whole.reshape(data[name].shape)
    metre = np.minimum(node_bounds(RUC_DEPTHS_M), 1.0)
    return {**record, "land_cells": int(land.sum()), "mean_water_of_the_top_metre_mm": {
        "source_on_noah_layers": round(1000 * float(np.mean(np.array([0.1, 0.3, 0.6]) @ water[:3])), 1),
        "ruc_levels": round(1000 * float(np.mean(np.diff(metre) @ new[1])), 1)} if land.any() else None}
