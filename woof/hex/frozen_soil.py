"""Opt-in: a start's frozen soil brought nearer to 0 C, where HRRR, RRFS or RAP gave it too cold.

Their frozen soil is 4 to 6 C colder than thermometers say at 5, 10 and 20 cm, with and without snow; soil above freezing
is right. ``WOOF_HEX_FROZEN_SOIL=repaired`` (experimental, off by default) repairs it at the start; without it, and in
strict numerics, the start keeps the source's own. woof measures the source models in one table
(``soil_temperature_repairs`` in woof/data/soil/land-state.v1.json) and repairs with one function
(woof/ingest/frozen_soil.py); this module applies both to a finished start. A fifth of what lies below 0 C stays, and no
level gets warmer than the surface plus 0.5 C for each centimetre of depth. The surface value itself stays.

The water stays. A start holds no liquid water of its own (``sh2o`` is 0 until the first step), so every land model splits
the water from the repaired temperature. A source is known by the label its first guess carries (``map_source``), and only
cells in the row's box change: Alaska's ground can be frozen for good.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_FROZEN_SOIL"
CHOICES = ("repaired", "published")
FREEZING_K = 273.15
_LAND_ICE = 16


def choice() -> tuple[str, str]:
    """(repaired or published, who chose it)."""
    from . import numerics
    named = os.environ.get(ENV, "").strip().lower()
    if named:
        if named not in CHOICES:
            raise ValueError(f"{ENV}={named!r} is not one of {', '.join(CHOICES)}")
        return ("published", "strict numerics") if named == "repaired" and numerics.is_strict() else (named, ENV)
    return "published", "default"


def soil_label(met) -> str | None:
    """The ``map_source`` of a first guess's soil temperature."""
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(Path(met)) as reader:
        for field in reader.iter_fields(load_values=False):
            if field.field.startswith(("SOILT", "ST0", "ST1")):
                return field.map_source.strip()
    return None


def repair(init, met) -> dict:
    """Repair the start ``init`` made from the first guess ``met``; the receipt."""
    from netCDF4 import Dataset

    wanted, chosen_by = choice()
    record = {"schema": "hex.frozen-soil/v1", "applied": False, "choice": wanted, "chosen_by": chosen_by}
    if wanted == "published":
        return record
    try:
        from woof.ingest.frozen_soil import repair_row
    except ImportError:
        return {**record, "reason": "the installed woof has no table of sources with too cold frozen soil"}
    label = soil_label(met)
    row = repair_row(label, key="map_sources")
    if row is None:
        return {**record, "reason": f"no row for the source {label!r}"}
    record.update(row=row["id"], map_source=label)
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_mask(False)
        return {**record, **repair_open(data, row)}


def repair_carried(data, row_id, cells) -> dict:
    """The soil of a source laid on ``cells`` of an open start (``hrrr_surface_carry``), by the row ``row_id``."""
    wanted, chosen_by = choice()
    record = {"row": row_id, "choice": wanted, "chosen_by": chosen_by, "applied": False}
    if wanted == "published":
        return record
    try:
        from woof.ingest.frozen_soil import rows
    except ImportError:
        return {**record, "reason": "the installed woof has no table of sources with too cold frozen soil"}
    return {**record, **repair_open(data, next(row for row in rows() if row["id"] == row_id), cells=cells)}


def repair_open(data, row, *, cells=None) -> dict:
    """Repair the soil of ``cells`` (every land cell) of an open start by woof's ``row``."""
    from woof.ingest.frozen_soil import inside_box, repair_temperature

    missing = [name for name in ("tslb", "zs", "landmask", "latCell", "lonCell") if name not in data.variables]
    if missing:
        return {"applied": False, "reason": f"the start has no {', '.join(missing)}"}
    flat = lambda name: np.asarray(data[name][...]).reshape(-1)
    land = flat("landmask") == 1
    for ice in ("seaice", "xice"):
        if ice in data.variables:
            land &= ~(flat(ice) > 0)
    if "isltyp" in data.variables:
        land &= flat("isltyp") != _LAND_ICE
    if cells is not None:
        land &= cells
    land &= inside_box(*(np.degrees(flat(name).astype(np.float64)) for name in ("latCell", "lonCell")), row)
    soil = np.asarray(data["tslb"][...])
    old = soil.reshape(land.size, -1).T
    depths = np.asarray(data["zs"][...], dtype=np.float64).reshape(-1, old.shape[0])[0]
    new = repair_temperature(old, depths, row, cells=land).astype(old.dtype)
    changed = new != old
    if changed.any():
        data["tslb"][...] = new.T.reshape(soil.shape)
    mean = lambda values, k: round(float(values[k][changed[k]].astype(np.float64).mean()) - FREEZING_K, 2) if changed[k].any() else None
    levels = range(len(depths))
    return {"applied": bool(changed.any()), "factor": float(row["factor"]), "land_cells": int(land.sum()),
            "cells": int(changed.any(axis=0).sum()), "depths_cm": [round(100.0 * float(depth), 1) for depth in depths],
            "frozen_mean_c_before": [mean(old, k) for k in levels], "frozen_mean_c_after": [mean(new, k) for k in levels]}


def spoken(receipt) -> str | None:
    """The line a start prints when it repaired soil."""
    if not receipt.get("applied"):
        return None
    k = min(range(len(receipt["depths_cm"])), key=lambda k: abs(receipt["depths_cm"][k] - 10.0))
    before, after = receipt["frozen_mean_c_before"][k], receipt["frozen_mean_c_after"][k]
    means = "" if before is None else f" (mean at {receipt['depths_cm'][k]:g} cm {before:.1f} -> {after:.1f} C)"
    return (f"init: frozen soil: {receipt['row']} holds it too cold; {receipt['cells']:,} of {receipt['land_cells']:,} land "
            f"cells brought nearer to 0 C{means}; asked for by {ENV}")
