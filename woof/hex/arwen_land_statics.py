"""The init's land fields on the WOOF-ArWen route, and MPAS's landuse_init_forMPAS start of albedo and emissivity.

THE BREAKAGE THIS PREVENTS.  woof's column seam is built without a land-use start, so its driver fills one value over
the whole mesh: albedo and background albedo 0.20, emissivity 0.95, snow albedo 0.65, green fraction 10 to 90 per cent.
Until woof hex 0.7.15 only the frozen Noah-MP row replaced one of them (shdmax); the RUC and Noah suites replaced none.
Open water kept albedo 0.20 for the whole forecast where MPAS has 0.08, and RUC land took 0.20 where the start's own
background runs from 0.08 (forest) to 0.4 (desert).  RUC took its leaf area from the table: 5.1 over Iowa on 21 May,
where the start's monthly field, which NOAA's RRFS and HRRR give RUC, has 0.9."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

#: The sealed mapping's name for each field: the engine carrier it fills, and its largest admissible value.
FIELDS = {"shdmax": ("shdmax", 100.0), "shdmin": ("shdmin", 100.0), "sfc_albbck": ("albbck", 1.0),
          "snoalb": ("snoalb", 1.0), "snowc": (None, 1.0), "lai": ("lai", 20.0),
          "ice_thickness": (None, 100.0)}
WATER_ALBEDO, LANDUSE, WATER, ICE = 0.08, "MODIFIED_IGBP_MODIS_NOAH", 17, 15


def sealed(values: Mapping, ncol: int, exact) -> dict[str, np.ndarray]:
    """The land fields ``values`` carries, checked (``exact`` is the sealed mapping's array check)."""
    out = {}
    for name, (_, top) in FIELDS.items():
        if name == "shdmax" or name not in values:
            continue
        value = exact(values, name, dtype=np.dtype(np.float32), shape=(ncol,))
        if not np.all(np.isfinite(value)) or value.min() < 0.0 or value.max() > top:
            raise ValueError(f"{name} must be finite and within 0 to {top:g}")
        out[name] = value
    return out


def surface_start(values: Mapping, *, xice_threshold: float) -> dict[str, np.ndarray]:
    """Albedo, emissivity and their backgrounds at the start, as mpas_atmphys_landuse.F sets them with
    config_sfc_albedo true: the start's background albedo, the snow albedo where snow covers more than half the cell,
    the land-use table's emissivity, and the ice row mixed with open water where there is sea ice.  The background under
    snow stays the snow-free one (MPAS writes the ice row's there, and the land surface reads it as bare ground)."""
    from woof.core.landuse import load_landuse_table
    table = load_landuse_table(LANDUSE)
    day, south = int(values["start_time"].timetuple().tm_yday), np.asarray(values["latitude_deg"]) < 0.0
    season = 2 if day < 105 or day >= 288 else 1
    season = np.where(south, 3 - season, season) if table.luseas > 1 else np.ones(south.shape, np.int64)
    category = np.asarray(values["ivgtyp"], np.int64)
    category = np.where(category == 0, WATER, category)
    f32 = np.float32
    emiss = table.values[season - 1, category - 1][..., 2].astype(f32)
    water = np.asarray(values["xland"]) >= 1.5
    background = np.where(water, f32(WATER_ALBEDO), values["sfc_albbck"]).astype(f32)
    albedo = np.where((values["snowc"] > 0.5) & ~water, values["snoalb"], background).astype(f32)
    ice_row = table.values[season - 1, ICE - 1]
    xice = np.asarray(values["xice"], f32)
    ice = xice >= f32(xice_threshold)
    ice_albedo, ice_emiss = (ice_row[..., 0] / 100.0).astype(f32), ice_row[..., 2].astype(f32)
    return dict(albbck=np.where(ice, ice_albedo, background).astype(f32),
                embck=np.where(ice, ice_emiss, emiss).astype(f32),
                albedo=np.where(ice, xice * ice_albedo + (f32(1) - xice) * f32(WATER_ALBEDO), albedo).astype(f32),
                emiss=np.where(ice, xice * ice_emiss + (f32(1) - xice) * f32(0.98), emiss).astype(f32))


def start_ice(seam, thickness) -> dict | None:
    """Start woof's sea ice at the start's own thickness (``ice_thickness``, 0 where it has none, where 1 m stays), as a
    woof run does; None with no such ice in the seam, a run that names its own thickness, or an engine before 3.1.0.
    """
    from woof.ocean import seaice
    fields, cfg = seam._driver.fields, seam._cfg
    if "ice_volume" not in fields or not hasattr(seaice, "start_thickness"):
        return None
    taken = seaice.start_thickness(np.asarray(thickness, np.float32).reshape(fields["tsk"].shape), fields["tsk"].shape, cfg)
    if taken is None:
        return None
    fields["ice_thickness"][...] = taken[0]
    seaice.cold_seed_in_place(fields, cfg, frozenset(seaice.STATE))
    ice = (fields["ice_volume"] > 0) & taken[1]
    return {"engine_fill": [float(cfg.seaice_initial_thickness)] * 2, "cells": int(ice.sum()),
            "start": [float(taken[0][ice].min()), float(taken[0][ice].max())] if bool(ice.any()) else None}


def bind(seam, values: Mapping) -> dict:
    """Write them into the driver's carriers, before the seam's first step.  Returns what changed."""
    fields = seam._driver.fields
    todo = {FIELDS[name][0]: values[name] for name in ("shdmin", "shdmax", "snoalb") if name in values}
    if all(name in values for name in ("sfc_albbck", "snoalb", "snowc")):
        threshold = values.get("xice_threshold")
        todo.update(surface_start(values, xice_threshold=0.02 if threshold is None else float(threshold)))
        for name in ("albsol", "albbcksol"):
            todo[name] = todo[{"albsol": "albedo", "albbcksol": "albbck"}[name]]
    if "lai" in values and seam._driver.ruc_params is not None:
        # RUC keeps the start's leaf area (rdlai2d), as mpas_atmphys_driver_lsm.F always has it.
        from dataclasses import replace
        seam._cfg = replace(seam._cfg, rdlai2d=True)
        seam._driver.ruc_params.rdlai2d = True
        todo["lai"] = values["lai"]
    receipt = {}
    for name, value in todo.items():
        if name not in fields:      # no land surface, or a carrier only one option has
            continue
        target = fields[name]
        receipt[name] = {"engine_fill": [float(target.min()), float(target.max())],
                         "start": [float(value.min()), float(value.max())]}
        if hasattr(target, "__cuda_array_interface__"):
            import cupy
            value = cupy.asarray(value)
        target[...] = value.astype(target.dtype).reshape(target.shape)
    ice = start_ice(seam, values["ice_thickness"]) if "ice_thickness" in values else None
    return {**receipt, "ice_thickness": ice} if ice else receipt
