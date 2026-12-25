"""The temperature of water that is not ice: a source's own water, and never below freezing.

A source whose land-sea mask is a fraction (ECMWF's, DWD's, Canada's) publishes one skin temperature for a whole cell,
land and water together.  Taken for water, a cell with a third of winter land in it started a harbour at -4 C and a lake
at -15 C, with no ice, and nothing warmed it afterwards.
"""
from __future__ import annotations

import numpy as np

#: K.  Water without ice starts no colder than this: a lake at the freezing point of fresh water, the sea at that of
#: sea water.
FRESH_WATER_FREEZES_K, SEA_WATER_FREEZES_K = 273.15, 271.35
#: A source cell is all water up to this land fraction, and all land from the second one.
WATER_CELL, LAND_CELL = 0.05, 0.9
#: How far, in source cells, a shared cell looks for one that is all water, and for one that is all land.
NEAR_CELLS = 3.0


def beyond_wps(policy=None) -> bool:
    """Whether a run takes these rules: not under strict numerics nor ``wrf_compat``, which are WPS's own answer."""

    from woof import numerics

    return numerics.peek() != "strict" and policy != "wrf_compat"


def water_skin(skin, landsea, target_y, target_x, *, native, workers=None):
    """``skin`` with the water's own temperature in every source cell that is part land and called water, or None.

    Such a cell takes the nearest cell that is all water within :data:`NEAR_CELLS`.  Where there is none it takes what
    is left of its own temperature without its land's share, the land being the nearest cell that is all land.  Only
    the source cells the targets lie among are looked at.  None means that no such cell is there.
    """

    skin, landsea = np.asarray(skin, dtype=np.float64), np.asarray(landsea, dtype=np.float64)
    shared = np.isfinite(skin) & (landsea > WATER_CELL) & (landsea <= 0.5)
    inside = np.zeros(skin.shape, dtype=bool)
    margin = 4
    rows, columns = (slice(max(int(np.floor(np.min(at))) - margin, 0), int(np.ceil(np.max(at))) + margin + 1)
                     for at in (target_y, target_x))
    inside[rows, columns] = True
    shared &= inside
    if not shared.any():
        return None
    at = np.nonzero(shared)
    where = np.indices(skin.shape, dtype=np.float64)

    def nearest(cells):
        found = np.full(at[0].size, np.nan)
        if cells.any():
            values, _ = native.wps_masked_chain(
                np.stack([skin, *where]), cells, None, at[0].astype(np.float64), at[1].astype(np.float64),
                np.ones(at[0].size, dtype=bool), ("search",), mode="plain", fill_value=np.nan, workers=workers)
            near = np.hypot(values[1] - at[0], values[2] - at[1]) <= NEAR_CELLS
            found = np.where(near, values[0], np.nan)
        return found

    water = nearest(np.isfinite(skin) & (landsea <= WATER_CELL))
    land = nearest(np.isfinite(skin) & (landsea >= LAND_CELL))
    own, part = skin[at], landsea[at]
    left = np.clip((own - part * land) / (1.0 - part), own - 10.0, own + 10.0)
    out = skin.copy()
    out[at] = np.where(np.isfinite(water), water, np.where(np.isfinite(left), left, own))
    return out


def raise_to_freezing(values, water, lake, ice_fraction=None):
    """(values, receipt): open water no colder than it freezes; None when every cell was warm enough."""

    floor = np.where(lake, FRESH_WATER_FREEZES_K, SEA_WATER_FREEZES_K)
    cold = water & (values < floor)
    if not cold.any():
        return values, None
    open_cold = cold if ice_fraction is None else cold & (np.nan_to_num(np.asarray(ice_fraction)) < 0.5)
    receipt = {"cells": int(open_cold.sum()), "lake_cells": int((open_cold & lake).sum()),
               "coldest_K": round(float(values[open_cold].min()), 2) if open_cold.any() else None,
               "lake_K": FRESH_WATER_FREEZES_K, "sea_K": SEA_WATER_FREEZES_K}
    return np.where(cold, floor, values), receipt
