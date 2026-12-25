"""The gfs_v17 start's water table, put in balance with the start's deepest soil layer.

GFS v17 runs Noah-MP with ``iopt_run = 1`` (the simple groundwater model, Niu et al. 2007): each step its
``groundwater`` routine moves water between the deepest soil layer (1 to 2 m, node at 1.5 m) and an unconfined
aquifer whose water table ``zwt`` sits below it, at the rate

    qin = -ka * (wh_zwt - wh) / ((zwt - 1.5) * 1000)   [mm s-1, positive down]
    wh_zwt = -zwt * 1000,   wh = smpfz - 1500,   smpfz = max(-120000, 0.8 * -psisat * 1000 * s ** -bexp)   [mm]

with ``s`` the layer's total water over its porosity and ``ka`` half the sum of the layer's conductivity and its
saturated conductivity, capped at 10 mm a step.  The start has no Noah-MP state (no analysis hex starts from carries
one), so the engine's start (``woof.gfs_v17_start``, the ccpp-physics ``noahmp_init`` cold start) puts the aquifer at
4900 mm and the water table at 2.5 m on every land cell, whatever the soil above it holds.  Where the deepest layer is
drier than the balance with a water table at 2.5 m (suction above 1.25 m of water: most loams, clays and silts
below about three quarters of saturation), the aquifer feeds it at up to half its saturated conductivity: from an ICON
start of 4 Dec 2026 00Z the 1 to 2 m layer's land mean went 0.340, 0.363, 0.377, 0.385 at 0, 1, 3 and 6 h while the
three layers above moved less than 0.001; the GFS start of the same time holds about the same deep moisture and is
pulled the same way.  Where it is wetter, the layer drains into the aquifer until the aquifer's 5000 mm cap.

This module puts each land cell's water table where ``qin`` is zero for the start's own deepest layer:

    zwt = 1.5 - smpfz / 1000   [m],   wa = wt = (25 + 2 - zwt) * 1000 * 0.2   [mm]

(the inverse of the routine's own ``zwt = (2 + 25) - wa / 1000 / 0.2``), kept inside what the routine holds below the
soil column: an aquifer of 0 to 4999 mm, a water table 2.005 to 27 m deep (at 5000 mm the table reaches the soil
bottom and the routine changes branch).  The soil moisture is the analysis's, untouched; only the invented aquifer
moves.  Glacier cells (Noah-MP's glacier branch has no aquifer) keep the cold start's values.

The balance is the default. Evergreen broadleaf forest keeps the cold start's 2.5 m where the balance is deeper: its trees
draw on water below the 2 m of soil the model has, and at the end of the dry season, when the analysis has that soil dry, the
balance took it from them. 60 km globe of 8 Dec 2026 12Z, 6 h (18Z, afternoon over the Amazon), against the 2.5 m table:

    1-2 m soil water, change in 6 h, land mean    0.053 with 2.5 m    0.004 balance, no forest rule    0.011 as it is now
    outside that forest                           0.051               0.003                            0.004
    2 m temperature in the forest                                     +0.27 K                          -0.003 K
    mean absolute error, 165 South American       2.75 K              2.94 K                           2.82 K
    and 2,283 stations in daylight in all         1.37 K              1.39 K                           1.38 K

Strict numerics, ``WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE=0`` and ``GPUWM_HEX_GFS_V17_UFS_WATER_TABLE=1`` keep the cold start's
2.5 m on every land cell, as UFS and 0.7.13 have it.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

#: The environment switch that keeps the ccpp-physics cold start's water table (2.5 m, 4900 mm everywhere).
UFS_SWITCH = "GPUWM_HEX_GFS_V17_UFS_WATER_TABLE"
#: The environment switch of the balance: on by default, 0 keeps the cold start's.
BALANCE_SWITCH = "WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE"
#: MODIS evergreen broadleaf forest: its roots reach water below the 2 m of soil the model has (see the module's text).
RAINFOREST = 2
#: The deepest GFS soil layer's node depth (m): zsoil -1.0 and -2.0.
NODE_M = 1.5
#: Noah-MP groundwater constants (module_sf_noahmplsm groundwater, and the cold start's zwt from wa).
ROUS, CMIC, SMPFZ_FLOOR_MM, AQUIFER_TOP_M = 0.2, 0.80, -120000.0, 25.0 + 2.0
#: The aquifer's range the start uses (mm): 5000 is the routine's cap, at which the table reaches the soil bottom.
WA_MIN_MM, WA_MAX_MM = 0.0, 4999.0
#: The cold start's aquifer (mm): a water table at 2.5 m.
COLD_WA_MM = 4900.0
#: Off-land fill of the start's Noah-MP fields.
MISSING = 9.0e20


def _on(name: str, default: str = "") -> bool:
    return (os.environ.get(name, "").strip().lower() or default) in ("1", "true", "yes", "on")


def ufs_water_table() -> bool:
    """True (the cold start's 2.5 m) in strict numerics, with the UFS switch, or with the balance switched off."""
    from .numerics import is_strict
    return is_strict() or _on(UFS_SWITCH) or not _on(BALANCE_SWITCH, "1")


def balanced_water_table(smc4, stype, vtype, table: dict):
    """(zwt m, wa mm, cells set) for each cell: the water table in balance with the deepest layer's total water
    ``smc4`` (m3 m-3) on STATSGO soil type ``stype`` (1-based) and MODIS vegetation ``vtype``.  ``table`` is the
    engine's :func:`woof.gfs_v17_start.read_noahmp_table` (STATSGO bexp, smcmax, psisat; isice, isurban), the values
    the cold start and the run read.  Cells with no valid soil type, glacier cells and non-finite moisture come back
    NaN (the caller keeps what it has there)."""
    isice, isurban = int(table["isice"]), int(table["isurban"])
    smc4 = np.asarray(smc4, np.float64)
    stype = np.asarray(stype).astype(np.int64)
    vtype = np.asarray(vtype).astype(np.int64)
    nsoil = np.asarray(table["bexp"]).size
    ok = (stype >= 1) & (stype <= nsoil) & (vtype != isice) & np.isfinite(smc4) & (np.abs(smc4) < MISSING)
    k = np.clip(stype, 1, nsoil) - 1
    smcmax = np.where(vtype == isurban, 0.45, np.asarray(table["smcmax"], np.float64)[k])
    bexp, psisat = np.asarray(table["bexp"], np.float64)[k], np.asarray(table["psisat"], np.float64)[k]
    s = np.clip(np.where(ok, smc4, 0.0) / smcmax, 0.01, 1.0)
    smpfz = np.maximum(SMPFZ_FLOOR_MM, CMIC * (-psisat * 1000.0 * s ** (-bexp)))
    zwt_eq = NODE_M - smpfz / 1000.0
    wa = np.clip((AQUIFER_TOP_M - zwt_eq) * 1000.0 * ROUS, WA_MIN_MM, WA_MAX_MM)
    # Rainforest keeps the cold start's 2.5 m where the balance is deeper: the trees' own water below 2 m.
    wa = np.where(vtype == RAINFOREST, np.maximum(wa, COLD_WA_MM), wa)
    zwt = AQUIFER_TOP_M - wa / 1000.0 / ROUS
    return np.where(ok, zwt, np.nan), np.where(ok, wa, np.nan), ok


def balance_start(start: Path, table_path: Path) -> dict:
    """Rewrite ``gfs_zwtxy``, ``gfs_waxy`` and ``gfs_wtxy`` of the gfs_v17 start file in place on its land cells.
    Returns the receipt entry (also what the run's first line says)."""
    from netCDF4 import Dataset
    from woof.gfs_v17_start import read_noahmp_table
    if ufs_water_table():
        return {"rule": "ufs-cold-start", "switch": BALANCE_SWITCH,
                "about": "the ccpp-physics cold start's water table, 2.5 m (aquifer 4900 mm) on every land cell"}
    table = read_noahmp_table(table_path)
    with Dataset(start, "r+") as d:
        d.set_auto_mask(False)
        get = lambda name: np.asarray(d[name][:], np.float64).reshape(-1)
        zwt0 = get("gfs_zwtxy")
        land = np.abs(zwt0) < MISSING
        zwt, wa, ok = balanced_water_table(get("gfs_smc4"), get("gfs_stype"), get("gfs_vtype"), table)
        ok &= land
        shape = d["gfs_zwtxy"].shape
        for name, value in (("gfs_zwtxy", zwt), ("gfs_waxy", wa), ("gfs_wtxy", wa)):
            old = get(name)
            d[name][:] = np.where(ok, value, old).reshape(shape)
    moved = ok & (np.abs(zwt - zwt0) > 1e-9)
    z = zwt[ok]
    return {"rule": "balance with the deepest soil layer", "switch": BALANCE_SWITCH,
            "land_cells": int(land.sum()), "cells_set": int(ok.sum()), "cells_moved": int(moved.sum()),
            "zwt_m": {"mean": float(z.mean()) if z.size else None,
                      "p10": float(np.percentile(z, 10)) if z.size else None,
                      "p90": float(np.percentile(z, 90)) if z.size else None},
            "cells_at_floor_2.005_m": int((ok & (wa >= WA_MAX_MM)).sum()),
            "cells_at_ceiling_27_m": int((ok & (wa <= WA_MIN_MM)).sum())}


def first_line(entry: dict) -> str:
    if entry.get("rule") == "ufs-cold-start":
        return "gfs_v17 start: water table 2.5 m on every land cell, the ccpp-physics cold start"
    z = entry["zwt_m"]
    return (f"gfs_v17 start: water table in balance with the 1-2 m soil layer on {entry['cells_set']} of "
            f"{entry['land_cells']} land cells (mean {z['mean']:.2f} m, 10-90% {z['p10']:.2f}-{z['p90']:.2f} m; "
            f"the cold start's 2.5 m everywhere wetted or drained that layer from the first step; "
            f"{BALANCE_SWITCH}=0 keeps that)")
