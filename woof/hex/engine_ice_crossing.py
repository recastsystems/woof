"""Sea-ice crossings of woof's prognostic ice on the suite route, and the Noah-MP layout that follows them.

On the selectable-suite backend woof's own thermodynamic sea ice stays the ocean-ice owner (``seaice_prognostic``,
on by default; the hex hook that retires it is installed only when hex owns the ice, i.e. with a coupled hex ocean).
Its ``ice_step`` rewrites XICE every step: melt shrinks the area (dA/A = dV/2V) and open-water freezing grows it.
The hex constructor carries MPAS's categories, in which a sea-ice column is ``xland = 1`` with ``ivgtyp = ISICE``
(mpas_atmphys_landuse.F).  When such a column melts below Noah-MP's ``xice_threshold`` nothing converted it back to
water, so Noah-MP's per-step layout (``land and vegtyp == ISICE``) classified an ocean column as GLACIER and was about
to run the land-ice scheme over open water.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 demo pair, global 10 km L127 tempo_edmf on 8 cards, 2026-11-27): one ice-edge
column on rank 6 melted below 0.02 at step 907 (15.1 h) and the forecast stopped with "Arwen NoahMP census/provenance
differs from executed layout authority" (sea_ice 142570 -> 142569, glacier 150805 -> 150806).  The census check was
right: the column was about to run the wrong surface scheme.  The authority it compared with was the init's
classification, which is only the layout while no column crosses.

What this does, once per step before the physics (the point at which the previous step's ice_step has written XICE
and this step's Noah-MP has not yet classified): every crossing is converted with the category flip MPAS's
sst_update applies when the sea-ice analysis crosses the threshold (mpas_atmphys_update_surface.F:114-326, ported in
woof.hex.mpasphys.surface_update_v842 ``sst_update``): melted ice becomes open water (xland 2, ISWATER, soil 14, no
snow, water albedo and emissivity, soil at 273.16 K, saturated), new ice becomes sea ice (xland 1, ISICE, soil 16,
ice albedo and emissivity, soil at the skin temperature).  The skin temperature and the surface fluxes stay the ice
owner's: its ice_step already blends them as open water once the area is gone.  Then the Noah-MP classification is
re-derived from the converted fields and becomes the census authority for the step, so the check compares like with
like and still refuses any column whose executed class differs.

Only columns that cross are touched.  Which columns may cross is fixed from the init (stateless across rollback and
restart): ocean-ice columns (``ice_ocean_mask``) that were sea ice or open water at the init.  Land ice (glacier at
the init) and lakes never convert.  A column that was open water with ice at the init (no category flip by the init)
keeps its init categories.  A step with no crossing writes nothing: the forecast is byte-identical to before.

From gpuwm 3.0.8 (ea645aa438) the engine's own ice step converts a melt crossing in the step it happens, by WRF's
rule (the surface driver of WRF v4.6.1: the same categories, soil at the SST rather than 273.16 K; Noah-MP reads
neither on a water column), so on such an engine the melt half here finds nothing at a crossing.  It stays: it is
the only conversion of a column whose XICE is below the threshold under sea-ice categories without a crossing inside
an ice step (a seam rebuilt from the constructor with the ice carried), and the conversion on an engine without the
rule.  The freeze half is hex's alone.  tests/test_engine_ice_crossing.py runs both against the engine's kernel.
"""
from __future__ import annotations

import sys
from typing import Any, Mapping

import numpy as np

#: The prefix of the one line a conversion prints (rank-local counts).  A run that crosses shows it; a run that
#: does not never prints it.
LOG_PREFIX = "[engine-ice-crossing]"


def _xp(array):
    try:
        import cupy as cp
    except ImportError:  # CPU tests
        return np
    return cp.get_array_module(array)


def engine_ice_live(seam: Any) -> bool:
    """woof's prognostic sea ice is active on this seam (its state is in the field dictionary) under Noah-MP."""
    driver = getattr(seam, "_driver", None)
    fields = getattr(driver, "fields", None)
    return (fields is not None and "ice_volume" in fields and "ice_ocean_mask" in fields
            and getattr(driver, "noahmp_params", None) is not None)


class EngineIceCrossings:
    """Per-seam converter.  ``init`` holds the constructor's xland, xice and ivgtyp (the rank's own columns)."""

    def __init__(self, seam: Any, init: Mapping[str, Any]):
        driver = seam._driver
        f = driver.fields
        params = driver.noahmp_params
        xp = _xp(f["xland"])
        self.xp = xp
        self.threshold = np.float32(params.xice_threshold)
        self.isice = int(params.land_use.isice)
        self.iswater = int(params.land_use.iswater)
        shape = f["xland"].shape
        size = int(np.prod(shape))
        arrays = {}
        for name in ("xland", "xice", "ivgtyp"):
            host = np.asarray(init[name])
            if host.size != size:
                raise ValueError(f"engine-ice crossing: init {name} holds {host.size} columns, the seam {size}")
            arrays[name] = host.reshape(shape)
        thr = self.threshold
        land0 = arrays["xland"].astype(np.float32) < np.float32(1.5)
        ice0 = arrays["xice"].astype(np.float32) >= thr
        ice_category0 = land0 & (arrays["ivgtyp"].astype(np.int64) == self.isice) & ice0
        water0 = ~land0
        water_with_ice0 = water0 & ice0
        self.may_melt = xp.asarray(ice_category0 | water0)
        self.may_freeze = xp.asarray((water0 & ~water_with_ice0) | ice_category0)
        self.conversions = {"melted": 0, "froze": 0}
        # One line at seam build, so a run's log shows the converter armed before any crossing can happen.
        print(f"{LOG_PREFIX} armed: woof prognostic sea ice owns XICE on this rank's {size} columns; "
              f"{int(ice_category0.sum())} sea-ice and {int((water0 & ~water_with_ice0).sum())} open-water columns "
              f"may convert if they cross xice {float(thr):g}", file=sys.stderr, flush=True)

    def _counts(self, f, extra=()):
        xp = self.xp
        from woof.core.noahmp_runtime import classify_noahmp_surface
        masks = classify_noahmp_surface(f["xland"], f["xice"], f["ivgtyp"],
                                        xice_threshold=float(self.threshold), isice=self.isice)
        parts = [*extra, *(masks[k].sum() for k in ("sflx_land", "open_water", "sea_ice", "glacier"))]
        values = xp.stack([xp.asarray(p, dtype=xp.int64) for p in parts])
        values = values.get() if hasattr(values, "get") else values
        return [int(v) for v in values.tolist()]

    def step(self, seam: Any, *, step: int | None = None) -> dict[str, int]:
        """Convert this step's crossings in place; return the Noah-MP census the step's layout must execute."""
        xp = self.xp
        f = seam._driver.fields
        thr = self.threshold
        xland, xice, ivgtyp = f["xland"], f["xice"], f["ivgtyp"]
        ocean = f["ice_ocean_mask"] > np.float32(0)
        land = xland < np.float32(1.5)
        melted = self.may_melt & ocean & land & (ivgtyp == self.isice) & (xice < thr)
        froze = self.may_freeze & ocean & ~land & (xice >= thr)
        counts = self._counts(f, (melted.sum(), froze.sum()))
        n_melted, n_froze, census = counts[0], counts[1], counts[2:]
        if n_melted or n_froze:
            self._flip(f, melted, froze)
            census = self._counts(f)
            self.conversions["melted"] += n_melted
            self.conversions["froze"] += n_froze
            print(f"{LOG_PREFIX} step {step}: {n_melted} sea-ice column(s) melted below xice "
                  f"{float(thr):g} -> open water, {n_froze} open-water column(s) froze -> sea ice; Noah-MP layout "
                  f"follows: land {census[0]}, water {census[1]}, sea_ice {census[2]}, glacier {census[3]} "
                  "(this rank's columns)", file=sys.stderr, flush=True)
        return {"land": census[0], "water": census[1], "sea_ice": census[2], "glacier": census[3]}

    def _flip(self, f, melted, froze):
        """mpas_atmphys_update_surface.F's two conversions (woof.hex.mpasphys.surface_update_v842 sst_update)."""
        xp = self.xp
        x = f["xice"]

        def put(name, mask, value):
            if name not in f:
                return
            target = f[name]
            m = mask if target.ndim == mask.ndim else mask[None]
            v = value if not hasattr(value, "shape") or value.ndim == target.ndim else value[None]
            target[...] = xp.where(m, xp.asarray(v).astype(target.dtype), target)

        f32 = np.float32
        sst = f["sst"] if "sst" in f else f["tsk"]
        # Sea ice -> open water.
        put("ivgtyp", melted, self.iswater)
        put("isltyp", melted, 14)
        put("vegfra", melted, f32(0))
        put("xland", melted, f32(2))
        put("tmn", melted, sst)
        for name in ("snowc", "snow", "snowh"):
            put(name, melted, f32(0))
        for name, value in (("albedo", .08), ("albbck", .08), ("emiss", .98), ("embck", .98)):
            put(name, melted, f32(value))
        put("tslb", melted, f32(273.16))
        put("smois", melted, f32(1))
        put("sh2o", melted, f32(1))
        # Open water -> sea ice.
        tsk = f["tsk"].copy()
        put("ivgtyp", froze, self.isice)
        put("isltyp", froze, 16)
        put("vegfra", froze, f32(0))
        put("xland", froze, f32(1))
        put("tmn", froze, f32(271.4))
        put("tslb", froze, tsk)
        put("smois", froze, f32(1))
        put("sh2o", froze, f32(0))
        put("albedo", froze, (f32(.80) * x + f32(.08) * (f32(1) - x)).astype(np.float32))
        put("emiss", froze, f32(.98))
        put("albbck", froze, f32(.80))
        put("embck", froze, f32(.98))

    def receipt(self) -> dict[str, Any]:
        return {"owner": "woof prognostic sea ice (suite route)", "xice_threshold": float(self.threshold),
                "conversions": dict(self.conversions),
                "rule": "mpas_atmphys_update_surface.F sst_update category flip on each threshold crossing"}
