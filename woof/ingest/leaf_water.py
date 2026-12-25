"""The water on the leaves at the start: what the source has there (kg m-2, over the whole cell).

THE BREAKAGE THIS PREVENTS: every start had dry leaves, while HRRR, RAP, RRFS, GFS and NAM publish the water on theirs
(``CNWAT``), 0.2 mm on average over the forests round Lake Michigan on 24 January 2026 12Z.  The first rain then filled
the leaves instead of reaching the ground, and the first morning had none of the evaporation from wet leaves.

WHAT WRF DOES.  real.exe reads ``CANWAT`` when metgrid made one.  Noah, Pleim-Xiu and Noah-MP then set it to zero in
their own start (module_sf_noahdrv.F:1986, module_sf_noahmpdrv.F:2120); only RUC keeps it.  WPS's tables look for the
record as GRIB2 2-0-196: they find NAM's, but not that of HRRR and RAP, which is 2-0-13, and Vtable.GFS does not ask.
Hence two names: ``CANWAT`` is a field WPS makes too (a met_em file's, NAM's), ``CNWAT`` one it does not.  Strict
numerics and ``GPUWM_WRF_EXACT`` take ``CANWAT`` alone, with RUC alone, as it stands.
"""
from __future__ import annotations

import numpy as np

#: The field WPS makes as well, and the one only this package reads.
WPS_FIELD, SOURCE_FIELD = "CANWAT", "CNWAT"
FIELDS = (WPS_FIELD, SOURCE_FIELD)
#: More than any land model's leaves hold; a record above it is no canopy water in kg m-2.
_MOST_KG_M2 = 100.0
_REPORTED: set = set()


def _host(value):
    return np.asarray(value.get() if hasattr(value, "get") else value, dtype=np.float64)


def _exact() -> bool:
    from woof.core import regional_speed

    return bool(regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict")


def _area(field):
    """Leaf or stem area (m2 a m2), 0 where the start has none: WRF's undefined_value is no area."""
    values = _host(field)
    return np.where(np.isfinite(values) & (values > 0.0) & (values < 30.0), values, 0.0)


def largest_store(driver, scheme: int):
    """The most water (mm) the land model ``scheme`` keeps on each cell's plants, or None where it keeps none.

    Noah: CMCMAX.  RUC: 0.5 mm (module_sf_ruclsm.F, ``SAT``) where plants cover more than 1 %.  Noah-MP: CH2OP a unit of
    leaf and stem area, over the year's largest cover where DVEG takes that one.  Pleim-Xiu: 0.2 mm, SSiB: 0.1 mm a unit of leaf area.  Cells without plants hold none.
    """
    f = driver.fields
    cover = np.clip(_host(f["vegfra"]) / 100.0, 0.0, 1.0)
    if scheme == 2:
        from woof.core.noah import GEN

        return np.where(cover > 0.0, 1000.0 * float(driver.noah_params.gen[GEN["cmcmax"]]), 0.0)
    if scheme == 3:
        return np.where(cover > 0.01, 0.5, 0.0)
    leaves = _area(f["lai"])
    if scheme == 4:
        if int(driver.noahmp_params.land_options.get("dveg", 4)) in (4, 5, 9):
            cover = np.clip(_host(f["shdmax"]) / 100.0, 0.0, 1.0)
        kinds = _host(f["ivgtyp"]).astype(int)
        holds = np.zeros(kinds.shape)
        for kind in np.unique(kinds):
            holds[kinds == kind] = float(driver.noahmp_params.veg_value("CH2OP", int(kind))) if kind > 0 else 0.0
        return cover * holds * (leaves + _area(f["xsaixy"]))
    if scheme == 7:
        # PX spreads the cell's leaves over its plants, 8 deep at most (pxlsm.cu, "seasonal LAI").
        return 0.2 * np.minimum(leaves, 8.0 * cover)
    if scheme == 8:
        return np.where(cover > 0.0, 0.1 * leaves, 0.0)
    return None


def seed(driver, cfg, met_fields) -> dict | None:
    """Put the source's water on the leaves of ``driver``; None, and nothing touched, where there is none to put.

    Called after the land model's own start, which sets the store to zero, and after the leaf area is known.
    """
    scheme, exact = int(cfg.sf_surface_physics), _exact()
    if "canwat" not in driver.fields or (exact and scheme != 3):
        return None
    name = next((name for name in FIELDS if name in (met_fields or {}) and not (exact and name != WPS_FIELD)), None)
    if name is None:
        return None
    store = driver.fields["canwat"]
    water = _host(met_fields[name])
    if water.shape != tuple(store.shape):
        raise ValueError(f"source {name} has shape {water.shape}, expected {tuple(store.shape)}")
    water = np.where(np.isfinite(water), water, 0.0)
    if water.min() < -1.0e-3 or water.max() > _MOST_KG_M2:
        raise ValueError(f"source {name} is not water on leaves in kg m-2: {water.min():.6g} to {water.max():.6g}")
    land = (_host(driver.fields["xland"]) < 1.5) & (_host(driver.fields["xice"]) < 0.5)
    water = np.where(land, np.maximum(water, 0.0), 0.0)
    held = 0
    if not exact:
        most = largest_store(driver, scheme)
        if most is None:
            return None
        held = int(np.count_nonzero(water > most))
        water = np.minimum(water, most)
    put = lambda field, values: field.__setitem__(Ellipsis, _like(field, values))
    put(store, water)
    if scheme == 4:
        # Water on leaves at or below freezing is ice (its store is larger, module_sf_noahmplsm.F CANWATER).
        frozen = _host(driver.fields["tvxy"]) <= 273.16
        put(driver.fields["canicexy"], np.where(frozen, water, 0.0))
        put(driver.fields["canliqxy"], np.where(frozen, 0.0, water))
    mean = float(water[land].mean()) if land.any() else 0.0
    receipt = {"field": name, "mean_mm": mean, "largest_mm": float(water.max(initial=0.0)), "cells_held": held}
    line = (f"physics init: the leaves start with the source's water ({name}): {mean:.2f} mm on average over land, "
            f"{receipt['largest_mm']:.2f} at most")
    if line not in _REPORTED:
        _REPORTED.add(line)
        print(line, flush=True)
    return receipt


def _like(field, values):
    if hasattr(field, "get"):
        import cupy as cp

        return cp.asarray(values, dtype=field.dtype)
    return np.asarray(values, dtype=field.dtype)
