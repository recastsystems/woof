"""The source's own sea-ice thickness in a start, which woof's sea ice begins with.

THE BREAKAGE THIS PREVENTS (22 Dec 2026): a suite that runs woof's sea ice started all of it 1 m thick, new ice of the
week and the old pack alike, though GFS, GEFS, CFS and both ICONs publish the thickness beside the fraction.

The first guess carries it as ICETK, beside what the start programs read; they read none of it, so their own arithmetic,
and a comparison with MPAS-A or NOAA's fork, is as it was. A cell takes the mean of the ice at its four points, open water
and land apart, from the file its ice fraction comes from: the donated GFS analysis for ECMWF's and the AI models' rows,
which borrow the fraction there. A cell with none holds 0, and the ice there starts at woof's 1 m. woof keeps the start
thickness within 0.1 to 8 m (woof.ocean.seaice.THICKNESS_BOUNDS_M). Strict numerics takes none.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF

VARIABLE, FIELD = "ice_thickness", "ICETK"


def source_thickness(met):
    """``(grid, metres, why)`` of a first guess: 0 at a point with no ice, on land and where the file has no value."""
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(met) as reader:
        found = {field.field: field for field in reader.iter_fields(include={FIELD, "LANDSEA"})}
    ice, land = found.get(FIELD), found.get("LANDSEA")
    if ice is None:
        return None, None, "the source gives no sea-ice thickness"
    if ice.projection.name != "latlon":
        return None, None, "the source's sea-ice thickness is not on a latitude-longitude grid"
    metres = np.asarray(ice.values, dtype=np.float64)
    metres = np.where(np.isfinite(metres) & (metres > 0) & (metres < 100.0), metres, 0.0)
    if land is not None and (land.projection, land.nx, land.ny) == (ice.projection, ice.nx, ice.ny):
        metres = np.where(np.asarray(land.values) >= 0.5, 0.0, metres)
    if not metres.any():
        return None, None, "the source has no point with a sea-ice thickness"
    return (ice.projection, (ice.nx, ice.ny)), metres, None


def has_ice_fraction(met) -> bool:
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(met) as reader:
        return any(field.field == "SEAICE" for field in reader.iter_fields(include={"SEAICE"}))


def place_thickness(init, met, surface_met=None) -> dict:
    """Write ``ice_thickness`` into a start whose source has it; the receipt. ``surface_met`` is the companion analysis
    that lends the ice fraction, where a row has one."""
    from netCDF4 import Dataset

    from . import numerics
    from .snow_depth import at_cells
    record = {"schema": "hex.ice-thickness/v1", "applied": False}
    if numerics.is_strict():
        return {**record, "reason": "strict numerics: the ice starts as the engine's own rule has it"}
    with NETCDF, Dataset(init) as data:
        data.set_auto_maskandscale(False)
        missing = [name for name in ("xice", "latCell", "lonCell") if name not in data.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        fraction, lat, lon = (np.asarray(data[name][...]).reshape(-1) for name in ("xice", "latCell", "lonCell"))
    cells = np.flatnonzero(fraction > 0)
    if not cells.size:
        return {**record, "reason": "the start has no sea ice"}
    lender = surface_met is not None and has_ice_fraction(surface_met)
    grid, metres, why = source_thickness(Path(surface_met if lender else met))
    if why:
        return {**record, "reason": why}
    where = (np.degrees(angle[cells].astype(np.float64)) for angle in (lat, lon))
    share, total = at_cells(grid, *where, (metres > 0).astype(np.float64), metres)
    here = np.divide(total, share, out=np.zeros_like(total), where=share > 0)
    thickness = np.zeros(fraction.size, dtype=np.float32)
    thickness[cells] = here
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_maskandscale(False)
        if VARIABLE not in data.variables:
            made = data.createVariable(VARIABLE, np.float32, data["xice"].dimensions)
            made.units, made.long_name = "m", "sea-ice thickness of the source"
        data[VARIABLE][...] = thickness.reshape(data[VARIABLE].shape)
    known = here > 0
    return {**record, "applied": True, "from": "the analysis that lends the ice fraction" if lender else "the source",
            "cells_with_sea_ice": int(cells.size), "cells_with_the_sources_thickness": int(known.sum()),
            "mean_thickness_m": round(float(here[known].mean()), 3) if known.any() else None}


class _Held(set):
    """Stands in for woof's record of the lines it has printed: every line counts as printed, and is noted here."""

    def __init__(self, said):
        super().__init__(said)
        self.said, self.owed = said, []

    def __contains__(self, key):
        if key not in self.said:
            self.said.add(key)
            self.owed.append(key)
        return True


@contextmanager
def engine_line_held():
    """Hold woof's line about its sea ice while a seam is built; :func:`say_ice` prints the true one afterwards.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): woof prints "starting 1 m thick everywhere (the start holds no thickness)"
    as it builds the seam, before hex hands it the source's thickness, and says that its own ice grows and melts where
    hex then puts MPAS's in its place.
    """
    from woof.ocean import seaice
    said = getattr(seaice, "_SAID", None)
    if said is None:                # an engine that prints no such line
        yield []
        return
    held = _Held(said)
    seaice._SAID = held
    try:
        yield held.owed
    finally:
        seaice._SAID = said


def say_ice(owed, seam, values) -> str | None:
    """The one line on the sea ice this seam really runs, where woof would have printed its own."""
    if not owed:
        return None
    from woof.ocean import seaice
    driver, cfg = seam._driver, seam._cfg
    fields = driver.fields
    if "ice_volume" in fields:
        ice = (fields["xice"] > 0) & (fields["lakemask"] < .5)
        given, thickness = {}, values.get(VARIABLE)
        if thickness is not None and hasattr(seaice, "start_thickness"):
            shape = fields["tsk"].shape
            taken = seaice.start_thickness(np.asarray(thickness, np.float32).reshape(shape), shape, cfg)
            if taken is not None and int((ice & taken[1]).sum()):
                known = ice & taken[1]
                given = {"mean": float(taken[0][known].mean()), "without": int(ice.sum()) - int(known.sum())}
        line = seaice.activation_line(int(ice.sum()), cfg, thickness_given=False, **given)
    else:
        from .ocean_mixed_layer import mode
        if mode() in ("pwp", "prognostic", "coupled"):
            line = "sea ice: the run's ocean model holds the ice, not woof's sea-ice model"
        else:
            from .mpasphys.seaice_v842 import options_from_MPAS
            fixed = options_from_MPAS(1.0, config_frac_seaice=True).seaice_thickness_default
            columns = int((fields["xice"] >= np.float32(driver.noahmp_params.xice_threshold)).sum())
            line = (f"sea ice: {columns:,} columns run MPAS's sea-ice model, which keeps the ice {fixed:g} m thick everywhere "
                    "and takes no thickness from the start")
    print(line, flush=True)
    return line
