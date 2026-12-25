"""The start's snow on sea ice and lake ice, the snow the source has on its own ice; that ice's thickness and temperatures.

METGRID.TBL takes SNOW and SNOWH from land points and fills water with 0, and a cell of ice is water to it.  THE BREAKAGE
THIS PREVENTS: every start had bare ice, and Noah put its floor of 10 mm on it, where GFS has 131 mm of water in 0.40 m of
snow (73 S 147 W, 15 September 2025), so the ice gave the air heat that its snow keeps in.
"""
from __future__ import annotations

import sys

import numpy as np

#: Snow water (kg m-2) and depth (m), each mapped alike, so that a cell keeps the density of the source's pack.
FIELDS = ("SNOW", "SNOWH")
#: The source's sea-ice thickness (m, 0 where it has no ice), by NCEP's own name for the record.
THICKNESS = "ICETK"
#: The source's temperatures down its ice (K, nine levels, 0 where there are none to take).
COLUMN = "ICE_SOILT"
#: What HRRR, RAP and RRFS name so over ice is their RUC land model's ice, on RUC's levels to 3 m. GFS's four layers there
#: are the halves of its ice, whatever its thickness, and no depth: they are not taken.
COLUMN_DEPTHS_M = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.0, 1.6, 3.0])
#: HRRR keeps small lakes in another model, and their column here is what the ground was when they froze: 5 to 40 C over
#: ice at -17 C. Ice is nowhere above its melting point, and the RUC ice step holds it to 271.4 K.
MELTING_K, ICE_BOTTOM_K = 273.16, 271.4
_REPORTED: set = set()


def _host(value):
    return np.asarray(value.get() if hasattr(value, "get") else value, dtype=np.float64)


def _ice(fields, names):
    name = next((name for name in names if name in fields), None)
    return None if name is None else _host(fields[name])


def thickness(source, mapped, *, source_land, target_land, target_y, target_x, chain, native, workers=None,
              policy=None):
    """``{THICKNESS: values}``: the source's ice thickness on the target's ice cells, 0 where there is none to take.

    Only source points that are ice give any, through the chain the ice itself takes, so open water does not thin it.
    Empty where the source has no thickness, and under strict numerics and the ``wrf_compat`` water policy, whose ice
    is WRF's.
    """
    from woof.ingest.open_water import beyond_wps

    source_ice, ice = _ice(source, ("SEAICE", "XICE")), _ice(mapped, ("XICE", "SEAICE"))
    if THICKNESS not in source or source_ice is None or ice is None or not beyond_wps(policy):
        return {}
    targets = ~np.asarray(_host(target_land), dtype=bool) & np.isfinite(ice) & (ice > 0.0) & (ice <= 1.0)
    out = np.zeros(targets.shape, dtype=np.float32)
    thick = _host(source[THICKNESS])
    donors = (~np.asarray(_host(source_land), dtype=bool) & np.isfinite(source_ice) & (source_ice > 0.0)
              & (source_ice <= 1.0) & np.isfinite(thick) & (thick > 0.0))
    if targets.any() and donors.any():
        values, _ = native.wps_masked_chain(
            thick[None], donors, None, target_y, target_x, targets, chain, mode="plain", fill_value=np.nan,
            workers=workers)[:2]
        values = values.reshape(targets.shape)
        found = targets & np.isfinite(values)
        out[found] = values[found]
    return {THICKNESS: out}


def column(source, mapped, *, temperature, source_land, target_land, target_y, target_x, chain, native, workers=None,
           policy=None):
    """``{COLUMN: values}``: the source's temperatures down its ice on the target's ice cells, 0 where there are none.

    THE BREAKAGE THIS PREVENTS: the start drew a line from the skin to 271.4 K, spaced by the level's number and not its
    depth, over the column the source had: 1.0 to 3.3 K too warm from 1 cm to 1 m on the Great Lakes (HRRR, 3 February
    2026 00Z, 5,022 cells). Only source points whose ice is frozen at every level give one. Empty where the source has no
    such column, and under strict numerics and the ``wrf_compat`` water policy, whose ice is WRF's.
    """
    from woof.ingest.open_water import beyond_wps

    source_ice, ice = _ice(source, ("SEAICE", "XICE")), _ice(mapped, ("XICE", "SEAICE"))
    if temperature not in source or source_ice is None or ice is None or not beyond_wps(policy):
        return {}
    layers = source[temperature]
    if getattr(layers, "ndim", 0) != 3 or layers.shape[0] != COLUMN_DEPTHS_M.size:
        return {}
    targets = ~np.asarray(_host(target_land), dtype=bool) & np.isfinite(ice) & (ice > 0.0) & (ice <= 1.0)
    donors = (~np.asarray(_host(source_land), dtype=bool) & np.isfinite(source_ice) & (source_ice > 0.0)
              & (source_ice <= 1.0))
    if not targets.any() or not donors.any():
        return {}
    layers = _host(layers)
    donors &= np.isfinite(layers).all(axis=0) & (layers >= 170.0).all(axis=0) & (layers <= MELTING_K).all(axis=0)
    if not donors.any():
        return {}
    values, _ = native.wps_masked_chain(
        layers, donors, None, target_y, target_x, targets, chain, mode="plain", fill_value=np.nan, workers=workers)[:2]
    values = values.reshape((layers.shape[0], *targets.shape))
    found = targets & np.isfinite(values).all(axis=0)
    if not found.any():
        return {}
    return {COLUMN: np.where(found, np.minimum(values, ICE_BOTTOM_K), 0.0).astype(np.float32)}


def _on_ruc_levels(contract):
    """Whether the source's soil levels are RUC's. HRRR's native files carry no contract, and theirs are.

    THE BREAKAGE THIS PREVENTS: ICON has nine levels too, at other depths, and over ice they hold the water under it:
    its ice started at 271.4 K at the top, where ICON's own ice surface had 261.6 K (ICON-EU, 22 December 2026 00Z).
    """
    if contract is None:
        return True
    if contract.get("source_nodes") is None:
        return False
    from woof.ingest.soil_contract import soil_node_depths
    depths = np.asarray(soil_node_depths(contract), dtype=np.float64)
    return depths.shape == COLUMN_DEPTHS_M.shape and np.allclose(depths, COLUMN_DEPTHS_M, rtol=0.0, atol=1e-6)


def with_column(state, fields, scheme, contract=None):
    """``state`` (a land surface's start) with the source's ice temperatures on its ice cells.

    ``contract`` is the source's soil contract: only a source on RUC's own levels has temperatures of its ice there.
    RUC takes them at its own levels. Noah, Noah-MP and SSiB keep 3 m of ice in equal layers, and take them at the
    middle of each. The slab and Pleim-Xiu have no ice column.
    """
    import dataclasses

    given = fields.get(COLUMN)
    if given is None or scheme in (0, 1, 7) or not _on_ruc_levels(contract):
        return state
    given, soil = _host(given), np.array(state.soil_temperature, copy=True)
    ice = np.asarray(state.sea_ice_cells if state.sea_ice_cells is not None else np.asarray(state.xice) > 0.0, dtype=bool)
    here = ice & (given[0] > 0.0)
    if not here.any():
        return state
    n = soil.shape[0]
    depths = (np.asarray(state.level_depths, dtype=np.float64) if scheme == 3
              else (np.arange(n) + 0.5) * (COLUMN_DEPTHS_M[-1] / n))
    source = given[:, here]
    for k, depth in enumerate(depths):
        upper = int(np.clip(np.searchsorted(COLUMN_DEPTHS_M, depth + 1e-6, side="right"), 1, COLUMN_DEPTHS_M.size - 1))
        top, bottom = COLUMN_DEPTHS_M[upper - 1], COLUMN_DEPTHS_M[upper]
        weight = min(max((float(depth) - top) / (bottom - top), 0.0), 1.0)
        soil[k, here] = (1.0 - weight) * source[upper - 1] + weight * source[upper]
    if soil.shape not in _REPORTED:
        _REPORTED.add(soil.shape)
        print(f"note: ice temperature: {int(here.sum())} of {int(ice.sum())} ice cells start with the source's own "
              "temperatures below the surface", file=sys.stderr, flush=True)
    return dataclasses.replace(state, soil_temperature=soil)


def taken(source, mapped, *, source_land, target_land, target_y, target_x, chain, native, workers=None,
          policy=None):
    """``{name: values}`` of the snow fields with the source's snow on the target's ice cells; empty with nothing to take.

    Only source points that are ice give snow, through metgrid's own chain for the ice (``chain``), so that a cell beside
    the coast takes none from the land.  Every other cell keeps what it had.  Strict numerics and the ``wrf_compat``
    water policy keep METGRID.TBL's rule.
    """
    from woof.ingest.open_water import beyond_wps

    ice_name = next((name for name in ("SEAICE", "XICE") if name in source), None)
    names = [name for name in FIELDS if name in source and name in mapped]
    if ice_name is None or "SNOW" not in names or not beyond_wps(policy):
        return {}
    ice = next((_host(mapped[name]) for name in ("XICE", "SEAICE") if name in mapped), None)
    target_land = np.asarray(_host(target_land), dtype=bool)
    targets = None if ice is None else ~target_land & np.isfinite(ice) & (ice > 0.0) & (ice <= 1.0)
    if targets is None or not targets.any():
        return {}
    source_ice, layers = _host(source[ice_name]), np.stack([_host(source[name]) for name in names])
    donors = (~np.asarray(_host(source_land), dtype=bool) & np.isfinite(source_ice) & (source_ice > 0.0) & (source_ice <= 1.0)
              & np.isfinite(layers).all(axis=0) & (layers >= 0.0).all(axis=0))
    if not (donors & (layers[0] > 0.0)).any():
        return {}
    values, _ = native.wps_masked_chain(
        layers, donors, None, target_y, target_x, targets, chain, mode="plain", fill_value=np.nan, workers=workers)[:2]
    values = values.reshape((len(names), *targets.shape))
    found = targets & np.isfinite(values).all(axis=0)
    out = {name: np.where(found, values[k], _host(mapped[name])).astype(np.float32) for k, name in enumerate(names)}
    if found.any() and targets.shape not in _REPORTED:
        _REPORTED.add(targets.shape)
        depth = f" in {float(out['SNOWH'][found].mean()):.2f} m" if "SNOWH" in out else ""
        print(f"note: snow on ice: {int(found.sum())} ice cells start with the source's own snow, "
              f"{float(out['SNOW'][found].mean()):.0f} mm of water{depth} on average", file=sys.stderr, flush=True)
    return out
