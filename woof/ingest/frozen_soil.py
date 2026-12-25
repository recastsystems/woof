"""Frozen soil a source holds too cold, brought nearer to 0 C at the start.

Experimental and off by default in 3.0.20: only ``WOOF_FROZEN_SOIL=repaired``
turns it on, and strict numerics keep the source's soil even then.

HRRR, RRFS and RAP keep frozen soil 4 to 6 C colder than the ground is, at 5,
10 and 20 cm, on every one of 45 winter days against 114 USCRN stations, with
and without snow.  On average soil above freezing is right to 0.4 C.  With the repair,
temperature below 0 C keeps the share ``factor`` of the source's row in
``woof/data/soil/land-state.v1.json`` (``soil_temperature_repairs``); the
row says what was measured and where it was not.

The ground's own surface follows the air and stays as published.  Below it no
level becomes warmer than the surface plus ``steepest_c_per_cm`` for each
centimetre of depth, so the surface gets little more heat from the ground than
the source's own soil gives it (0 to 4 cm: 2.3 C on average, 1.7 as published).  Without that limit the soil is nearer to the
stations and the forecast's nights are 1 to 2 C too warm: the land model
passes heat through its first centimetres faster than covered ground does.

Why it is not the default: on one frozen day (Kansas, 15 December 2025, 3 km,
30 h) the 2 m temperature gains by night and by day in both engines; on one
day with snow (Illinois, 27 January 2026) the second night loses as much.

Only temperature below freezing changes, on land that is not land ice.  Water
stays; every land model splits it into liquid and ice from the new
temperature.  woof hex reads the same table and the same function.
"""

from __future__ import annotations

import os
import sys

import numpy as np

ENV = "WOOF_FROZEN_SOIL"
CHOICES = ("repaired", "published")
FREEZING_K = 273.15
#: STAS class of land ice: glacier ice is as cold as it says.
_LAND_ICE = 16


def choice() -> tuple[str, str]:
    """(repaired or published, who chose it)."""

    named = os.environ.get(ENV, "").strip().lower()
    if named:
        if named not in CHOICES:
            raise ValueError(f"{ENV}={named!r} is not one of {', '.join(CHOICES)}")
        from woof import numerics
        from woof.wrf_exact import ENABLED as wrf_exact
        if named == "repaired" and (wrf_exact or numerics.is_strict()):
            return "published", "strict numerics"
        return named, ENV
    return "published", "default"


def rows(rules=None):
    if rules is None:
        from woof.ingest.land_state import load_rules
        rules = load_rules()
    return rules.get("soil_temperature_repairs", ())


def repair_row(name: str | None, *, key: str = "mappings", rules=None):
    """The row whose ``key`` list (``mappings`` or ``map_sources``) holds ``name``."""

    return next((row for row in rows(rules) if name in row[key]), None)


def inside_box(latitude, longitude, row) -> np.ndarray:
    """Which points lie in the row's ``coverage_box``."""

    (south, north), (west, east) = row["coverage_box"]["lat"], row["coverage_box"]["lon"]
    latitude = np.asarray(latitude, dtype=np.float64)
    longitude = (np.asarray(longitude, dtype=np.float64) + 180.0) % 360.0 - 180.0
    return (latitude >= south) & (latitude <= north) & (longitude >= west) & (longitude <= east)


def repair_temperature(temperature_k, depths_m, row, *, cells) -> np.ndarray:
    """``temperature_k`` (levels first, the surface first) with the frozen soil of ``cells`` repaired by ``row``."""

    values = np.asarray(temperature_k)
    old = values.astype(np.float64)
    below = old - FREEZING_K
    change = np.asarray(cells, dtype=bool) & np.isfinite(old) & np.isfinite(old[0]) & (below < 0.0) & (old > 170.0)
    depths = np.asarray(depths_m, dtype=np.float64).reshape((-1,) + (1,) * (old.ndim - 1))
    warmest = below[0] + 100.0 * float(row["steepest_c_per_cm"]) * (depths - depths[0])
    new = FREEZING_K + np.maximum(below, np.minimum(float(row["factor"]) * below, warmest))
    return np.where(change, new, values).astype(values.dtype)


def repair_source_frozen_soil(fields, *, soil_source=None, soil_layer_contract=None,
                              soil_type=None, landmask=None, lake_mask=None, context=None):
    """``(fields, receipt)`` for the router: the source's soil nodes, before anything reads them.

    ``soil_source`` is the mapping's name; HRRR's native files come as the
    fields ``SOILT`` and ``SOILW`` and carry no contract.  ``context`` is
    where the domain is, for the row's coverage box.
    """

    from woof.ingest.soil import _host
    from woof.ingest.soil_contract import MAPPED_SOIL_TEMPERATURE, soil_node_depths

    if soil_layer_contract is None and {"SOILT", "SOILW"} <= set(fields):
        from woof.ingest.soil import HRRR_SOIL_NODE_DEPTHS_M
        field, depths = "SOILT", np.asarray(HRRR_SOIL_NODE_DEPTHS_M, dtype=np.float64)
        row = next((row for row in rows() if row.get("native_fields") == ["SOILT", "SOILW"]), None)
    else:
        row, field, depths = repair_row(soil_source), MAPPED_SOIL_TEMPERATURE, None
        if row is not None and field in fields and "source_nodes" in (soil_layer_contract or {}):
            depths = np.asarray(soil_node_depths(soil_layer_contract), dtype=np.float64)
    if row is None or depths is None:
        return fields, None
    wanted, chosen_by = choice()
    if chosen_by == "default":
        return fields, None
    receipt = {"schema": "gpuwm-frozen-soil-receipt-v1", "row": row["id"]}
    if wanted == "published":
        return fields, {**receipt, "soil_temperature": f"as published ({chosen_by})"}
    old = _host(fields[field])
    shape = old.shape[1:]
    decision = landmask if landmask is not None else fields.get("LANDSEA")
    cells = np.ones(shape, dtype=bool) if decision is None else _host(decision) >= 0.5
    if lake_mask is not None:
        cells = cells & ~_host(lake_mask).astype(bool)
    if soil_type is not None:
        cells = cells & (np.rint(_host(soil_type)) != _LAND_ICE)
    if context is not None and np.any(cells):
        cells = cells & inside_box(context.latitude, context.longitude, row)
    for ice in ("SEAICE", "XICE"):
        if ice in fields:
            cells = cells & ~(np.nan_to_num(_host(fields[ice])) > 0.0)
    new = repair_temperature(old, depths, row, cells=cells).astype(fields[field].dtype)
    changed = new != old
    receipt.update(
        soil_temperature="frozen soil repaired", chosen_by=chosen_by, factor=float(row["factor"]),
        depths_cm=[round(100.0 * float(depth), 1) for depth in depths],
        land_cells=int(np.count_nonzero(cells)), cells=int(np.count_nonzero(changed.any(axis=0))),
        frozen_mean_c_before=[_mean(old[k][changed[k]]) for k in range(len(depths))],
        frozen_mean_c_after=[_mean(new[k][changed[k]]) for k in range(len(depths))])
    if not changed.any():
        return fields, receipt
    at = int(np.argmin(np.abs(depths - 0.10)))
    if changed[at].any():
        print(f"note: frozen soil: {row['id']} holds it too cold; on {receipt['cells']} of "
              f"{receipt['land_cells']} land cell(s) it is brought nearer to 0 C (mean at "
              f"{receipt['depths_cm'][at]:g} cm {receipt['frozen_mean_c_before'][at]:.1f} -> "
              f"{receipt['frozen_mean_c_after'][at]:.1f} C; {ENV}=published keeps it)",
              file=sys.stderr, flush=True)
    return {**fields, field: new}, receipt


def _mean(values):
    return None if not values.size else round(float(np.mean(values, dtype=np.float64)) - FREEZING_K, 2)


__all__ = ["CHOICES", "ENV", "choice", "inside_box", "repair_row",
           "repair_source_frozen_soil", "repair_temperature", "rows"]
