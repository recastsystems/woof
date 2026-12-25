# SPDX-License-Identifier: Apache-2.0
"""What a sensitivity looks like on the map: the change of J for a change of the start a person can picture.

A gradient per grid cell is a number like 3e-7 per kelvin that no map can be
read from.  Each map here answers one question instead: by how much does J
change if the lowest 3 km of the air, over a square 27 km wide around this point, start
1 K warmer (or 1 g/kg moister, or with 1 m/s more wind along the grid's rows or
columns)?  It is the gradient summed over that block, times the change, so it has J's own
unit, and reading two places off the map and adding them is allowed.

``write_netcdf`` writes the maps, with the measured quantity at the window's
end, as one CF file; ``draw`` makes a picture of each through the
engine's own map renderer.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["CHANGES", "DEPTH_M", "WIDTH_M", "effects", "table", "overlays", "write_netcdf", "draw"]

#: field -> (map variable, size of the change in the field's unit, words)
CHANGES = {
    "thp": ("sens_warmer", 1.0, "1 K warmer"),
    "qv": ("sens_moister", 1.0e-3, "1 g/kg moister"),
    "u": ("sens_u_wind", 1.0, "1 m/s more wind along the rows"),
    "v": ("sens_v_wind", 1.0, "1 m/s more wind along the columns"),
}
#: The depth of the changed layer above the ground and the width of the changed square, in metres.
DEPTH_M, WIDTH_M = 3000.0, 27000.0

#: the map of the measured quantity: measure -> (recipe of the map colours, factor to the map's unit, unit)
END_MAP = {
    "rain": ("total_qpf", 1.0 / 25.4, "in"),
    "refl": ("composite_reflectivity", 1.0, "dBZ"),
    "wind10": ("10m_wind_speed_and_direction", 1.9438445, "kt"),
    "gust": ("10m_wind_gusts", 1.9438445, "kt"),
    "t2": ("2m_temperature", 1.8, "degF"),
}


def _block_sum(a: np.ndarray, half: int) -> np.ndarray:
    """The sum over the ``2 half + 1`` square around each point (what lies outside the domain counts as 0)."""
    n = 2 * half + 1
    c = np.cumsum(np.cumsum(np.pad(a, ((half + 1, half), (half + 1, half))), axis=0), axis=1)
    return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]


def effects(grads: dict, height_agl: np.ndarray, dx: float) -> dict:
    """map variable -> the change of J (ny, nx) for each of :data:`CHANGES`."""
    height = np.asarray(height_agl, dtype=np.float64)
    low = (height if height.ndim == 1 else height.reshape(height.shape[0], -1).mean(axis=1)) <= DEPTH_M
    half = max(0, int(round(0.5 * (WIDTH_M / float(dx) - 1.0))))
    out = {}
    for f, (name, size, _words) in CHANGES.items():
        if f not in grads:
            continue
        g = np.asarray(grads[f], dtype=np.float64)[low].sum(axis=0)
        if f == "u":
            g = 0.5 * (g[:, :-1] + g[:, 1:])
        elif f == "v":
            g = 0.5 * (g[:-1] + g[1:])
        out[name] = _block_sum(g, half) * size
    return out


def table(measure, dx: float) -> list:
    """The renderer's product rows for the maps of ``measure``."""
    half = max(0, int(round(0.5 * (WIDTH_M / float(dx) - 1.0))))
    width = (2 * half + 1) * float(dx) / 1000.0
    unit = measure.unit or "1"
    rows = []
    for name, _size, words in CHANGES.values():
        rows.append({"names": [name], "standard_names": [], "product": name, "title_first": True,
                     "title": f"Change of {measure.words} ({unit}) if the lowest 3 km start {words} over {width:g} km",
                     "recipe": "div_bwr", "default_units": unit, "display_units": unit, "unit_factors": {unit: 1.0}})
    recipe, factor, shown = END_MAP.get(measure.name, (None, 1.0, unit))
    row = {"names": ["measured"], "standard_names": [], "product": "measured", "title_first": True,
           "title": measure.words[:1].upper() + measure.words[1:] + " at the window's end",
           "default_units": shown, "display_units": shown, "unit_factors": {shown: 1.0}}
    if recipe:
        row["recipe"] = recipe
    rows.append(row)
    return rows


def overlays(area) -> dict:
    """The outline of the measured area, as the renderer's overlay file."""
    if area is None or area.ring is None:
        return {}
    if "box" in area.ring:
        s, n, w, e = area.ring["box"]
        ring = [[s, w], [s, e], [n, e], [n, w]]
        return {"lines": [{"points": ring, "color": "#101418", "width": 3, "closed": True}]}
    r = area.ring
    return {"rings": [{"lat": r["lat"], "lon": r["lon"], "radii_km": [r["radius_km"]], "color": "#101418",
                       "width": 3}]}


def write_netcdf(path, planes: dict, measured, measure, lat, lon, valid, *, source: str) -> Path:
    """One CF file: the change maps in J's unit and the measured quantity at the window's end."""
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    path = Path(path)
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    ny, nx = lat.shape
    _recipe, factor, shown = END_MAP.get(measure.name, (None, 1.0, measure.unit or "1"))
    with netcdf4_session(), netCDF4.Dataset(path, "w") as nc:
        nc.Conventions, nc.source = "CF-1.8", source
        nc.createDimension("time", 1)
        nc.createDimension("y", ny)
        nc.createDimension("x", nx)
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.standard_name, t.calendar = "seconds since 1970-01-01 00:00:00", "time", "standard"
        t[0] = netCDF4.date2num(valid.replace(tzinfo=None), t.units, "standard")
        for name, a, std, unit in (("lat", lat, "latitude", "degrees_north"),
                                   ("lon", lon, "longitude", "degrees_east")):
            v = nc.createVariable(name, "f8", ("y", "x"))
            v.standard_name, v.units = std, unit
            v[:] = a
        words = {n: w for n, _s, w in CHANGES.values()}
        for name, a in planes.items():
            v = nc.createVariable(name, "f4", ("time", "y", "x"), zlib=True)
            v.units, v.coordinates = measure.unit or "1", "lat lon"
            v.long_name = f"change of {measure.words} if the lowest 3 km of the block start {words[name]}"
            v[0] = a
        if measured is not None:
            v = nc.createVariable("measured", "f4", ("time", "y", "x"), zlib=True)
            v.units, v.coordinates, v.long_name = shown, "lat lon", measure.words
            a = np.asarray(measured, dtype=np.float64)
            v[0] = a * factor - (459.67 if shown == "degF" else 0.0)
    return path


def draw(source, measure, area, valid, out_dir, dx: float) -> tuple[list, str | None]:
    """A picture of every map in ``source``: (the PNG files, or [], why there are none or None)."""
    from woof import rustwx
    try:
        renderer = rustwx.find_renderer()
    except (FileNotFoundError, OSError) as error:
        return [], str(error)
    if renderer is None:
        return [], "the map renderer (rw_wrfbatch) is not installed"
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = table(measure, dx)
    spec, marks = out_dir / "products.json", out_dir / "area.json"
    spec.write_text(json.dumps(rows), encoding="utf-8")
    ring = overlays(area)
    if ring:
        marks.write_text(json.dumps(ring), encoding="utf-8")
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    with netcdf4_session(), netCDF4.Dataset(source) as nc:
        have = [r["names"][0] for r in rows if r["names"][0] in nc.variables]
    failed = []
    for name in have:
        if rustwx.run_cf_renderer(renderer, source, variable=name, out_dir=out_dir, table=spec, quiet=True,
                                  valid=valid.strftime("%Y-%m-%dT%H:%M:%SZ"), overlays=marks if ring else None):
            failed.append(name)
    for f in (spec, marks):
        f.unlink(missing_ok=True)
    drawn = sorted(out_dir.rglob("*.png"))
    return drawn, (f"the renderer refused {', '.join(failed)}" if failed else None)
