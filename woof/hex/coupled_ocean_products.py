"""Maps of a coupled run's ocean and sea ice, drawn by the products stage from ``<forecast>/coupled-ocean``.

The coupler (:mod:`woof.hex.ocean_coupled`) writes daily ``state-<valid>.npz`` files (top-level temperature, currents,
sea level and, under mEVP, sea-ice concentration and thickness) on the ocean's own grid, and ``geometry.npz`` (the
grid's cell-centre latitude and longitude and its wet mask). Each frame is placed on a regular latitude-longitude
plane (the nearest wet ocean cell; land and cells farther than the grid's own spacing from any wet cell are empty),
written as one CF NetCDF file, and drawn by the package renderer through :func:`woof.rustwx.run_cf_renderer`.

The products are rows of ``data/coupled-ocean-products.v1.json`` (the renderer's scale table; each row's
``product`` names the field it draws). A run folder with no ``coupled-ocean/state-*.npz`` draws nothing here.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from .start_credit import on_source

TABLE = Path(__file__).with_name("data") / "coupled-ocean-products.v1.json"
SCHEMA = "gpuwm-hex.coupled-ocean-products/v1"
GEOMETRY = "geometry.npz"


def state_files(forecast_dir) -> list[Path]:
    """The coupler's daily ocean state files of a run folder, oldest first (none for an uncoupled run)."""
    folder = Path(forecast_dir) / "coupled-ocean"
    return sorted(folder.glob("state-*.npz")) if folder.is_dir() else []


def geometry_from_grid_file(path) -> dict[str, np.ndarray]:
    """Cell-centre latitude/longitude (2-D, degrees) and the wet mask of an ocean grid file (regular or tripolar)."""
    with np.load(path, allow_pickle=False) as data:
        wet = np.asarray(data["kmt"]) > 0
        if "lat_t2" in data.files:
            lat, lon = np.asarray(data["lat_t2"], np.float64), np.asarray(data["lon_t2"], np.float64)
        else:
            lat_e, lon_e = np.asarray(data["lat_edges_deg"]), np.asarray(data["lon_edges_deg"])
            lat1, lon1 = 0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:])
            lon, lat = np.meshgrid(lon1, lat1)
    return {"lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "wet": wet}


def write_geometry(out_dir, grid_path) -> Path:
    """The coupler's one-time ``geometry.npz`` beside its state files (no-op once written)."""
    target = Path(out_dir) / GEOMETRY
    if not target.is_file():
        g = geometry_from_grid_file(grid_path)
        tmp = Path(str(target) + ".part.npz")
        np.savez(tmp, lat=g["lat"], lon=g["lon"], wet=g["wet"].astype(np.uint8),
                 grid=np.asarray(str(Path(grid_path).resolve())))
        tmp.replace(target)
    return target


def load_table() -> list[dict]:
    return json.loads(TABLE.read_text())


def _surface(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[0] if a.ndim == 3 else a


def _speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Top-level current speed at cell centres: each face pair averaged (C grid), so it holds on a rotated grid."""
    u, v = _surface(u), _surface(v)
    uc = 0.5 * (u + np.roll(u, 1, axis=1))
    vc = v.copy()
    vc[1:] = 0.5 * (v[1:] + v[:-1])
    return np.hypot(uc, vc)


def fields_of(state: dict, first: dict) -> dict[str, np.ndarray]:
    """Every field a product row may read, from one state file (and the run's first one for changes)."""
    out = {"sst": _surface(state["theta"]), "sst_change": _surface(state["theta"]) - _surface(first["theta"]),
           "sea_level": _surface(state["eta"])}
    if "u" in state and "v" in state:
        out["current_speed"] = _speed(state["u"], state["v"])
    # open water (under 1 % ice) is left empty on the ice maps, not drawn as the scale's lowest colour
    conc = np.clip(_surface(state["ice_conc"]), 0.0, 1.0) if "ice_conc" in state else None
    if conc is not None:
        out["ice_concentration"] = np.where(conc >= 0.01, 100.0 * conc, np.nan)
    if "ice_thickness_m" in state:
        thick = _surface(state["ice_thickness_m"])
        out["ice_thickness"] = thick if conc is None else np.where(conc >= 0.01, thick, np.nan)
    return out


def plane_index(geometry: dict, step_deg: float):
    """Nearest wet ocean cell of every point of a regular plane; -1 where none lies within the grid spacing."""
    from scipy.spatial import cKDTree
    lat, lon, wet = (np.asarray(geometry[k]) for k in ("lat", "lon", "wet"))
    wet = wet.astype(bool)
    flat = np.flatnonzero(wet.ravel())

    def xyz(la, lo):
        la, lo = np.deg2rad(la), np.deg2rad(lo)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)

    tree = cKDTree(xyz(lat.ravel()[flat], lon.ravel()[flat]))
    ylat = np.arange(-90 + step_deg / 2, 90, step_deg)
    xlon = np.arange(-180 + step_deg / 2, 180, step_deg)
    gx, gy = np.meshgrid(xlon, ylat)
    ny, nx = lat.shape
    spacing = np.deg2rad(max(180.0 / ny, 360.0 / nx))
    reach = 2.0 * np.sin(min(np.pi / 2, 1.5 * spacing) / 2.0)
    dist, near = tree.query(xyz(gy.ravel(), gx.ravel()), distance_upper_bound=reach)
    index = np.where(np.isfinite(dist), flat[np.minimum(near, flat.size - 1)], -1)
    return ylat.astype(np.float32), xlon.astype(np.float32), index.reshape(gy.shape)


def write_plane(path: Path, ylat, xlon, valid: datetime, planes: dict[str, tuple[str, np.ndarray]]) -> None:
    from woof.io.nc_writer_bridge import ClassicSchema
    schema = ClassicSchema()
    t, y, x = schema.def_dim("time", 1), schema.def_dim("lat", ylat.size), schema.def_dim("lon", xlon.size)
    schema.put_global_attr("Conventions", "CF-1.10")
    schema.put_global_attr("source", on_source("woof hex coupled ocean and sea ice (coupled-ocean state files)"))
    payload = []

    def var(name, units, dims, data, dtype="f4", standard=None):
        number = schema.def_var(name, dtype, dims)
        schema.put_var_attr(number, "units", units)
        if standard:
            schema.put_var_attr(number, "standard_name", standard)
        if dims == (t, y, x):
            schema.put_var_attr(number, "coordinates", "time lat lon")
        payload.append((number, data))

    epoch = valid.replace(tzinfo=timezone.utc).timestamp()
    var("time", "seconds since 1970-01-01 00:00:00", (t,), np.asarray([epoch], np.float64), "f8", "time")
    var("lat", "degrees_north", (y,), np.ascontiguousarray(ylat, np.float32), standard="latitude")
    var("lon", "degrees_east", (x,), np.ascontiguousarray(xlon, np.float32), standard="longitude")
    for name, (units, plane) in planes.items():
        var(name, units, (t, y, x), np.ascontiguousarray(plane[None], np.float32))
    with schema.create(path) as writer:
        for number, data in payload:
            writer.write_var(number, data)


def render(forecast_dir, out_case, *, domain="global", size=(1200, 750), draw=True, step_deg=None):
    """Draw every row of the table the run's state files carry; ``None`` when the run has no coupled ocean."""
    files = state_files(forecast_dir)
    if not files:
        return None
    began = time.perf_counter()
    forecast_dir, out_case = Path(forecast_dir), Path(out_case)
    geometry_path = forecast_dir / "coupled-ocean" / GEOMETRY
    if not geometry_path.is_file():
        raise FileNotFoundError(f"{geometry_path} is missing: the coupler writes it beside its state files; for a run "
                                "made before it did, write it with woof.hex.coupled_ocean_products.write_geometry"
                                "(<run>/coupled-ocean, <the run's --coupled-ocean-grid>)")
    with np.load(geometry_path, allow_pickle=False) as g:
        geometry = {k: np.asarray(g[k]) for k in ("lat", "lon", "wet")}
    if step_deg is None:
        ny = geometry["lat"].shape[0]
        step_deg = 0.25 if ny > 600 else 0.5
    ylat, xlon, index = plane_index(geometry, float(step_deg))
    empty = index < 0
    rows = load_table()
    renderer = None
    if draw:
        from woof.rustwx import find_renderer, renderer_remedy
        renderer = find_renderer()
        if renderer is None:
            raise FileNotFoundError(renderer_remedy())
    work = out_case / domain / "ocean" / ".work"
    work.mkdir(parents=True, exist_ok=True)
    with np.load(files[0], allow_pickle=False) as d:
        first = {k: np.asarray(d[k]) for k in d.files if k != "meta_json"}
    maps, listed = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            state = {k: np.asarray(d[k]) for k in d.files if k != "meta_json"}
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
        valid = datetime.strptime(meta["valid_utc"], "%Y-%m-%dT%H:%MZ") if meta.get("valid_utc") else \
            datetime.strptime(path.stem.split("-", 1)[1], "%Y-%m-%dT%H%MZ")
        fields = fields_of(state, first)
        products = [r for r in rows if r["product"] in fields]
        planes = {}
        for r in products:
            src = np.asarray(fields[r["product"]], np.float64).ravel()
            plane = np.where(empty, np.nan, src[np.maximum(index, 0)])
            planes[r["product"]] = (r["default_units"], plane)
        stem = valid.strftime("%Y%m%dT%H%MZ")
        cf = work / f"{stem}.cf.nc"
        write_plane(cf, ylat, xlon, valid, planes)
        listed = sorted(set(listed) | {r["product"] for r in products})
        if not draw:
            maps.append(dict(valid=valid.isoformat() + "Z", cf=str(cf), products=[r["product"] for r in products]))
            continue
        from woof.rustwx import run_cf_renderer
        for r in products:
            dest = out_case / domain / "ocean" / r["product"] / valid.strftime("%Y-%m-%d")
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dest / f"{stem}.render.json"
            rendered = work / "rendered" / r["product"] / stem
            code = run_cf_renderer(renderer, cf, variable=r["product"], out_dir=rendered, valid=valid.isoformat() + "Z",
                                   bounds="-180,180,-89.5,89.5", table=TABLE, size=size, receipt=receipt)
            pictures = sorted(rendered.rglob("*.png"))
            if code or not pictures:
                raise RuntimeError(f"coupled-ocean map renderer failed for {r['product']} at {valid}: exit {code}, "
                                   f"{receipt}")
            published = []
            for picture in pictures:
                target = dest / f"{r['product']}-{stem}.png"
                picture.replace(target)
                published.append(str(target))
            maps.append(dict(valid=valid.isoformat() + "Z", product=r["product"], receipt=str(receipt),
                             outputs=published))
        cf.unlink()
    if draw:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    record = dict(schema=SCHEMA, frames=len(files), products=listed, maps=maps, plane_step_deg=float(step_deg),
                  seconds=round(time.perf_counter() - began, 3),
                  layout="<case>/<domain>/ocean/<product>/<valid-day>/",
                  remap="nearest wet ocean cell, no smoothing; land and cells beyond the grid spacing empty",
                  renderer=str(renderer) if renderer else None, table=str(TABLE))
    target = out_case / domain / "ocean" / "products-receipt.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record
