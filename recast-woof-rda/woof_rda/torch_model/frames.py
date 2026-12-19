"""Frames in a model's layout on disk (NetCDF), and ERA5 frames from the public ARCO-ERA5 store.

A frame file holds one valid time: every field by its long name, ``(level, lat, lon)`` on pressure levels and
``(lat, lon)`` at the surface, latitudes south to north, longitudes east from 0, levels in hPa in the model's order,
float32, attributes ``valid_time`` (UTC ISO) and ``layout``. Read back, a frame is the model's physical dictionary
with a batch axis of 1. The static fields are a frame file of their own (``static.nc``).
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .schema import UNITS, StateSchema

LAYOUT = "woof-rda.torch-frame/1"
#: ARCO-ERA5 (Google Cloud public dataset, ERA5 hourly on 37 levels at 0.25 degree; no login).
ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ERA5_CITATION = ("Hersbach et al. (2020), ERA5 hourly data, Copernicus Climate Change Service; read from the "
                 "ARCO-ERA5 public dataset (Carver and Merose 2023). Contains modified Copernicus Climate Change "
                 "Service information.")


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(dt.timezone.utc)


def write_frame(path: Path, frame: Mapping[str, Any], schema: StateSchema, *, valid_time: Optional[str] = None,
                keys: Optional[Sequence[str]] = None, attrs: Optional[Mapping[str, Any]] = None) -> str:
    """Write one frame (batch axis dropped, or no batch axis for static fields); returns the sha256 of the field
    bytes in key order (the frame's digest)."""
    import netCDF4 as nc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(keys) if keys is not None else [k for k in frame]
    ny, nx = schema.shape
    h = hashlib.sha256()
    tmp = path.with_suffix(path.suffix + ".part")
    with nc.Dataset(str(tmp), "w", format="NETCDF4") as ds:
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        ds.createDimension("level", schema.n_levels)
        v = ds.createVariable("lat", "f8", ("lat",))
        v[:] = np.asarray(schema.lat_deg)
        v.units = "degrees_north"
        v = ds.createVariable("lon", "f8", ("lon",))
        v[:] = np.asarray(schema.lon_deg)
        v.units = "degrees_east"
        v = ds.createVariable("level", "f8", ("level",))
        v[:] = np.asarray(schema.levels_hpa, dtype=np.float64)
        v.units = "hPa"
        for k in keys:
            a = frame[k]
            a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
            a = np.asarray(a, dtype=np.float32)
            if a.ndim >= 3 and a.shape[0] == 1:       # the batch axis (no model here has a single level)
                a = a[0]
            dims = ("level", "lat", "lon") if a.ndim == 3 else ("lat", "lon")
            var = ds.createVariable(k, "f4", dims, zlib=True, complevel=1)
            var[:] = a
            var.units = UNITS.get(k, "")
            h.update(k.encode())
            h.update(np.ascontiguousarray(a).tobytes())
        ds.layout = LAYOUT
        if valid_time:
            ds.valid_time = valid_time
        for k, val in (attrs or {}).items():
            setattr(ds, k, val if isinstance(val, (str, int, float)) else str(val))
    tmp.replace(path)
    return h.hexdigest()


def read_frame(path: Path, keys: Iterable[str], *, batch: bool = True) -> Dict[str, np.ndarray]:
    import netCDF4 as nc

    out = {}
    with nc.Dataset(str(path), "r") as ds:
        ds.set_auto_mask(False)
        for k in keys:
            a = np.asarray(ds.variables[k][:], dtype=np.float32)
            out[k] = a[None] if batch else a
    return out


def frame_attr(path: Path, name: str) -> Optional[str]:
    import netCDF4 as nc

    with nc.Dataset(str(path), "r") as ds:
        return getattr(ds, name, None)


def frame_time(path: Path) -> Optional[str]:
    return frame_attr(path, "valid_time")


# ---------------------------------------------------------------------------------------------------------------------
# ERA5 from ARCO-ERA5
# ---------------------------------------------------------------------------------------------------------------------

def _box_average(a: np.ndarray, factor: int, nan_mask_from_centre: bool = False) -> np.ndarray:
    """0.25 degree (721 x 1440, south to north) to a grid ``factor`` times coarser (e.g. 181 x 360 for 4): the mean
    over each coarse cell, the 0.25 degree points on its edges at half weight (longitude periodic; at the poles the
    cell is cut at the pole). With ``nan_mask_from_centre`` a coarse point is missing where its centre point is."""
    if factor == 1:
        return a
    w1 = np.ones(2 * (factor // 2) + 1)
    w1[0] = w1[-1] = 0.5
    half = factor // 2
    lead = a.shape[:-2]
    ny, nx = a.shape[-2:]
    oy = np.arange(0, ny, factor)
    ox = np.arange(0, nx, factor)
    num = np.zeros(lead + (oy.size, ox.size))
    den = np.zeros(lead + (oy.size, ox.size))
    for i, di in enumerate(range(-half, half + 1)):
        yy = oy + di
        oky = (yy >= 0) & (yy < ny)
        yyc = np.clip(yy, 0, ny - 1)
        for j, dj in enumerate(range(-half, half + 1)):
            xx = (ox + dj) % nx
            w = w1[i] * w1[j]
            blk = a[..., yyc[:, None], xx[None, :]].astype(np.float64)
            ok = np.isfinite(blk) & oky[:, None]
            num += np.where(ok, blk, 0.0) * w
            den += ok * w
    out = (num / np.where(den > 0, den, np.nan)).astype(np.float32)
    if nan_mask_from_centre:
        centre = a[..., oy[:, None], ox[None, :]]
        out = np.where(np.isfinite(centre), out, np.nan).astype(np.float32)
    return out


def fetch_era5_frames(times: Sequence[str], schema: StateSchema, out_dir: Path, *, store: str = ARCO_ERA5,
                      log=print) -> Dict[str, Any]:
    """Write ``era5_<YYYYMMDDTHHZ>.nc`` for each time and ``static.nc`` in ``out_dir`` on the schema's grid and levels
    (read at 0.25 degree, averaged to the schema's grid when it is coarser). Returns a manifest with digests."""
    import xarray as xr

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(store, chunks=None, storage_options={"token": "anon"}, consolidated=True)
    ny, nx = schema.shape
    factor = int(round((ds.sizes["latitude"] - 1) / (ny - 1)))
    if (ds.sizes["latitude"] - 1) != factor * (ny - 1) or ds.sizes["longitude"] != factor * nx:
        raise ValueError(f"the schema's grid {ny} x {nx} is not the 0.25 degree grid divided by a whole number")
    levels = [int(round(p)) for p in schema.levels_hpa]
    manifest: Dict[str, Any] = {"store": store, "citation": ERA5_CITATION, "grid_factor": factor, "frames": {}}

    def field(name: str, t: Optional[str]) -> np.ndarray:
        var = ds[name]
        if t is not None:
            var = var.sel(time=np.datetime64(t.replace("Z", "")))
        if "level" in var.dims:
            var = var.sel(level=levels)
        a = np.asarray(var.values, dtype=np.float32)
        a = a[..., ::-1, :] if float(ds["latitude"][0]) > float(ds["latitude"][-1]) else a   # to south-to-north
        return _box_average(a, factor, nan_mask_from_centre=(name == "sea_surface_temperature"))

    for t in times:
        t0 = parse_utc(t)
        frame = {}
        for k in schema.dynamic_keys:
            frame[k] = field(k, iso(t0))
            log(f"[era5] {iso(t0)} {k} {frame[k].shape}")
        name = f"era5_{t0:%Y%m%dT%H}Z.nc"
        dig = write_frame(out_dir / name, frame, schema, valid_time=iso(t0), keys=list(schema.dynamic_keys),
                          attrs={"source": store, "citation": ERA5_CITATION})
        manifest["frames"][name] = {"valid_time": iso(t0), "sha256": dig}
    static = {k: field(k, None) if "time" not in ds[k].dims else field(k, iso(parse_utc(times[0])))
              for k in schema.static_keys}
    dig = write_frame(out_dir / "static.nc", static, schema, keys=list(schema.static_keys),
                      attrs={"source": store, "citation": ERA5_CITATION})
    manifest["frames"]["static.nc"] = {"sha256": dig}
    return manifest
