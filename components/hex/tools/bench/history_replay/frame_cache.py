"""A history frame as the forecast hands it to the writer, cached as raw words on the NVMe.

``cache(frame, out)`` reads one engine-column history file (``cuda-history.*.nc``, written by
``write_snapshot_netcdf``) once and keeps, beside a JSON manifest, every variable's words in the layout
the forecast holds them in memory before the writer sees them:

* a ``(Time, nCells, nVertLevels)`` variable as ``(levels, cells)`` float32 (the writer writes ``array.T``),
  likewise ``nEdges``/``nVertLevelsP1``/``nSoilLevels``;
* a ``(Time, nCells)`` variable as ``(cells,)``;
* the static fields (``indexToCellID``, ``latCell`` ...) as written;
* ``refl10cm_max`` is NOT kept: the writer derives it from ``refl10cm``.

``load(out)`` gives back ``(snapshot, static, constants)`` with arrays the caller owns (fresh, contiguous),
as a rank download returns them. Reading is done on many threads; each repeat of the bench reloads.

``stand_in(source_cache, grid, out)`` builds a frame of the SAME variables and level count on another
mesh: each target cell (edge) takes the source's words at the nearest source cell (edge). Real values
at real places, so the codec meets real structure. Used for 60 km when no real 60 km engine-column
frame is at home.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

STATIC = ("indexToCellID", "latCell", "lonCell", "ter", "indexToEdgeID", "latEdge", "lonEdge")
DERIVED = ("refl10cm_max",)


def _threads() -> int:
    try:
        return max(1, min(32, len(os.sched_getaffinity(0))))
    except AttributeError:
        return max(1, min(32, os.cpu_count() or 1))


def _read_variable(frame: Path, name: str, out: Path) -> dict:
    from netCDF4 import Dataset
    with Dataset(frame) as dataset:
        variable = dataset.variables[name]
        dims = tuple(variable.dimensions)
        values = variable[...]
        values = np.ma.getdata(values)
        attrs = {key: variable.getncattr(key) for key in variable.ncattrs()}
    if dims[:1] == ("Time",):
        values = values[0]
        dims = dims[1:]
    if len(dims) == 2:
        # File (cells, levels) <- memory (levels, cells): the writer writes array.T.
        values = np.ascontiguousarray(values.T)
        memory_dims = (dims[1], dims[0])
    else:
        values = np.ascontiguousarray(values)
        memory_dims = dims
    np.save(out / f"{name}.npy", values, allow_pickle=False)
    plain = {k: (v.tolist() if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else v)
             for k, v in attrs.items()}
    return {"name": name, "file_dims": list(dims), "memory_dims": list(memory_dims),
            "shape": list(values.shape), "dtype": values.dtype.str, "attrs": plain}


def cache(frame: Path, out: Path, *, workers: int | None = None) -> dict:
    """Read ``frame`` once into ``out`` (one .npy per variable plus manifest.json)."""
    from netCDF4 import Dataset
    frame, out = Path(frame).resolve(), Path(out)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("frame") == str(frame) and manifest.get("frame_bytes") == frame.stat().st_size:
            return manifest
    out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    with Dataset(frame) as dataset:
        dimensions = {k: len(v) for k, v in dataset.dimensions.items()}
        global_attrs = {k: dataset.getncattr(k) for k in dataset.ncattrs()}
        order = list(dataset.variables)
        xtime = None
        if "xtime" in dataset.variables:
            xtime = b"".join(dataset.variables["xtime"][0].tolist()).decode("ascii").strip()
        chunking = {name: dataset.variables[name].chunking() for name in order}
    names = [n for n in order if n not in ("xtime", *DERIVED)]
    # netCDF4/HDF5 is not thread safe: one process per reader.
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers or min(8, _threads()), mp_context=context) as pool:
        rows = list(pool.map(_read_variable, [frame] * len(names), names, [out] * len(names)))
    manifest = {
        "schema": "hexhist-bench.frame-cache/v1",
        "frame": str(frame), "frame_bytes": frame.stat().st_size,
        "dimensions": dimensions, "global_attrs": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                  for k, v in global_attrs.items()},
        "variable_order": order, "xtime": xtime,
        "chunking": {k: (list(v) if v != "contiguous" else v) for k, v in chunking.items()},
        "variables": {row["name"]: row for row in rows},
        "raw_bytes": int(sum(int(np.prod(r["shape"])) * np.dtype(r["dtype"]).itemsize for r in rows)),
        # The writer marks hour 0 by the snapshot's receipt step (its refl10cm_provenance text).
        "step": 0 if str(global_attrs.get("refl10cm_provenance", "")).startswith("hour 0") else 1,
        "cache_seconds": round(time.perf_counter() - began, 3),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def _owned_copy(path: Path) -> np.ndarray:
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    owned = np.empty(mapped.shape, dtype=mapped.dtype)
    owned[...] = mapped
    del mapped
    return owned


def load(out: Path, *, names=None, mapped: bool = False) -> tuple[dict, dict, dict]:
    """``(snapshot, static, manifest)``: owned arrays, read on many threads.

    ``mapped``: read-only arrays over the cache files instead (file pages the kernel can take back), for a shared
    host whose memory cannot hold the frame's words as the process's own.
    """
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    wanted = [n for n in manifest["variables"] if names is None or n in names]
    if mapped:
        values = {n: np.asarray(np.load(out / f"{n}.npy", mmap_mode="r", allow_pickle=False)) for n in wanted}
        static = {n: np.array(values.pop(n)) for n in STATIC if n in values}
        return ({"arrays": values, "valid_time": manifest["xtime"], "receipt": {"step": manifest.get("step", 1)}},
                static, manifest)
    with ThreadPoolExecutor(max_workers=_threads()) as pool:
        values = dict(zip(wanted, pool.map(lambda n: _owned_copy(out / f"{n}.npy"), wanted)))
    static = {n: values.pop(n) for n in STATIC if n in values}
    snapshot = {"arrays": values, "valid_time": manifest["xtime"], "receipt": {"step": manifest.get("step", 1)}}
    return snapshot, static, manifest


def _unit(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=1)


def stand_in(source: Path, grid: Path, out: Path, *, step: int = 0) -> dict:
    """A frame of the source's variables on ``grid``'s cells and edges, by nearest source point."""
    from netCDF4 import Dataset
    from scipy.spatial import cKDTree
    source, out = Path(source), Path(out)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    src = json.loads((source / "manifest.json").read_text())
    with Dataset(grid) as mesh:
        target = {name: np.asarray(mesh.variables[name][:]) for name in
                  ("indexToCellID", "latCell", "lonCell", "indexToEdgeID", "latEdge", "lonEdge")}
        cells, edges = len(mesh.dimensions["nCells"]), len(mesh.dimensions["nEdges"])
    pick = {}
    for kind in ("Cell", "Edge"):
        lat = np.load(source / f"lat{kind}.npy")
        lon = np.load(source / f"lon{kind}.npy")
        tree = cKDTree(_unit(lat, lon))
        _, index = tree.query(_unit(target[f"lat{kind}"], target[f"lon{kind}"]), workers=-1)
        pick[kind] = index.astype(np.int64)
    rows = {}
    for name, row in src["variables"].items():
        if name in ("indexToCellID", "latCell", "lonCell", "indexToEdgeID", "latEdge", "lonEdge"):
            values = target[name].astype(np.dtype(row["dtype"]))
        else:
            values = np.load(source / f"{name}.npy", mmap_mode="r")
            axis_dim = row["memory_dims"][-1]
            index = pick["Edge"] if axis_dim == "nEdges" else pick["Cell"]
            values = np.ascontiguousarray(np.take(values, index, axis=-1))
        np.save(out / f"{name}.npy", values, allow_pickle=False)
        rows[name] = {**row, "shape": list(values.shape)}
    dimensions = dict(src["dimensions"], nCells=cells, nEdges=edges)
    chunking = {}
    manifest = {
        **src, "schema": "hexhist-bench.frame-cache/v1",
        "frame": f"stand-in of {src['frame']} on {grid}", "frame_bytes": None,
        "stand_in": {"source": src["frame"], "grid": str(grid), "rule": "nearest source cell/edge on the sphere"},
        "dimensions": dimensions, "variables": rows, "chunking": chunking, "step": step,
        "raw_bytes": int(sum(int(np.prod(r["shape"])) * np.dtype(r["dtype"]).itemsize for r in rows.values())),
        "cache_seconds": round(time.perf_counter() - began, 3),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, default=str))
    return manifest
