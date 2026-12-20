# SPDX-License-Identifier: Apache-2.0
"""Build the 120 km screen from stored free-running Hex trajectories and matched ERA5."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

from .bench_common import canonical_json, sha256_file, sha256_text, write_json

SOURCE = "b236101e2e3f8af7f9eeb646ea470c78522db2ee2fdfa6f68b67126cf1c5c6ce"
TRAIN = {"120km-20160328T12": 10, "120km-20160412T00": 10, "120km-20160623T00": 5}
VALID = {"120km-20170531T00": 10, "120km-20170904T00": 10}
LEADS = (6, 12, 24)
VARIABLES = ("T925_K", "r925_g_per_kg")
CELLS = 40962
PINS = {
    "120km-20160328T12": "88c5af5b7a85267a9db390324abae08412ac259fc79e95a5cad6074a4f91c616",
    "120km-20160412T00": "bfcc19173ca71ce669b102cc75e9a2eaaf67a8ba6ff82a73d5c8b3e62595b4ef",
    "120km-20160623T00": "900ad7b41fff11ff4dfc4b7f948c5ab4f2835841a7f81dbedb8ab47739516d41",
    "120km-20170531T00": "5d63fa61a2289c941e12fcbfb3dfc0d41045eb10da8f05624140b260e6f5bd29",
    "120km-20170904T00": "e7bb13de2452f7d43b3f66e9733a10e0c703860af5eb629f29218ec14c19f003",
}
FORMAT = "gpuwm-hex.fast-trajectory/1"


def interval(cid):
    when = datetime.strptime(cid, "120km-%Y%m%dT%H").replace(tzinfo=timezone.utc)
    return {"case": cid, "begin_utc": when.isoformat(), "end_utc": (when + timedelta(days=TRAIN[cid])).isoformat()}


def _open(base, manifest, path, arrays):
    """Read only known groups from the pinned release. Verify all shards of each requested array."""
    import zarr
    for field in arrays:
        prefix = f"{path}/{field}/"
        files = {p: row for p, row in manifest["files"].items() if p.startswith(prefix)}
        actual = {f.relative_to(base).as_posix() for f in (base / path / field).rglob("*") if f.is_file()}
        if not files or set(files) != actual:
            raise ValueError(f"{prefix} missing or extra trajectory shards")
        for name, row in files.items():
            if sha256_file(base / name) != row["sha256"]:
                raise ValueError(f"changed trajectory input {name}")
    return zarr.open_group(base / path, mode="r", use_consolidated=False)


def _regrid(lat, lon):
    """Regular ERA5 grid to native cell centres with periodic longitude."""
    import numpy as np
    y, x = (lat + 90.) / 1.5, (lon % 360.) / 1.5
    i, j = np.minimum(y.astype(int), 119), x.astype(int)
    dy, dx = y - i, x - j

    def apply(field):
        a = field[..., i, j % 240] * (1 - dx) + field[..., i, (j + 1) % 240] * dx
        b = field[..., i + 1, j % 240] * (1 - dx) + field[..., i + 1, (j + 1) % 240] * dx
        return (a * (1 - dy) + b * dy).astype("f4")

    return apply


def _features(f, static, idx):
    """Reconstruct lower profiles on all cells. Check the approximation on the saved full columns."""
    import numpy as np
    p0 = f["sfc/psfc"][idx]
    sel = f["col/cell_index"][:].astype(int)
    pressure = f["col/pressure"][idx, :10]
    sigma = np.median(pressure / p0[sel], axis=1)
    if not np.all(np.diff(sigma) < 0):
        raise ValueError("invalid near-surface pressure order")
    p = sigma[:, None] * p0[None, :]
    grid = np.log(f["level_hpa"][:] * 100.)
    target = np.log(p)
    k = np.clip(np.searchsorted(grid, target), 1, len(grid) - 1)
    a = np.clip((target - grid[k-1]) / (grid[k] - grid[k-1]), 0., 1.)
    def interp(key):
        v = f[key][idx]
        c = np.arange(CELLS)
        return v[k-1, c] * (1 - a) + v[k, c] * a

    theta = interp("pl/t") * (1.e5 / p) ** (287. / 1004.)
    qv = interp("pl/q")
    err = [float(np.sqrt(np.mean((v[:, sel] - f["col/" + name][idx, :10]) ** 2)))
           for name, v in (("theta", theta), ("qv", qv))]
    words = np.vstack((static, f["sfc/skt"][idx], theta, qv, p[:5])).T.astype("f4")
    x = (words - words.mean(0)) / np.maximum(words.std(0), 1.e-6)
    # Interpolate the two rate heads to the scored level. Omit cells outside the learned layer.
    above = (p[0] >= 92500) & (p[-1] <= 92500)
    k = np.clip((p > 92500).sum(0), 1, 9)
    c = np.arange(CELLS)
    frac = np.clip((p[k-1, c] - 92500) / (p[k-1, c] - p[k, c]), 0, 1)
    project = np.zeros((10, CELLS), dtype="f4")
    project[k-1, c], project[k, c] = 1 - frac, frac
    return x, project, above, err


def _examples(f, era, grid, area, static, cid, days):
    import numpy as np
    dates = era["time"][:]
    start = int(datetime.strptime(cid, "120km-%Y%m%dT%H").replace(tzinfo=timezone.utc).timestamp())
    i = np.searchsorted(dates, start)
    n = days * 4 + 1
    if not np.array_equal(dates[i:i+n], start + np.arange(n) * 21600):
        raise ValueError(f"{cid} ERA5 valid times do not match")
    if not np.array_equal(f["lead_hours"][:], np.arange(n) * 6):
        raise ValueError(f"{cid} bad lead hours")
    for g in (f, era):
        if g["level_hpa"][11] != 925:
            raise ValueError("the archived 925 hPa level has changed")
    forecast = np.stack((f["pl/t"][:, 11], f["pl/q"][:, 11] * 1000.), axis=1)
    q = grid(era["pl/q"][i:i+n, 11])
    truth = np.stack((grid(era["pl/t"][i:i+n, 11]), q * 1000. / (1. - q)), axis=1)
    air = (f["sfc/psfc"][:] >= 92500) & (grid(era["sfc/psfc"][i:i+n]) >= 92500)
    for day in range(days):
        j = day * 4
        x, project, above, err = _features(f, static, j)
        take = j + np.array(LEADS) // 6
        w = area[None, :] * above[None, :] * air[take]
        if np.any(w.sum(-1) <= 0):
            raise ValueError("no above-ground target cells")
        yield x, project, forecast[take] - truth[take], w / w.sum(-1, keepdims=True), err


def prepare(source, cache):
    """One CPU pass. All subsequent fitting and evaluation use the small staged arrays."""
    import numpy as np
    started = time.monotonic()
    base, out = Path(source), Path(cache)
    if sha256_file(base / "MANIFEST.json") != SOURCE:
        raise ValueError("need the pinned hex-era5-v1 manifest for the 120 km screen")
    manifest = json.loads((base / "MANIFEST.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("choose an empty cache directory")
    s = _open(base, manifest, "static/x1.40962.zarr", ["lat_deg", "lon_deg", "area_m2", "terrain_m"])
    lat, lon = s["lat_deg"][:], s["lon_deg"][:]
    if lat.shape != (CELLS,) or lon.shape != (CELLS,):
        raise ValueError("need x1.40962 native cells")
    grid = _regrid(lat, lon)
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    static = np.stack((np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon), s["terrain_m"][:]))
    era = _open(base, manifest, manifest["truth"]["path"],
                ["latitude", "longitude", "time", "level_hpa", "pl/t", "pl/q", "sfc/psfc"])
    if not (np.array_equal(era["latitude"][:], np.arange(-90, 91, 1.5)) and
            np.array_equal(era["longitude"][:], np.arange(0, 360, 1.5))):
        raise ValueError("unexpected ERA5 grid")
    files = {}
    for cid, days in {**TRAIN, **VALID}.items():
        f = _open(base, manifest, f"hex/120km/{cid}.zarr",
                  ["level_hpa", "lead_hours", "sfc/psfc", "sfc/skt", "pl/t", "pl/q",
                   "col/cell_index", "col/pressure", "col/theta", "col/qv"])
        rows = _examples(f, era, grid, s["area_m2"][:], static, cid, days)
        x, proj, delta, area, err = (np.stack(a).astype("f4") for a in zip(*rows))
        if not all(np.isfinite(a).all() for a in (x, proj, delta, area, err)):
            raise ValueError(f"{cid} nonfinite input or target")
        file = out / (cid + ".npz")
        with file.open("xb") as fd:
            np.savez(fd, x=x, projection=proj, error=delta, area=area)
        files[cid] = {"sha256": sha256_file(file), "days": days, "bytes": file.stat().st_size,
                      "mean_profile_rmse_theta_qv": err.mean(0).tolist(),
                      "mean_scored_cells": float(np.mean(np.count_nonzero(area, axis=-1)))}
    doc = {"format": FORMAT, "source_sha256": SOURCE, "mesh": "x1.40962", "leads_h": list(LEADS),
           "variables": list(VARIABLES), "train": list(TRAIN), "held_out": list(VALID), "files": files,
           "data_sha256": sha256_text(canonical_json({k: v["sha256"] for k, v in files.items()})),
           "seconds": time.monotonic() - started}
    write_json(out / "data.json", doc)
    return doc


def training_provenance():
    return {"training_kind": "hex-trajectory", "training_cases": list(TRAIN),
            "windows": [interval(cid) for cid in TRAIN],
            "sources": [{"kind": "observations", "dataset": "hex-era5-v1 / WeatherBench2 ERA5",
                         "archive_sha256": SOURCE, "sha256": PINS[cid], **interval(cid)} for cid in TRAIN]}


def load(cache, split):
    import numpy as np
    if split not in ("train", "held_out"):
        raise ValueError("select train or held_out")
    cache = Path(cache)
    doc = json.loads((cache / "data.json").read_text())
    if (doc.get("source_sha256") != SOURCE or doc.get("format") != FORMAT or
            doc.get("train") != list(TRAIN) or doc.get("held_out") != list(VALID)):
        raise ValueError("trajectory source or train/held-out split differs from the frozen screen")
    batch = []
    for cid in (TRAIN if split == "train" else VALID):
        file = cache / (cid + ".npz")
        if file.is_symlink() or sha256_file(file) != PINS[cid]:
            raise ValueError(f"{cid} differs from the pinned trajectory cache. Check inputs and preprocessing build")
        with np.load(file, allow_pickle=False) as data:
            batch.append(tuple(data[k] for k in ("x", "projection", "error", "area")))
    return tuple(np.concatenate(parts) for parts in zip(*batch))
