"""Station selection and elevation corrections, with a differentiable joint loss."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from netCDF4 import Dataset
from scipy.spatial import cKDTree


def xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def read_mask(path):
    """Return the fixed station-cell support and its content fingerprint."""
    if path is None:
        return None, None
    mask = np.load(path, allow_pickle=False)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("station mask must be a one-dimensional boolean array")
    return mask, hashlib.sha256(mask.tobytes()).hexdigest()


def match(init, observations, lead=1, cell_mask=None):
    obs = json.loads(Path(observations).read_text())
    rows = []
    with Dataset(init) as d:
        tree = cKDTree(xyz(np.degrees(d["latCell"][:]), np.degrees(d["lonCell"][:])))
        z = np.asarray(d["ter"][:])
        land = np.asarray((d["bdyMaskCell"][:] == 0) & (d["xland"][0] < 1.5))
    if cell_mask is not None:
        if cell_mask.dtype != np.bool_ or cell_mask.shape != land.shape:
            raise ValueError("station mask must contain one boolean per mesh cell")
        land &= cell_mask
    for row in obs["by_lead"][str(lead)]:
        sid = row.get("stn") or row.get("station") or row.get("sid")
        meta = obs["stations"].get(sid, {})
        elev = meta.get("elev") if meta.get("elev") is not None else meta.get("elev_m")
        if any(v is None for v in (meta.get("lat"), meta.get("lon"), elev, row.get("t2m"))):
            continue
        dist, i = tree.query(xyz(float(meta["lat"]), float(meta["lon"])))
        dz = float(elev) - float(z[i])
        if land[i] and dist * 6371 <= 30 and abs(dz) <= 300 and np.isfinite(row["t2m"]):
            t = float(row["t2m"]) + 0.0065 * dz
            td = float(row["td2m"]) + 0.0012 * dz if row.get("td2m") is not None else np.nan
            rows.append((int(i), t, td))
    a = np.asarray(rows, dtype=np.float64)
    if not rows or not np.isfinite(a[:, 2]).any():
        raise ValueError("no usable temperature and dewpoint verification for this forecast")
    return a


def dewpoint(q, p):
    q = q.clamp(1.0e-7, 0.06)
    e_hpa = (p * q / (0.622 + 0.378 * q) / 100.0).clamp(1.0e-4, 200.0)
    lne = torch.log(e_hpa / 6.112)
    return 273.15 + 243.5 * lne / (17.67 - lne)


def station_loss(state, rows):
    device = state["t2m"].device
    i = torch.as_tensor(rows[:, 0], device=device, dtype=torch.long)
    T = torch.as_tensor(rows[:, 1], device=device)
    Td = torch.as_tensor(rows[:, 2], device=device)
    valid = torch.isfinite(Td)
    t2 = state["t2m"].double()[i]
    td2 = dewpoint(state["q2"].double()[i[valid]], state["surface_pressure"].double()[i[valid]])
    return F.huber_loss(t2, T, delta=1.5) + 0.85 * F.huber_loss(td2, Td[valid], delta=2.0)
