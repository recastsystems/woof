# SPDX-License-Identifier: Apache-2.0
"""Make a terminal station seed for the experimental native column reverse on CPU."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from .station_provenance import file_sha256

FIELDS = ("t2m", "q2", "surface_pressure")


def _clock(ds):
    raw = ds["xtime"][0].tobytes().decode("ascii").rstrip("\x00 ")
    return datetime.strptime(raw.replace("T", "_"), "%Y-%m-%d_%H:%M:%S")


def _terminal(init, history):
    from netCDF4 import Dataset
    from ...netcdf_lock import NETCDF
    with NETCDF, Dataset(init) as ic, Dataset(history) as fc:
        for f in (ic, fc):
            f.set_auto_maskandscale(False)
        n, nz = len(ic.dimensions["nCells"]), len(ic.dimensions["nVertLevels"])
        if len(fc.dimensions["Time"]) != 1 or len(fc.dimensions["nCells"]) != n:
            raise ValueError("history needs exactly one time and the same number of cells as init")
        for key in ("latCell", "lonCell"):
            if key in fc.variables and not np.allclose(ic[key][:], fc[key][:], rtol=0, atol=5.e-7):
                raise ValueError(f"history and init differ in {key} or cell order")
        start, end = _clock(ic), _clock(fc)
        seconds = int((end-start).total_seconds())
        if seconds <= 0:
            raise ValueError("history must follow the start")
        data = {}
        for key in FIELDS:
            if key not in fc.variables or fc[key].dimensions != ("Time", "nCells"):
                raise ValueError(f"history needs {key}[Time,nCells] in native order")
            data[key] = np.ascontiguousarray(fc[key][0], dtype=np.float32)
    return start, seconds, nz, data


def differentiate(fields, rows):
    """The same joint Huber objective as train_case. Repeated cells sum by autograd."""
    import torch
    from .station_loss import station_loss
    state = {k:torch.as_tensor(fields[k], dtype=torch.float64).requires_grad_() for k in FIELDS}
    if any(v.ndim != 1 or v.shape != state["t2m"].shape for v in state.values()):
        raise ValueError("station diagnostics must be equal-length cell vectors")
    ids = rows[:,0].astype(np.int64)
    if (np.any(ids < 0) or np.any(ids >= len(state["t2m"])) or
            any(not torch.isfinite(x[ids]).all() for x in state.values())):
        raise ValueError("invalid station cells or nonfinite station diagnostics")
    loss = station_loss(state, rows)
    grads = torch.autograd.grad(loss, tuple(state.values()))
    if not torch.isfinite(loss) or any(not g.isfinite().all() for g in grads):
        raise ValueError("nonfinite station loss or gradient")
    return loss.item(), {k:g.numpy() for k,g in zip(FIELDS, grads)}


def write_seed(*, init, history, obs, weights, out, station_mask=None):
    """Bind the terminal fields, observation support, checkpoint and exact start to one NPZ."""
    from ..column_tendency import atomic_npz, load_weights
    from .station_loss import match, read_mask
    init, history, obs, weights, out = map(Path, (init, history, obs, weights, out))
    if out.exists():
        raise FileExistsError(f"choose a new seed path, {out} already exists")
    load_weights(weights)
    start, seconds, nz, data = _terminal(init, history)
    archive = json.loads(obs.read_text(encoding="utf-8"))
    unit = archive.get("unit", "hours")
    factor = {"hours":3600, "minutes":60, "seconds":1}.get(unit)
    if factor is None or seconds % factor or str(seconds // factor) not in archive["by_lead"]:
        raise ValueError(f"no station lead for +{seconds} seconds in by_lead (unit {unit})")
    mask, mask_hash = read_mask(None if station_mask is None else Path(station_mask))
    rows = match(init, obs, lead=seconds//factor, cell_mask=mask)
    loss, gradient = differentiate(data, rows)
    info = dict(date=start.strftime("%Y-%m-%dT%H"), start_time=start.strftime("%Y-%m-%d_%H:%M:%S"),
                lead_seconds=seconds, nz=nz, cells=len(data["t2m"]), loss=loss,
                t_count=len(rows), td_count=int(np.isfinite(rows[:,2]).sum()),
                init_sha256=file_sha256(init), history_sha256=file_sha256(history),
                checkpoint_sha256=file_sha256(weights), observations_sha256=file_sha256(obs),
                station_mask_sha256=mask_hash or "",
                station_rows_sha256=hashlib.sha256(np.asarray(rows,dtype="<f8",order="C").tobytes()).hexdigest())
    atomic_npz(out, **info, **gradient, base_t2m=data["t2m"], base_q2=data["q2"],
               base_surface_pressure=data["surface_pressure"])
    return {**info, "seed_sha256":file_sha256(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, msg in (("init","the recording's cold start"),
                     ("history","single-time ordinary history with t2m, q2, surface_pressure and xtime"),
                     ("obs","station JSON with stations and by_lead, unit defaults to hours"),
                     ("weights","column checkpoint used by the forecast"),
                     ("out","new seed NPZ for native_column_gradient --seed")):
        parser.add_argument("--"+key, type=Path, required=True, help=msg)
    parser.add_argument("--station-mask", type=Path, help="optional fixed boolean NPY mask over cells")
    args = parser.parse_args()
    print(json.dumps(write_seed(**vars(args)), allow_nan=False))


if __name__ == "__main__":
    main()
