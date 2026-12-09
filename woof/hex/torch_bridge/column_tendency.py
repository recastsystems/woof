# SPDX-License-Identifier: Apache-2.0
"""The bounded initial-column correction for MPAS theta and water vapor.

The encoder reads the forecast's own initial conditions and grid. It writes
the two physical rate arrays consumed by WOOF_HEX_EXTERNAL_TENDENCY.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

LEVELS = 10
INPUTS = 31
THETA_CAP = 3.0e-3
QV_CAP = 2.0e-6
SCHEMA = "gpuwm.column-tendency/v1"


class ColumnPhysicsCorrector(nn.Module):
    """The two-head, 64-wide residual MLP from the one-hour proof."""

    def __init__(self, seed: int = 20261120):
        super().__init__()
        hidden = 64
        self.fc1 = nn.Linear(INPUTS, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.head_th = nn.Linear(hidden, LEVELS)
        self.head_qv = nn.Linear(hidden, LEVELS)
        self.act = nn.SiLU()
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for layer in (self.fc1, self.fc2):
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=gen) * (1.0 / math.sqrt(layer.in_features)))
                layer.bias.zero_()
            for head in (self.head_th, self.head_qv):
                head.weight.copy_(torch.randn(head.weight.shape, generator=gen) * 1.0e-4)
                head.bias.zero_()

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act(self.ln1(self.fc1(features)))
        h = h + self.act(self.ln2(self.fc2(h)))
        theta = THETA_CAP * torch.tanh(self.head_th(h)).T
        qv = QV_CAP * torch.tanh(self.head_qv(h)).T
        return theta.contiguous(), qv.contiguous()


def column_features(init: Path, grid: Path) -> tuple[np.ndarray, int]:
    from netCDF4 import Dataset

    with Dataset(init) as ds, Dataset(grid) as gd:
        for nc in (ds, gd):
            nc.set_auto_mask(False)
        n, nz = len(ds.dimensions["nCells"]), len(ds.dimensions["nVertLevels"])
        if nz < LEVELS or len(gd.dimensions["nCells"]) != n:
            raise ValueError("theta/qv correction requires ten levels and matching grid and initial cells")
        def profile(name, levels):
            return np.asarray(ds[name][0, :, :levels], np.float32)
        lat = np.asarray(gd["latCell"][:], np.float32).reshape(n)
        lon = np.asarray(gd["lonCell"][:], np.float32).reshape(n)
        theta, qv = profile("theta", LEVELS), profile("qv", LEVELS)
        pressure = profile("pressure", 5) if "pressure" in ds.variables else profile("pressure_base", 5) + profile("pressure_p", 5)
        terrain = np.asarray(ds["ter"][:], np.float32).reshape(n) if "ter" in ds.variables else np.zeros(n, np.float32)
        skin = np.asarray(ds["skintemp"][0, :], np.float32).reshape(n) if "skintemp" in ds.variables else theta[:, 0]
    static = np.stack((np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon), terrain, skin), axis=1)
    words = np.concatenate((static, theta, qv, pressure), axis=1)
    normalized = (words - words.mean(axis=0, keepdims=True)) / np.maximum(words.std(axis=0, keepdims=True), np.float32(1e-6))
    if normalized.shape != (n, INPUTS) or not np.isfinite(normalized).all():
        raise ValueError("nonfinite or incomplete initial column features")
    return np.ascontiguousarray(normalized), nz


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        pending = Path(f.name)
    try:
        with pending.open("wb") as sink:
            np.savez_compressed(sink, **arrays)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def save_weights(path, model):
    atomic_npz(path, schema=np.array(SCHEMA), **{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})


def load_weights(path):
    model = ColumnPhysicsCorrector()
    with np.load(path, allow_pickle=False) as z:
        if str(z["schema"]) != SCHEMA or set(z.files) != {"schema", *model.state_dict()}:
            raise ValueError("incompatible column correction weights")
        state = {}
        for key, target in model.state_dict().items():
            x = z[key]
            if x.shape != tuple(target.shape) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"invalid column correction parameter {key}")
            state[key] = torch.from_numpy(x)
        model.load_state_dict(state, strict=True)
    return model


def encode(model, features, nz, *, steps=None):
    if steps is not None and steps < 1:
        raise ValueError("steps must be positive")
    feat = torch.from_numpy(features)
    with torch.no_grad():
        low = model(feat)
    out = {}
    for key, data in zip(("theta", "qv"), low, strict=True):
        rates = np.zeros((nz, features.shape[0]), dtype=np.float32)
        rates[:LEVELS] = data.numpy()
        if not np.isfinite(rates).all():
            raise ValueError(f"invalid {key} rate")
        out[key] = rates if steps is None else np.broadcast_to(rates, (steps, *rates.shape))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    init_weights = cmd.add_parser("init")
    init_weights.add_argument("--out", type=Path, required=True)
    make = cmd.add_parser("encode")
    for arg in ("weights","grid","init","out"):
        make.add_argument("--"+arg, type=Path, required=True)
    # woof hex 0.7.4: the external-tendency slot (ad/external_tendency.py, a file gpuwm 3.0.9 pins byte for byte) reads
    # only per-step tables, so the table names its step count; a time-independent table needs that file's next re-pin.
    make.add_argument("--steps", type=int, required=True,
                      help="Model steps the table covers (at least the forecast's step count); the same rates in each")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "init":
        save_weights(args.out, ColumnPhysicsCorrector())
    else:
        features,nz=column_features(args.init,args.grid)
        atomic_npz(args.out, **encode(load_weights(args.weights), features, nz, steps=args.steps))


if __name__ == "__main__":
    main()
