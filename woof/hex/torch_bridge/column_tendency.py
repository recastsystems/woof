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

from .column_features import INPUTS, LEVELS, QV_CAP, SCHEMA, THETA_CAP, column_features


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
        # Transpose cell and level axes only. The same layer can process a
        # resident batch of cases without transposing their batch axis.
        theta = THETA_CAP * torch.tanh(self.head_th(h)).transpose(-1, -2)
        qv = QV_CAP * torch.tanh(self.head_qv(h)).transpose(-1, -2)
        return theta.contiguous(), qv.contiguous()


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
    make.add_argument("--steps", type=int, help="Write separate per-step storage for adjoint recording")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "init":
        save_weights(args.out, ColumnPhysicsCorrector())
    else:
        features,nz=column_features(args.init,args.grid)
        atomic_npz(args.out, **encode(load_weights(args.weights), features, nz, steps=args.steps))


if __name__ == "__main__":
    main()
