"""Two-parameter Bowen redistribution from initial top-soil wetness and a land mask."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from netCDF4 import Dataset

LV = 2.501e6


def basis(init):
    with Dataset(init) as ds:
        mask = (ds["xland"][0, :] < 1.5) & (ds["bdyMaskCell"][:] == 0)
        soil = np.clip((ds["smois"][0, :, 0] - 0.25) / 0.25, -1.0, 1.0)
    return torch.as_tensor(np.asarray(np.stack((mask, mask * soil)), dtype=np.float32))


def flux_table(weights, inputs):
    # tanh keeps the exchange bounded by 60 W/m2 at every land cell.
    bowen = 60 * torch.tanh(weights @ inputs)
    return torch.stack((bowen, -bowen, -bowen / LV))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("init", type=Path)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights", type=float, nargs=2, default=(0.0, 0.0))
    source.add_argument("--checkpoint", type=Path, help="Load a surface-bowen-weights/v1 JSON checkpoint")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Use the training device when writing a table for a recorded gradient",
    )
    args = parser.parse_args()
    weights = args.weights
    if args.checkpoint is not None:
        checkpoint = json.loads(args.checkpoint.read_text())
        if checkpoint.get("schema") != "surface-bowen-weights/v1":
            parser.error("unsupported Bowen checkpoint schema")
        weights = checkpoint.get("weights")
    values = np.asarray(weights, dtype=np.float32)
    if values.shape != (2,) or not np.isfinite(values).all():
        parser.error("Bowen weights must be two finite values")
    table = flux_table(torch.as_tensor(values, device=args.device), basis(args.init).to(args.device))
    encoded = table.cpu().numpy()
    if args.steps:
        encoded = np.repeat(encoded[None, :, :], args.steps, axis=0)
    np.save(args.output, encoded)
