"""One equal-day full-batch Adam update from actual daily native gradients."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--receipts", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--learning-rate", type=float, default=0.025)
    args = p.parse_args()
    expected = json.loads(args.split.read_text())["train_days"]
    daily = [json.loads(path.read_text()) for path in args.receipts]
    if sorted(r["cycle"] for r in daily) != sorted(expected):
        raise ValueError("daily results must match every dated training case exactly once")
    first = daily[0]["weights"]
    if not all(r["weights"] == first and r["replay_diff"] == 0 and r["replay_equal"] > 0 for r in daily):
        raise ValueError("all gradients must be from the same weights and checked replays")
    grad = np.mean(np.asarray([r["gradient"] for r in daily], dtype=np.float64), axis=0)
    if not np.isfinite(grad).all() or not grad.any():
        raise ValueError("unusable batch gradient")
    param = torch.nn.Parameter(torch.tensor(first, dtype=torch.float32))
    opt = torch.optim.Adam([param], lr=args.learning_rate)
    param.grad = torch.from_numpy(grad.astype(np.float32))
    start = time.perf_counter()
    opt.step()
    updated = param.detach().tolist()
    output = {
        "weights": updated,
        "old_weights": first,
        "counts": len(daily),
        "gradient": grad.tolist(),
        "objective": float(np.mean([r["loss"] for r in daily])),
        "training_days": expected,
        "epoch_serial_compute_s": sum(r["step_s"] for r in daily) + time.perf_counter() - start,
        "recording_s": sum(r["record_s"] for r in daily),
        "learning_rate": args.learning_rate,
        "inputs": [str(p) for p in args.receipts],
    }
    args.out.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
