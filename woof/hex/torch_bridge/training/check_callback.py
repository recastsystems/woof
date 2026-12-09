"""Verify nonzero CUDA table creation against the normal PyTorch window callback."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np
from .bowen import basis
from woof.hex.torch_bridge.autograd import run_window
from woof.hex.torch_bridge.engine import WindowSpec
from .train_case import Bowen, FLUX


class Capture:
    xp = cp

    def __init__(self, generated):
        self.generated = generated
        self.ncol = generated.shape[-1]
        self.calls = 0

    def run_forward(self, window, callback, record=True):
        for k in range(window.length):
            output = callback(k, {})
            for i, field in enumerate(FLUX):
                actual = cp.asnumpy(output[field])
                np.testing.assert_array_equal(actual.view(np.uint32), self.generated[k, i].view(np.uint32))
            self.calls += 1

    def state(self):
        return {"probe": cp.zeros(self.ncol, cp.float32)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("init", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    table = args.out / "nonzero.npy"
    weights = [0.071, -0.113]
    cmd = [
        sys.executable,
        "-m", "woof.hex.torch_bridge.training.bowen",
        str(args.init),
        str(table),
        "--steps",
        "2",
        "--device",
        "cuda",
        "--weights",
        *(str(w) for w in weights),
    ]
    subprocess.run(cmd, check=True)
    arr = np.load(table)
    engine = Capture(arr)
    model = Bowen(basis(args.init), weights).cuda()
    run_window(
        engine,
        model,
        WindowSpec(str(args.init), 0, 2),
        boundaries=[2],
        out_fields=["probe"],
        form="v0",
        keep="graph",
    )
    count = int(np.count_nonzero(arr))
    assert count and engine.calls == 2
    (args.out / "receipt.json").write_text(
        json.dumps(
            dict(
                device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                weights=weights,
                shape=arr.shape,
                nonzero=count,
                checked_f32=arr.size,
                bit_differences=0,
                callback_calls=engine.calls,
                encoded_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
