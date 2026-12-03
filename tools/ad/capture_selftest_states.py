"""Remake woof/ad/fixtures/selftest_states.npz from a woof forecast.

    python tools/ad/capture_selftest_states.py [--grid 24] [--steps 30] [--out PATH]

Runs the forecast woof.ad.selftest.capture_states describes (needs a CUDA
card, about a minute), captures the arguments of the last coriolis_curvature
launch through the launch observer, and writes them with the forecast's water
vapour and level heights.  The shipped fixture was made with the defaults.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    from woof.ad import selftest
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--grid", type=int, default=24)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", type=Path, default=selftest.FIXTURE)
    args = ap.parse_args(argv)
    states = selftest.capture_states(args.grid, args.steps)
    selftest.save_states(states, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes): {states['info']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
