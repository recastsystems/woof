#!/usr/bin/env python3
"""Resolve every extra of woof hex beside each extra of woof it is meant to meet, with pip, before a release.

    python tools/check_extra_pairs.py --hex dist/gpuwm_hex-0.7.16-cp314-cp314-manylinux_2_28_x86_64.whl \\
        --gpuwm dist/gpuwm-3.0.21-py3-none-any.whl
    python tools/check_extra_pairs.py --hex "woof hex==0.8.0" --gpuwm "gpuwm==3.1.0" --python-version 3.14

THE BREAKAGE THIS CHECK PREVENTS (21 Dec 2026): [ad] pinned cuda-toolkit 13.4.3, which fits no CUDA 13 PyTorch
(2.15.0 pins cuda-toolkit 13.2.2), so `pip install "recast-woof[ad]" "recast-woof[torch]"` was refused and the derivative
commands could not share an environment with WOOF-ArWen's PyTorch front.  Nothing resolved the extras in pairs.

Each pair is `pip install --dry-run --ignore-installed --quiet "<hex>[A]" "<woof>[B]"` in this Python (pip reads
metadata, installs nothing).  Exit 0 when every pair resolves, 1 with each refused pair and pip's last lines, 2 when
pip cannot be run.  tests/test_extra_pairs.py holds the table below to the extras pyproject.toml declares.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

#: each extra of woof hex and the extras of woof installed beside it (the same CUDA major)
PARTNERS = {
    "gpu": ("gpu", "torch-cu12"),
    "gpu-cu12": ("gpu-cu12", "torch-cu12"),
    "gpu-cu13": ("gpu-cu13", "torch"),
    "ad": ("gpu-cu13", "torch"),
    "ad-example": ("gpu-cu13",),          # its exact pins exclude every CUDA 13 PyTorch, by design
    "training": ("gpu-cu13", "torch"),
    "torch": ("gpu-cu13", "torch"),
    "nccl-cu12": ("gpu-cu12",),
    "nccl-cu13": ("gpu-cu13",),
    "multihost": ("gpu-cu12",),
    "mpi": ("gpu-cu13",),
    "ocean": ("gpu-cu13",),
}
#: The platform tags offered to pip with --python-version: pip takes exactly the tags named, and a manylinux_2_28 host
#: takes every older one.  NVIDIA's wheels are tagged 2_17, 2_18 and 2_27, CuPy's 2_28.  THE BREAKAGE (21 Dec 2026): the
#: list named 2_28, 2_27, 2_17 and 2014 only, so NCCL 2.30.7 (a 2_18 wheel, the one torch 2.15.0 pins) was "not
#: available" and every pair that needs it read REFUSED.
PLATFORM_TAGS = (*(f"manylinux_2_{minor}_x86_64" for minor in range(28, 16, -1)), "manylinux2014_x86_64")
#: extras with no pair to resolve, and why
NOT_PAIRED = {"rocm": "AMD's CuPy: no CUDA package to meet", "dev": "the test tools"}


def pairs(extras) -> list[tuple[str, str]]:
    """(our extra, woof's extra) for every declared extra; an extra in neither table is an error, named."""
    missing = sorted(e for e in extras if e not in PARTNERS and e not in NOT_PAIRED)
    if missing:
        raise KeyError(f"tools/check_extra_pairs.py: no partner extras for {missing}; add them to PARTNERS")
    return [(ours, theirs) for ours in extras if ours not in NOT_PAIRED for theirs in PARTNERS[ours]]


def _spec(where: str, extra: str) -> str:
    """``where`` with ``extra``: after a wheel or folder path, or between a requirement's name and its version."""
    if "/" in where or where.endswith(".whl") or Path(where).exists():
        return f"{where}[{extra}]"
    cut = next((i for i, c in enumerate(where) if c in "=<>!~ ;"), len(where))
    return f"{where[:cut]}[{extra}]{where[cut:]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hex", required=True, help="the woof hex wheel, source folder, or requirement (woof hex==X)")
    ap.add_argument("--gpuwm", required=True, help="the woof wheel, source folder, or requirement (woof==X)")
    ap.add_argument("--pyproject", type=Path, default=Path(__file__).resolve().parents[1] / "pyproject.toml")
    ap.add_argument("--only", default=None, help="OURS:THEIRS, one pair")
    ap.add_argument("--python-version", default=None,
                    help="resolve for this Python (3.14) on manylinux x86_64 from wheels alone, not for this one")
    args = ap.parse_args(argv)
    if args.only:
        todo = [tuple(args.only.split(":", 1))]
    else:
        todo = pairs(tomllib.loads(args.pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"])
    refused = []
    for ours, theirs in todo:
        cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet",
               "--disable-pip-version-check", _spec(args.hex, ours), _spec(args.gpuwm, theirs)]
        if args.python_version:
            cmd[5:5] = ["--python-version", args.python_version, *[x for t in PLATFORM_TAGS for x in ("--platform", t)],
                        "--only-binary=:all:"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"check_extra_pairs: pip could not run for [{ours}] + woof[{theirs}]: {error}", file=sys.stderr)
            return 2
        ok = proc.returncode == 0
        print(f"{'resolves' if ok else 'REFUSED '}  woof hex[{ours}] + woof[{theirs}]", flush=True)
        if not ok:
            tail = [line for line in (proc.stderr or proc.stdout).splitlines() if line.strip()][-6:]
            refused.append((ours, theirs, tail))
            for line in tail:
                print(f"    {line}")
    if refused:
        print(f"check_extra_pairs: {len(refused)} of {len(todo)} pairs refused", file=sys.stderr)
        return 1
    print(f"check_extra_pairs: all {len(todo)} pairs resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
