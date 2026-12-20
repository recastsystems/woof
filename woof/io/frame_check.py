"""Flag history frames where a field was written as all zeros.

``python -m woof.io.frame_check WRFOUT [WRFOUT ...]`` exits 1 and names
each (file, frame, variable) where a floating field is exactly zero at every
point while it was not in an earlier frame of the same run, or where one of
the fields that are never zero over a whole domain (``NEVER_ZERO``) is zero
everywhere.  Exit 0 means no such frame.

Why it exists: from 2.9.4 through 3.0.14 a strided field copied straight to
host once a frame passed the device snapshot budget could be downloaded
before the gather that fills it had run (fixed in 3.0.15).  The field was
then written as zeros, or as stale bytes, with no error.  This finds the
zeros in runs already made; stale bytes need a rerun to be ruled out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

#: Fields that are never exactly zero over a whole domain in any frame.
NEVER_ZERO = frozenset({"T", "THM", "PB", "PHB", "MUB", "PSFC", "QVAPOR"})


def zero_frames(paths) -> list[tuple[str, int, str, str]]:
    """``(path, frame, Times, variable)`` for each frame flagged, in run order."""
    import netCDF4

    from woof.io.netcdf_serialization import netcdf4_session

    seen_nonzero: set[str] = set()
    flagged = []
    for path in sorted(Path(p) for p in paths):
        with netcdf4_session(), netCDF4.Dataset(path) as dataset:
            dataset.set_auto_mask(False)
            frames = len(dataset.dimensions["Time"]) if "Time" in dataset.dimensions else 0
            times = dataset.variables.get("Times")
            for frame in range(frames):
                stamp = (b"".join(times[frame]).decode("ascii", "replace")
                         if times is not None else "")
                for name, variable in dataset.variables.items():
                    if (not variable.dimensions or variable.dimensions[0] != "Time"
                            or variable.dtype.kind != "f" or variable.size <= frames):
                        continue
                    zero = not np.any(np.asarray(variable[frame]))
                    if zero and (name in seen_nonzero or name in NEVER_ZERO):
                        flagged.append((str(path), frame, stamp, name))
                    elif not zero:
                        seen_nonzero.add(name)
    return flagged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m woof.io.frame_check",
        description="flag history frames where a field was written as all zeros")
    parser.add_argument("wrfout", nargs="+", help="history files of one run")
    args = parser.parse_args(argv)
    flagged = zero_frames(args.wrfout)
    for path, frame, stamp, name in flagged:
        print(f"{path} frame {frame} {stamp} {name}: zero everywhere")
    print(f"{len(flagged)} zero frame(s) in {len(args.wrfout)} file(s)")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
