"""The surge kernels, compiled at run time like every other kernel in the engine.

NVRTC (or hiprtc on AMD) comes with the pip install; ``nvcc`` does not.  Until 3.0.20 both surge
doors built a shared library with ``nvcc`` and a plain install stopped there.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent / "kernels"
OPTIONS = ("-std=c++17",)

#: The C structures of kernels/surge.cu and device.cu, laid out as the compiler lays them out.
PARAMETERS = np.dtype(
    [(n, "<i4") for n in ("nx", "ny", "fx", "fy", "nt", "ng", "boundary_mask")]
    + [(n, "<f8") for n in ("west", "south", "dlon", "dlat", "fwest", "fsouth", "fdlon", "fdlat",
                            "duration", "max_dt", "output_interval")]
    + [(n, "<f4") for n in ("dry", "manning", "cfl", "reference_pressure", "initial_level")], align=True)
CLOCK = np.dtype([("t", "<f8"), ("stop", "<f8"), ("dt", "<f4"), ("wave", "<f4"), ("steps", "<u8"),
                  ("bad", "<i4"), ("worst_negative", "<f4"), ("boundary", "<f8"), ("roundoff", "<f8")],
                 align=True)
STATISTICS = np.dtype([("volume", "<f8"), ("max_eta", "<f4"), ("max_speed", "<f4"), ("min_h", "<f4"),
                       ("wet_land", "<u8")], align=True)
DEVICE_PARAMETERS = np.dtype(
    [(n, "<i4") for n in ("nx", "ny", "boundary_mask")] + [(n, "<f8") for n in ("dx", "dy")]
    + [(n, "<f4") for n in ("dry", "manning", "initial_level", "boundary_level", "reference_pressure",
                            "cfl")], align=True)
PLANES = ("bed", "wet", "lat", "ca", "sa", "pressure", "tx", "ty", "hs", "tp", "direction",
          "u", "first", "second", "xf", "yf", "clock", "theta", "stress", "eta", "inundation", "bad",
          "sx", "sy")
DEVICE_PLANES = np.dtype([(n, "<u8") for n in PLANES], align=True)
STATE_BYTES, FLUX_BYTES = 16, 40


def record(dtype, **values):
    """One structure passed to a kernel by value."""
    row = np.zeros(1, dtype)
    for name, value in values.items():
        row[name] = value
    return row


def source(name):
    text = (FOLDER / name).read_text(encoding="utf-8")
    return text.replace('#include "surge.cu"\n', (FOLDER / "surge.cu").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def kernels(name):
    """``launch(kernel, threads, args)`` for one kernel file, on the caller's device and stream."""
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    code = source(name)
    module = cp.RawModule(code=code, options=OPTIONS)
    record_module(f"woof.ocean.surge:{Path(name).stem}", source=code, options=OPTIONS, module=module)
    functions = {}

    def launch(kernel, threads, args, block=256):
        function = functions.get(kernel)
        if function is None:
            function = functions[kernel] = module.get_function(kernel)
        function(((threads + block - 1) // block,), (block,), args)
    return launch
