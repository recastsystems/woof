"""Recorded post-RUC corrections to the surface energy partition (single rank)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from woof.hex.ad.external_tendency import KIND, MODULE_KEY, SOURCE, THREADS


class SurfaceFlux:
    """Apply physical flux increments before the downstream surface diagnostic and PBL calls.

    The table contains cellwise HFX, LH (W m-2) and QFX (kg m-2 s-1) in that order.
    Each row is an independent input of the existing Axpy reverse rule. The producing
    PyTorch module enforces HFX + LH = 0 and QFX = LH/Lv.
    """

    def __init__(self, provider, filename):
        from woof.hex.cuda_backend.runtime import KernelCache

        self.n = int(provider.session.layout.dimensions["nCellsSolve"])
        if self.n != int(provider.session.layout.dimensions["nCells"]):
            raise ValueError("the surface-flux table requires an unpartitioned forecast")
        table = np.load(filename, allow_pickle=False)
        if (
            table.ndim not in (2, 3)
            or table.shape[-2:] != (3, self.n)
            or table.dtype != np.float32
            or not np.isfinite(table).all()
        ):
            raise ValueError(
                f"{filename} requires three finite float32 rows per time slice of {self.n} cells"
            )
        self.flux = provider.cp.asarray(np.ascontiguousarray(table))
        self.step = 0
        self.kernel = KernelCache().raw_kernel(KIND, SOURCE, module_key=MODULE_KEY)
        self.targets = []
        for name in ("hfx", "lh", "qfx"):
            field = provider.field("diag_physics", name)
            if (
                field.ndim != 1
                or field.size < self.n
                or field.dtype != np.float32
                or not field.flags.c_contiguous
            ):
                raise ValueError(f"unexpected RUC field {name} with {field.shape} {field.dtype}")
            self.targets.append(field[: self.n])

        receipt = os.environ.get("WOOF_HEX_SURFACE_FLUX_RECEIPT")
        if receipt:
            capture = Path(os.environ.get("BINDER_CAPTURE_DIR", "untraced")).name
            diagnostic = {
                name: int(provider.field(pool, name).data.ptr)
                for pool, name in (
                    ("diag_physics", "t2m"),
                    ("diag_physics", "q2"),
                    ("diag", "surface_pressure"),
                )
            }
            Path(receipt + "." + capture + f".{os.getpid()}.json").write_text(
                json.dumps(
                    {
                        "n_cells": self.n,
                        "diagnostic_device_addresses": diagnostic,
                        "table_device_address": int(self.flux.data.ptr),
                        "table": str(filename),
                    }
                )
            )

    def apply(self):
        blocks = ((self.n + THREADS - 1) // THREADS,)
        values = self.flux if self.flux.ndim == 2 else self.flux[self.step]
        for row, target in enumerate(self.targets):
            self.kernel(blocks, (THREADS,), (np.int32(self.n), values[row], target))
        self.step += 1
