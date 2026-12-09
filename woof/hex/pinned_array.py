"""Immutable CUDA buffers parked in page-locked host memory."""
from typing import Any

import numpy as np


class PinnedDeviceArray:
    """An immutable array moved between pinned host memory and the current stream."""

    __slots__ = ("_host",)

    def __init__(self, device: Any) -> None:
        import cupy as cp

        memory = cp.cuda.alloc_pinned_memory(device.nbytes)
        host = np.ndarray(device.shape, dtype=device.dtype, buffer=memory)
        device.get(out=host)
        host.flags.writeable = False
        self._host = host

    @property
    def nbytes(self) -> int:
        return self._host.nbytes

    def upload(self) -> Any:
        import cupy as cp

        # Complete the copy before the caller can release the pinned storage.
        return cp.asarray(self._host, blocking=True)
