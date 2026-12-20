"""Reverse scratch must be local to both a rank worker and its device."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier


class RankTape(unittest.TestCase):
    def test_scratch_device_and_worker(self):
        try:
            import cupy as cp
            count = cp.cuda.runtime.getDeviceCount()
        except (ImportError, RuntimeError):
            count = 0
        if not count:
            self.skipTest("requires a CUDA device")

        from woof.hex.ad.compiled.kernels.mpas_dycore_ad import _ensure_tape
        barrier = Barrier(2, timeout=15)
        def lease(rank):
            with cp.cuda.Device(0):
                if rank == 1:
                    barrier.wait()
                buffers = _ensure_tape(128, 64, is_fp64=True)
                if rank == 0:
                    barrier.wait()
                barrier.wait()
                return buffers
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(lease, range(2))
        self.assertFalse(any(x.data.ptr == y.data.ptr for x, y in zip(a, b)))

    def test_switch_device(self):
        try:
            import cupy as cp
            count = cp.cuda.runtime.getDeviceCount()
        except (ImportError, RuntimeError):
            count = 0
        if count < 2:
            self.skipTest("requires two CUDA devices")
        from woof.hex.ad.compiled.kernels.mpas_dycore_ad import _ensure_tape
        for rank in (0, 1, 0):
            with cp.cuda.Device(rank):
                buf = _ensure_tape(128, 64, is_fp64=True)
                self.assertEqual([int(a.device.id) for a in buf], [rank] * len(buf))


if __name__ == "__main__":
    unittest.main()
