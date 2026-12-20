"""A zero tangent is an overwrite. The live two-rank exchange must agree with its reverse."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
import numpy as np


class SparseHalo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            ready = cp.cuda.runtime.getDeviceCount() > 0
        except (ImportError, RuntimeError):
            ready = False
        if not ready:
            raise unittest.SkipTest("needs a CUDA device")

    def check_exchange(self, dtype):
        import cupy as cp
        from woof.hex.ad.compiled.halo_ad import HaloAdjointPlan, SameHostHaloAdjointLink
        from woof.hex.partition_samehost_tables_v841 import PeerHaloTables

        def table(peer):
            empty = np.empty(0, np.int64)
            return SimpleNamespace(peers=(PeerHaloTables(peer, np.array([0]), np.array([2]), empty, empty),))

        link = SameHostHaloAdjointLink(HaloAdjointPlan([table(1), table(0)], devices=[0, 0]))
        shape = (2, 3)
        x = cp.asarray([[2, 3, 7], [5, 6, 8]], dtype=dtype)
        y = cp.asarray([[1, 2, 3], [4, 5, 6]], dtype=dtype)
        cp.cuda.get_current_stream().synchronize()

        def worker(r):
            with cp.cuda.Stream(non_blocking=True):
                tx = link.exchange_tl(r, "one", [("test", x.copy() if r else None, "cell", shape, dtype)])[0]
                gy = link.exchange_ad(r, "one", [("test", y.copy(), "cell", shape)])[0]
                return tx, gy

        with ThreadPoolExecutor(2) as pool:
            (tx0, gy0), (tx1, gy1) = pool.map(worker, [0, 1])
        cp.testing.assert_array_equal(tx1[:, 2], cp.zeros(2))
        cp.testing.assert_array_equal(tx0[:, 2], x[:, 0])
        cp.testing.assert_array_equal(gy0[:, 2], cp.zeros(2))
        self.assertEqual(float(cp.sum((tx0 + tx1) * y)), float(cp.sum(x * gy1)))

    def test_padded_step_restores_last_level(self):
        import cupy as cp
        from woof.hex.ad.compiled.halo_ad import ObservingHaloExchanger
        from woof.hex.ad.compiled.tape import StepTape

        # The last column is padding. Real halo writes reach the last physical
        # column in every row, beyond the logical byte count of the sliced view.
        a = cp.arange(12, dtype=cp.float32).reshape(3, 4)
        original = a.copy()
        tape = StepTape(max_vram_bytes=4096)
        engine = SimpleNamespace(
            active=True, tl_active=False, offload_intermediates=False, _in_hook=False,
            _written_ptrs=set(), pin=lambda arr: None, tape=tape, record_custom_op=tape.record_op,
            grad_view=lambda arr, create: None,
        )
        base = SimpleNamespace(tables=SimpleNamespace(n_local_cells=3),
                               _round=lambda *args, **kw: a[:, 2].fill(-1))
        link = SimpleNamespace(exchange_ad=lambda *args: [None])
        try:
            ObservingHaloExchanger(base, engine, link, 0)._round("A", [("test", a, "cell")])
            self.assertEqual(float(a[-1, 2]), -1)
            tape.reverse_all()
            cp.testing.assert_array_equal(a, original)
        finally:
            tape.close()

    def test_zero_owner_double(self):
        self.check_exchange("float64")

    def test_zero_owner_single(self):
        self.check_exchange("float32")


if __name__ == "__main__":
    unittest.main()
