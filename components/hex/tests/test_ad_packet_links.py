"""Test the link protocols on the CPU. No driver, GPU or NCCL library needed; CuPy must be installed."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("cupy")  # halo_ad imports it; no card is used

from woof.hex.ad.compiled import halo_ad  # noqa: E402


class Buffer(np.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


class Stream:
    def __init__(self, ptr):
        self.ptr = ptr
        self.waited = False

    def synchronize(self):
        self.waited = True


class Plan:
    devices = [0, 0]
    peers_by_rank = [[1], [0]]

    def host_indices(self, rank, peer, name, kind, direction):
        return np.array([0, 2] if direction == "send" else [3, 4])

    dev_indices = host_indices

    def pack_field(self, rank, peer, value, name, kind, direction):
        i = self.host_indices(rank, peer, name, kind, direction)
        return np.ascontiguousarray(value[..., i]).view(Buffer)

    def zero_recv_field(self, rank, value, name, kind):
        value[..., 3:] = 0

    def scatter_add_owner_field(self, rank, peer, target, pkt, name, kind):
        target[..., [0, 2]] += pkt

    def unpack_overwrite_field(self, rank, peer, target, pkt, name, kind, direction):
        assert direction == "recv"
        target[..., 3:] = pkt


class Echo:
    """Echo bytes to exercise the send and receive contracts on one rank."""

    def group_start(self):
        pass

    def send(self, ptr, count, peer, stream):
        self.src = ptr, count, stream

    def recv(self, ptr, count, peer, stream):
        self.dst = ptr, count, stream

    def group_end(self):
        src, ns, ss = self.src
        dst, nr, sr = self.dst
        assert ns == nr, (ns, nr)
        assert ss == sr == 9
        ctypes.memmove(dst, src, ns)


class Links(unittest.TestCase):
    def setUp(self):
        self.current = Stream(1)
        self.transfer = Stream(9)

        def array(fn):
            return lambda *a, **kw: fn(*a, **kw).view(Buffer)

        host = SimpleNamespace(
            cuda=SimpleNamespace(
                Device=nullcontext, get_current_stream=lambda: self.current
            ),
            ascontiguousarray=array(np.ascontiguousarray),
            asnumpy=np.asarray,
            asarray=array(np.asarray),
            empty=array(np.empty),
            zeros=array(np.zeros),
            float32=np.float32,
            float64=np.float64,
        )
        backend = patch.object(halo_ad, "cp", host)
        backend.start()
        self.addCleanup(backend.stop)
        self.link = halo_ad.NcclHaloAdjointLink(Plan(), 0, Echo(), self.transfer)
        self.x = np.arange(295, dtype="f").reshape(59, 5)

    def test_matching_bytes(self):
        g = self.link.exchange_ad(
            0, "a", [("wind", self.x.copy(), "edge", self.x.shape)]
        )[0]
        ref = self.x.copy()
        ref[:, [0, 2]] += ref[:, 3:]
        ref[:, 3:] = 0
        np.testing.assert_array_equal(g, ref)

    def test_transfer_stream_waits(self):
        self.link.exchange_ad(0, "a", [("x", self.x.astype("d"), "cell", self.x.shape)])
        self.assertTrue(self.current.waited)
        self.assertTrue(self.transfer.waited)

    def test_nccl_tangent(self):
        for dtype in (np.float32, np.float64):
            y = self.link.exchange_tl(
                0, "t", [("x", self.x.astype(dtype), "cell", self.x.shape, dtype)]
            )[0]
            np.testing.assert_array_equal(y[:, 3:], self.x[:, [0, 2]])

    def process(self, tangent):
        with tempfile.TemporaryDirectory() as folder:

            def worker(rank):
                link = halo_ad.ProcessHaloAdjointLink(Plan(), rank, folder)
                field = ("x", self.x.copy() if rank else None, "cell", self.x.shape)
                if tangent:
                    return link.exchange_tl(rank, "t", [(*field, np.float32)])[0]
                return link.exchange_ad(rank, "a", [field])[0]

            with ThreadPoolExecutor(2) as workers:
                a, b = workers.map(worker, (0, 1))
        self.assertEqual(a.dtype, np.float32)
        if tangent:
            np.testing.assert_array_equal(a[:, 3:], self.x[:, [0, 2]])
        else:
            np.testing.assert_array_equal(a[:, [0, 2]], self.x[:, 3:])
        np.testing.assert_array_equal(b[:, 3:], 0)

    def test_process_tangent(self):
        self.process(True)

    def test_process_missing_seed_precision(self):
        self.process(False)
