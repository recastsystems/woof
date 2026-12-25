"""Comprehensive CPU tests for GPU-Direct P2P IPC halo transport (Track 3).

Covers all seven verification groups without requiring multi-GPU hardware:
1. Policy gating, physical GPU identity, PIX topology, IOMMU/ACS, and child visibility
2. Transactional setup (HELLO, canary, OFFER/OPEN_RESULT/DECISION, rollback order)
3. Nonblocking all-peer wire protocol over real Unix socketpairs + SCM_RIGHTS FDs
4. Asynchronous host-enqueue vs GPU-execution interleaving model on 2-slot IPC rings
5. End-to-end 4-rank mixed PIX (P2P IPC) + NODE (SHM) ProcessHaloTransport bit-exactness
6. CUDA stream-capture guard, collective shutdown ordering, abort containment, bounded drain
7. Receipts, byte conservation, legacy bypass invariance, and protected-source integrity
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
import hashlib
import os
from pathlib import Path
import random
import socket
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from woof.hex import partition_p2p_ipc_v841 as p2p_mod
from woof.hex import partition_process_transport_v841 as proc_mod
from woof.hex import process_transport as factory_mod
from woof.hex import rank_processes as rp_mod
from woof.hex import turbo_controls as tc_mod
from woof.hex.partition_samehost_transport_v841 import SameHostTransportError


# ---------------------------------------------------------------------------
# Helpers: Real Linux memfd, socketpair meshes, and async GPU IPC simulator
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _legacy_descriptor_tables(monkeypatch):
    """This file's fake RawKernel reads the descriptor-table launch (table, scatter) only.  The Track 17 static
    templates (woof hex 0.7.4, on with the halo table cache in fast mode) launch the pointer kernels instead; the
    P2P lifetimes checked here do not depend on which pack kernel runs, so these tests keep the table launch."""
    monkeypatch.setenv("WOOF_HEX_HALO_STATIC_TEMPLATE", "0")


def _memfd(name: str, size: int) -> int:
    fd = os.memfd_create(name, 0)
    os.ftruncate(fd, int(size))
    return fd


def _make_mesh_links(neighbours: dict[int, list[int]]):
    """Create real Unix socketpairs + 4 KiB flag memfds for a multi-rank graph."""
    links: dict[int, dict[int, tuple[socket.socket, int]]] = {r: {} for r in neighbours}
    pairs = sorted({(min(r, p), max(r, p)) for r, ps in neighbours.items() for p in ps})
    for lo, hi in pairs:
        s_lo, s_hi = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        fd = _memfd(f"test-flags-{lo}-{hi}", proc_mod._FLAG_PAGE)
        links[lo][hi] = (s_lo, fd)
        links[hi][lo] = (s_hi, os.dup(fd))
    return links


def _ring_tables(ranks: int = 4, owned: int = 3):
    """Build simple 2x2 or 2-rank partition tables for end-to-end byte checks."""
    if ranks == 2:
        nbr_map = {0: [1], 1: [0]}
    elif ranks == 4:
        # 2x2 torus-free grid: 0-1 (PIX), 2-3 (PIX), 0-2 (NODE), 1-3 (NODE)
        nbr_map = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
    else:
        nbr_map = {r: [p for p in range(ranks) if p != r] for r in range(ranks)}

    tables = []
    for r in range(ranks):
        peers = []
        for slot, p in enumerate(nbr_map[r]):
            peers.append(SimpleNamespace(
                peer=p,
                cell_send=np.arange(owned, dtype=np.int64),
                cell_recv=np.arange((slot + 1) * owned, (slot + 2) * owned, dtype=np.int64),
                edge_send=np.array([0, 1], dtype=np.int64),
                edge_recv=np.array([(slot + 1) * 2, (slot + 1) * 2 + 1], dtype=np.int64),
            ))
        tables.append(SimpleNamespace(
            rank=r, peers=peers,
            n_owned_cells=owned, n_local_cells=(len(nbr_map[r]) + 1) * owned,
            n_owned_edges=2, n_local_edges=(len(nbr_map[r]) + 1) * 2,
        ))
    return tables, nbr_map


class _SimulatedGpuFabric:
    """Shared multi-GPU memory + asynchronous stream/event fabric for CPU tests.

    Crucially separates host API submission from GPU stream execution:
    - ``event_record`` enqueues a completion op on the stream and bumps the event's
      submission generation.
    - ``stream_wait_event`` snapshots the event's *currently submitted* generation
      at host API call time (including empty work = 0 if never recorded yet!),
      faithfully modeling CUDA's cross-process IPC event semantics.
    """

    def __init__(self, *, async_delay_range: tuple[float, float] = (0.0, 0.0005),
                 seed: int = 42, can_access_matrix: dict[tuple[str, str], bool] | None = None,
                 corrupt_canary: bool = False) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.rng = random.Random(seed)
        self.async_delay_range = async_delay_range
        self.can_access_matrix = can_access_matrix
        self.corrupt_canary = corrupt_canary

        self.next_ptr = 0x10000000
        self.next_ev = 100
        # ptr -> bytearray (device memory blocks)
        self.mem: dict[int, bytearray] = {}
        self.mem_owner: dict[int, str] = {}
        self.freed_ptrs: set[int] = set()
        # handle_bytes -> base_ptr
        self.mem_handles: dict[bytes, int] = {}
        # imported_ptr -> (base_ptr, importer_rank, closed)
        self.imports: dict[int, list[Any]] = {}
        # ev_id -> {"submitted": int, "completed": int, "destroyed": bool, "owner": int}
        self.events: dict[int, dict[str, Any]] = {}
        self.event_handles: dict[bytes, int] = {}
        # Audit log of lifecycle calls
        self.ops_log: list[tuple[str, Any]] = []
        # Host pointers (mmap addresses / numpy arrays) live in process address space
        self.peer_enabled: set[tuple[int, int, int]] = set()  # (rank, my_dev, peer_dev)
        self.active_workers: list[threading.Thread] = []
        self._stop = False

    def alloc_mem(self, nbytes: int, owner_tag: str) -> int:
        with self.lock:
            ptr = self.next_ptr
            # Align spacing cleanly so pointer arithmetic inside [ptr, ptr+nbytes) never collides
            self.next_ptr += max(int(nbytes), 4096) + 4096
            self.mem[ptr] = bytearray(int(nbytes))
            self.mem_owner[ptr] = owner_tag
            return ptr

    def _resolve_device_slice(self, ptr: int, nbytes: int) -> tuple[bytearray, int]:
        # Supports base pointers, imported pointers, and slot offsets within an allocation.
        with self.lock:
            for imp_ptr, info in self.imports.items():
                base_ptr, _importer, closed = info
                buf = self.mem.get(base_ptr)
                if buf is not None and imp_ptr <= ptr and ptr + nbytes <= imp_ptr + len(buf):
                    if closed or base_ptr in self.freed_ptrs:
                        raise RuntimeError(f"use-after-close/free on imported ptr {hex(ptr)}")
                    return buf, ptr - imp_ptr
            for base_ptr, buf in self.mem.items():
                if base_ptr <= ptr and ptr + nbytes <= base_ptr + len(buf):
                    if base_ptr in self.freed_ptrs:
                        raise RuntimeError(f"use-after-free on device ptr {hex(ptr)}")
                    return buf, ptr - base_ptr
        raise KeyError(f"unknown device pointer {hex(ptr)} (len={nbytes})")

    def is_device_ptr(self, ptr: int) -> bool:
        with self.lock:
            for imp_ptr, info in self.imports.items():
                base_ptr, _, _ = info
                buf = self.mem.get(base_ptr)
                if buf is not None and imp_ptr <= ptr < imp_ptr + len(buf):
                    return True
            for base_ptr, buf in self.mem.items():
                if base_ptr <= ptr < base_ptr + len(buf):
                    return True
        return False

    def copy_bytes(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        if nbytes == 0:
            return
        if self.is_device_ptr(src_ptr):
            sbuf, soff = self._resolve_device_slice(src_ptr, nbytes)
            data = bytes(sbuf[soff:soff + nbytes])
        else:
            data = ctypes.string_at(src_ptr, nbytes)
        if self.is_device_ptr(dst_ptr):
            dbuf, doff = self._resolve_device_slice(dst_ptr, nbytes)
            dbuf[doff:doff + nbytes] = data
        else:
            ctypes.memmove(dst_ptr, data, nbytes)

    def create_event(self, owner_rank: int) -> int:
        with self.lock:
            ev = self.next_ev
            self.next_ev += 1
            self.events[ev] = {"submitted": 0, "completed": 0, "destroyed": False, "owner": owner_rank}
            return ev

    def submit_record(self, ev: int) -> int:
        with self.lock:
            st = self.events[ev]
            st["submitted"] += 1
            return st["submitted"]

    def complete_record(self, ev: int, target_seq: int) -> None:
        with self.cond:
            st = self.events[ev]
            if target_seq > st["completed"]:
                st["completed"] = target_seq
            self.cond.notify_all()

    def snapshot_event(self, ev: int) -> int:
        with self.lock:
            return int(self.events[ev]["submitted"])

    def wait_event_seq(self, ev: int, target_seq: int) -> None:
        if target_seq <= 0:
            return
        with self.cond:
            while self.events[ev]["completed"] < target_seq and not self._stop:
                self.cond.wait(timeout=0.05)

    def shutdown(self) -> None:
        with self.cond:
            self._stop = True
            self.cond.notify_all()


class _FakeStream:
    """Asynchronous stream backed by a FIFO worker thread for realistic GPU/host concurrency."""

    _next_id = 1

    def __init__(self, fabric: _SimulatedGpuFabric, *, stuck: bool = False) -> None:
        self.fabric = fabric
        self.ptr = _FakeStream._next_id
        _FakeStream._next_id += 1
        self._stuck = stuck
        self._q: list[Callable[[], None]] = []
        self._cond = threading.Condition()
        self._idle = True
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._q and not self._closed:
                    self._idle = True
                    self._cond.notify_all()
                    self._cond.wait(timeout=0.05)
                if self._closed and not self._q:
                    self._idle = True
                    self._cond.notify_all()
                    return
                fn = self._q.pop(0)
                self._idle = False
            if self._stuck:
                while self._stuck and not self.fabric._stop:
                    time.sleep(0.01)
            lo, hi = self.fabric.async_delay_range
            if hi > 0:
                time.sleep(self.fabric.rng.uniform(lo, hi))
            fn()

    def enqueue(self, fn: Callable[[], None]) -> None:
        with self._cond:
            self._q.append(fn)
            self._idle = False
            self._cond.notify_all()

    def wait_event(self, event: "_FakeLocalEvent") -> None:
        seq = self.fabric.snapshot_event(event._ev)
        self.enqueue(lambda e=event._ev, s=seq: self.fabric.wait_event_seq(e, s))

    def synchronize(self) -> None:
        with self._cond:
            while (self._q or not self._idle) and not self.fabric._stop:
                self._cond.wait(timeout=0.05)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeLocalEvent:
    def __init__(self, fabric: _SimulatedGpuFabric, disable_timing: bool = True) -> None:
        self.fabric = fabric
        self._ev = fabric.create_event(-1)
        self._target = 0

    def record(self, stream: _FakeStream) -> None:
        seq = self.fabric.submit_record(self._ev)
        self._target = seq
        stream.enqueue(lambda e=self._ev, s=seq: self.fabric.complete_record(e, s))

    @property
    def done(self) -> bool:
        with self.fabric.lock:
            return self.fabric.events[self._ev]["completed"] >= self._target

    def synchronize(self) -> None:
        self.fabric.wait_event_seq(self._ev, self._target)


class _FakeDevData:
    def __init__(self, ptr: int) -> None:
        self.ptr = int(ptr)


class _FakeDevArray:
    """Minimal CuPy-compatible ndarray stored inside ``_SimulatedGpuFabric``."""

    def __init__(self, fabric: _SimulatedGpuFabric, shape, dtype, *, ptr: int | None = None,
                 strides=None, base_ptr: int | None = None, offset: int = 0) -> None:
        self.fabric = fabric
        self.device = SimpleNamespace(id=0)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.itemsize = int(self.dtype.itemsize)
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.nbytes = self.size * self.itemsize
        if strides is None:
            st = []
            acc = self.itemsize
            for d in reversed(self.shape):
                st.append(acc)
                acc *= d
            self.strides = tuple(reversed(st))
        else:
            self.strides = tuple(int(s) for s in strides)
        if ptr is None:
            self._base_ptr = fabric.alloc_mem(max(self.nbytes, 1), "array")
            self.data = _FakeDevData(self._base_ptr)
        else:
            self._base_ptr = base_ptr if base_ptr is not None else ptr
            self.data = _FakeDevData(ptr + offset)
        self._offset = offset

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def to_numpy(self) -> np.ndarray:
        buf, _ = self.fabric._resolve_device_slice(self._base_ptr, 1)
        raw = bytes(buf)
        arr = np.ndarray(self.shape, dtype=self.dtype, buffer=raw,
                         offset=self.data.ptr - self._base_ptr, strides=self.strides)
        return arr.copy()

    def write_numpy(self, host: np.ndarray) -> None:
        arr = np.ascontiguousarray(host, dtype=self.dtype)
        buf, off = self.fabric._resolve_device_slice(self.data.ptr, arr.nbytes)
        buf[off:off + arr.nbytes] = arr.tobytes()

    def __getitem__(self, key):
        # Support trailing slice views like arr[..., ::-2] or arr[..., :extent]
        base = self.to_numpy()
        # Use numpy stride arithmetic to preserve exact view pointer + strides
        buf, _ = self.fabric._resolve_device_slice(self._base_ptr, 1)
        np_view = np.ndarray(self.shape, dtype=self.dtype, buffer=buf,
                             offset=self.data.ptr - self._base_ptr, strides=self.strides)[key]
        byte_off = np_view.ctypes.data - ctypes.addressof((ctypes.c_char * len(buf)).from_buffer(buf))
        return _FakeDevArray(self.fabric, np_view.shape, np_view.dtype,
                             ptr=self._base_ptr, base_ptr=self._base_ptr,
                             strides=np_view.strides, offset=int(byte_off))


class _FakeXp:
    """Fake CuPy namespace executing pack/unpack & async copies on _SimulatedGpuFabric."""

    def __init__(self, fabric: _SimulatedGpuFabric, *, compute_stream: _FakeStream | None = None) -> None:
        self.fabric = fabric
        self.ndarray = _FakeDevArray
        self.int64 = np.int64
        self.uint8 = np.uint8
        self.float32 = np.float32
        self.float64 = np.float64
        self._compute_stream = _FakeStream(fabric) if compute_stream is None else compute_stream
        self._streams_by_ptr: dict[int, _FakeStream] = {self._compute_stream.ptr: self._compute_stream}

        xp_self = self

        class _Runtime:
            is_hip = False
            memcpyDeviceToHost = 1
            memcpyHostToDevice = 2
            memcpyDeviceToDevice = 3
            ipcMemLazyEnablePeerAccess = 1

            @staticmethod
            def hostRegister(addr, size, flags):
                return None

            @staticmethod
            def hostUnregister(addr):
                return None

            @staticmethod
            def memcpyAsync(dst, src, size, kind, stream_ptr):
                st = xp_self._streams_by_ptr[int(stream_ptr)]
                st.enqueue(lambda d=int(dst), s=int(src), n=int(size): fabric.copy_bytes(d, s, n))

        class _FakeDeviceCtx:
            def __init__(self, dev=0):
                self.id = int(dev)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _Cuda:
            runtime = _Runtime

            @staticmethod
            def Device(dev=0):
                return _FakeDeviceCtx(dev)

            @staticmethod
            def Stream(non_blocking=True):
                st = _FakeStream(fabric)
                xp_self._streams_by_ptr[st.ptr] = st
                return st

            @staticmethod
            def Event(disable_timing=False):
                return _FakeLocalEvent(fabric, disable_timing=disable_timing)

            @staticmethod
            def get_current_stream():
                return xp_self._compute_stream

            @staticmethod
            def get_elapsed_time(a, b):
                return 0.1

        self.cuda = _Cuda

    def empty(self, shape, dtype=np.uint8):
        if isinstance(shape, int):
            shape = (shape,)
        return _FakeDevArray(self.fabric, shape, dtype)

    def asarray(self, arr, dtype=None):
        host = np.asarray(arr, dtype=dtype)
        dev = _FakeDevArray(self.fabric, host.shape, host.dtype)
        dev.write_numpy(host)
        return dev

    def RawKernel(self, source: str, name: str):
        fabric = self.fabric
        xp_self = self

        class _Kernel:
            def compile(self):
                return None

            def __call__(self, grid, block, args, stream=None):
                st = xp_self._compute_stream if stream is None else stream
                table_arr, scatter = args
                table = table_arr.to_numpy().copy().reshape(-1, 9)
                n_rows = int(grid[1]) if len(grid) > 1 else len(table)
                is_scatter = int(scatter)

                def _exec():
                    for row_i in range(n_rows):
                        t = table[row_i]
                        live_ptr = int(t[0])
                        pkt_ptr = int(t[1])
                        idx_ptr = int(t[2])
                        rows = int(t[3])
                        count = int(t[4])
                        itemsize = int(t[5])
                        ndim = int(t[6])
                        dims_ptr = int(t[7])
                        # Read indices (count x int64) and dims (2*ndim x int64) from simulated device fabric
                        ibuf, ioff = fabric._resolve_device_slice(idx_ptr, count * 8)
                        indices = np.frombuffer(ibuf, dtype=np.int64, count=count, offset=ioff)
                        dbuf, doff = fabric._resolve_device_slice(dims_ptr, 2 * ndim * 8)
                        dims = np.frombuffer(dbuf, dtype=np.int64, count=2 * ndim, offset=doff)
                        pkt_pos = 0
                        for r in range(rows):
                            rem = r
                            base_off = 0
                            for dim in range(ndim - 2, -1, -1):
                                coord = rem % int(dims[2 * dim])
                                rem //= int(dims[2 * dim])
                                base_off += coord * int(dims[2 * dim + 1])
                            col_stride = int(dims[2 * ndim - 1])
                            for c in range(count):
                                live_addr = live_ptr + base_off + int(indices[c]) * col_stride
                                pkt_addr = pkt_ptr + pkt_pos
                                if is_scatter:
                                    fabric.copy_bytes(live_addr, pkt_addr, itemsize)
                                else:
                                    fabric.copy_bytes(pkt_addr, live_addr, itemsize)
                                pkt_pos += itemsize

                st.enqueue(_exec)

        return _Kernel()


class _FakeDriver:
    """Fake cuStreamWriteValue32 / cuStreamWaitValue32 operating on real mmap flag pages."""

    def __init__(self, xp: _FakeXp) -> None:
        self.xp = xp
        self.hip = False

    def mapped(self, address: int) -> int:
        return int(address)

    def wait_geq(self, stream: _FakeStream, address: int, value: int) -> None:
        def _wait():
            val = int(value)
            while not self.xp.fabric._stop:
                cur = ctypes.c_uint32.from_address(int(address)).value
                if ctypes.c_int32(cur - val).value >= 0:
                    return
                time.sleep(0.0001)

        stream.enqueue(_wait)

    def write_value(self, stream: _FakeStream, address: int, value: int) -> None:
        def _write():
            ctypes.c_uint32.from_address(int(address)).value = int(value) & 0xFFFFFFFF

        stream.enqueue(_write)


class _FakeIpcAdapter(p2p_mod.CudaIpcAdapter):
    """Fake CUDA IPC adapter wired into _SimulatedGpuFabric with programmable fault injection."""

    def __init__(
        self,
        fabric: _SimulatedGpuFabric,
        rank: int,
        visible_uuids: list[str],
        *,
        already_enabled_peers: set[int] | None = None,
        fail_on: dict[str, Exception] | None = None,
        capturing: bool = False,
    ) -> None:
        self.fabric = fabric
        self.rank = int(rank)
        self.device = 0
        self.visible_uuids = [p2p_mod.canonical_gpu_uuid(u) for u in visible_uuids]
        self.already_enabled_peers = set(already_enabled_peers or ())
        self.fail_on = dict(fail_on or {})
        self.capturing = capturing
        self.opened_mem: list[int] = []
        self.closed_mem: list[int] = []
        self.freed_raw: list[int] = []
        self.disabled_peers: list[tuple[int, int]] = []
        self.call_counts: dict[str, int] = {}

    def _hit(self, name: str) -> None:
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        err = self.fail_on.get(name)
        if err is not None:
            raise err

    def get_device_count(self) -> int:
        return len(self.visible_uuids)

    def get_device_uuid(self, dev: int) -> str:
        return self.visible_uuids[int(dev)]

    def can_access_peer(self, dev_a: int, dev_b: int) -> bool:
        self._hit("can_access_peer")
        if int(dev_a) == int(dev_b):
            return False
        ua, ub = self.visible_uuids[int(dev_a)], self.visible_uuids[int(dev_b)]
        if ua == ub:
            return False
        if self.fabric.can_access_matrix is not None:
            return bool(self.fabric.can_access_matrix.get((ua, ub), False))
        return True

    def enable_peer_access(self, my_dev: int, peer_dev: int) -> bool:
        self._hit("enable_peer_access")
        if int(peer_dev) in self.already_enabled_peers:
            return False
        with self.fabric.lock:
            self.fabric.peer_enabled.add((self.rank, int(my_dev), int(peer_dev)))
            self.fabric.ops_log.append(("enable_peer", (self.rank, int(my_dev), int(peer_dev))))
        return True

    def disable_peer_access(self, my_dev: int, peer_dev: int) -> None:
        self.disabled_peers.append((int(my_dev), int(peer_dev)))
        with self.fabric.lock:
            self.fabric.peer_enabled.discard((self.rank, int(my_dev), int(peer_dev)))
            self.fabric.ops_log.append(("disable_peer", (self.rank, int(my_dev), int(peer_dev))))

    def malloc_raw(self, nbytes: int) -> int:
        self._hit("malloc_raw")
        ptr = self.fabric.alloc_mem(int(nbytes), f"ipc-r{self.rank}")
        with self.fabric.lock:
            self.fabric.ops_log.append(("malloc_raw", (self.rank, ptr, int(nbytes))))
        return ptr

    def free_raw(self, ptr: int) -> None:
        self._hit("free_raw")
        self.freed_raw.append(int(ptr))
        with self.fabric.lock:
            # Verify no live unclosed import still points at this export!
            for imp_ptr, info in self.fabric.imports.items():
                if info[0] == int(ptr) and not info[2]:
                    raise AssertionError(
                        f"UB DETECTED: rank {self.rank} freed exported base {hex(ptr)} while "
                        f"importer rank {info[1]} still had open handle {hex(imp_ptr)}!"
                    )
            self.fabric.freed_ptrs.add(int(ptr))
            self.fabric.ops_log.append(("free_raw", (self.rank, int(ptr))))

    def ipc_get_mem_handle(self, ptr: int) -> bytes:
        self._hit("ipc_get_mem_handle")
        with self.fabric.lock:
            assert int(ptr) in self.fabric.mem, "ipcGetMemHandle requires base raw cudaMalloc pointer!"
            h = hashlib.blake2b(f"mem:{ptr}".encode(), digest_size=64).digest()
            self.fabric.mem_handles[h] = int(ptr)
            return h

    def ipc_open_mem_handle(self, handle: bytes) -> int:
        self._hit("ipc_open_mem_handle")
        with self.fabric.lock:
            base = self.fabric.mem_handles[bytes(handle)]
            imp_ptr = self.fabric.next_ptr
            self.fabric.next_ptr += len(self.fabric.mem[base]) + 4096
            self.fabric.imports[imp_ptr] = [base, self.rank, False]
            self.opened_mem.append(imp_ptr)
            self.fabric.ops_log.append(("ipc_open_mem", (self.rank, imp_ptr, base)))
            return imp_ptr

    def ipc_close_mem_handle(self, ptr: int) -> None:
        self._hit("ipc_close_mem_handle")
        with self.fabric.lock:
            info = self.fabric.imports[int(ptr)]
            assert not info[2], f"double ipcCloseMemHandle on {hex(ptr)}"
            info[2] = True
            self.closed_mem.append(int(ptr))
            self.fabric.ops_log.append(("ipc_close_mem", (self.rank, int(ptr), info[0])))

    def create_ipc_event(self) -> int:
        self._hit("create_ipc_event")
        return self.fabric.create_event(self.rank)

    def destroy_event(self, event: int) -> None:
        with self.fabric.lock:
            if int(event) in self.fabric.events:
                self.fabric.events[int(event)]["destroyed"] = True

    def ipc_get_event_handle(self, event: int) -> bytes:
        self._hit("ipc_get_event_handle")
        with self.fabric.lock:
            h = hashlib.blake2b(f"ev:{event}".encode(), digest_size=64).digest()
            self.fabric.event_handles[h] = int(event)
            return h

    def ipc_open_event_handle(self, handle: bytes) -> int:
        self._hit("ipc_open_event_handle")
        with self.fabric.lock:
            return int(self.fabric.event_handles[bytes(handle)])

    def event_record(self, event: int, stream: _FakeStream) -> None:
        seq = self.fabric.submit_record(int(event))
        stream.enqueue(lambda e=int(event), s=seq: self.fabric.complete_record(e, s))

    def stream_wait_event(self, stream: _FakeStream, event: int) -> None:
        seq = self.fabric.snapshot_event(int(event))
        stream.enqueue(lambda e=int(event), s=seq: self.fabric.wait_event_seq(e, s))

    def memcpy_d2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream: _FakeStream) -> None:
        def _do():
            self.fabric.copy_bytes(int(dst_ptr), int(src_ptr), int(nbytes))
            if self.fabric.corrupt_canary and int(nbytes) == p2p_mod.P2P_CANARY_BYTES:
                dbuf, doff = self.fabric._resolve_device_slice(int(dst_ptr), int(nbytes))
                dbuf[doff] ^= 0xFF

        stream.enqueue(_do)

    def memcpy_h2d_async(self, dst_ptr: int, data: bytes, stream: _FakeStream) -> bytes:
        payload = bytes(data)

        def _do():
            dbuf, doff = self.fabric._resolve_device_slice(int(dst_ptr), len(payload))
            dbuf[doff:doff + len(payload)] = payload

        stream.enqueue(_do)
        return payload

    def drain_stream_bounded(self, stream: _FakeStream, deadline: float, label: str = "P2P stream") -> None:
        ev = _FakeLocalEvent(self.fabric, disable_timing=True)
        ev.record(stream)
        while not ev.done:
            rem = float(deadline) - time.monotonic()
            if rem <= 0.0:
                raise SameHostTransportError(f"timed out draining {label}")
            time.sleep(min(0.005, rem))

    def memcpy_h2d_sync(self, dst_ptr: int, data: bytes) -> None:
        dbuf, doff = self.fabric._resolve_device_slice(int(dst_ptr), len(data))
        dbuf[doff:doff + len(data)] = data

    def memcpy_d2h_sync(self, src_ptr: int, nbytes: int) -> bytes:
        sbuf, soff = self.fabric._resolve_device_slice(int(src_ptr), int(nbytes))
        return bytes(sbuf[soff:soff + int(nbytes)])

    def is_stream_capturing(self, stream: Any) -> bool:
        return bool(self.capturing)


# ===========================================================================
# 1. Policy gating, physical identity, PIX topology, IOMMU/ACS, visibility
# ===========================================================================

def test_policy_and_physical_routes(monkeypatch, tmp_path):
    from woof.hex import numerics
    # Strict mode refuses GPUWM_FWD_SPEED=1
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_P2P_HALO", "1")
    with pytest.raises(ValueError, match="strict"):
        tc_mod.p2p_halo_enabled()

    # Fast mode: master OFF beats halo ON; unset defaults OFF; invalid value rejected under master ON.
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    monkeypatch.setenv("WOOF_HEX_P2P_HALO", "1")
    assert tc_mod.p2p_halo_enabled() is False

    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
    monkeypatch.setenv("WOOF_HEX_P2P_HALO", "1")
    assert tc_mod.p2p_halo_enabled() is False

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.delenv("WOOF_HEX_P2P_HALO", raising=False)
    assert tc_mod.p2p_halo_enabled() is False

    monkeypatch.setenv("WOOF_HEX_P2P_HALO", "0")
    assert tc_mod.p2p_halo_enabled() is False

    monkeypatch.setenv("WOOF_HEX_P2P_HALO", "1")
    assert tc_mod.p2p_halo_enabled() is True

    for bad in ("yes", "true", "2", "auto"):
        monkeypatch.setenv("WOOF_HEX_P2P_HALO", bad)
        with pytest.raises(ValueError, match="WOOF_HEX_P2P_HALO must be 0 or 1"):
            tc_mod.p2p_halo_enabled()

    # Reordered CUDA_VISIBLE_DEVICES: child ordinal 0 MUST stay own card!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,4,2,5")
    assert rp_mod.child_visible_devices(1) == "4"
    assert rp_mod.child_visible_devices_with_peers(1, [0, 2, 1]) == "4,7,2"

    # Mixed 4-rank PIX (0-1, 2-3 PIX; 0-2, 1-3 NODE) launch plan
    uuids = {0: "GPU-00000000-0000-0000-0000-000000000000",
             1: "GPU-11111111-1111-1111-1111-111111111111",
             2: "GPU-22222222-2222-2222-2222-222222222222",
             3: "GPU-33333333-3333-3333-3333-333333333333"}
    bdfs = {0: "0000:10:00.0", 1: "0000:11:00.0", 2: "0000:80:00.0", 3: "0000:81:00.0"}
    topo = {
        (0, 1): p2p_mod.NVML_TOPOLOGY_SINGLE, (1, 0): p2p_mod.NVML_TOPOLOGY_SINGLE,
        (2, 3): p2p_mod.NVML_TOPOLOGY_SINGLE, (3, 2): p2p_mod.NVML_TOPOLOGY_SINGLE,
        (0, 2): 40, (2, 0): 40,  # NODE
        (1, 3): 50, (3, 1): 50,  # SYS
    }
    nbrs = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
    plan = p2p_mod.build_p2p_launch_plan(
        [0, 1, 2, 3], nbrs,
        nvml_probe=lambda cards: {"uuids": uuids, "bdfs": bdfs, "topology": topo},
        platform_probe=lambda a, b: (True, "iommu-identity"),
    )
    assert plan["admitted_pairs"] == [(0, 1), (2, 3)]
    assert plan["peer_visibility"] == {0: [1], 1: [0], 2: [3], 3: [2]}
    assert plan["rank_configs"][0]["pix_peers"] == [1]
    assert plan["rank_configs"][2]["pix_peers"] == [3]
    assert "topology-not-pix:NODE" in plan["summary"]["pair_reasons"]["0-2"]
    assert "topology-not-pix:SYS" in plan["summary"]["pair_reasons"]["1-3"]

    # Same physical GPU rejected
    same_plan = p2p_mod.build_p2p_launch_plan(
        [0, 0], {0: [1], 1: [0]},
        nvml_probe=lambda cards: {"uuids": {0: uuids[0]}, "bdfs": {0: bdfs[0]}, "topology": {}},
        platform_probe=lambda a, b: (True, "iommu-off"),
    )
    assert same_plan["admitted_pairs"] == []
    assert same_plan["summary"]["pair_reasons"]["0-1"] == "same-physical-gpu"

    # Unknown topology rejected
    unk_plan = p2p_mod.build_p2p_launch_plan(
        [0, 1], {0: [1], 1: [0]},
        nvml_probe=lambda cards: {"uuids": {0: uuids[0], 1: uuids[1]}, "bdfs": {0: bdfs[0], 1: bdfs[1]}, "topology": {}},
        platform_probe=lambda a, b: (True, "iommu-off"),
    )
    assert unk_plan["admitted_pairs"] == []
    assert unk_plan["summary"]["pair_reasons"]["0-1"] == "topology-unknown"

    # IOMMU + PCIe ACS sysfs platform check:
    # Build synthetic PCI switch hierarchy: switch bridge 0000:08:00.0 -> downstream ports 0000:09:00.0 / 0000:09:01.0 -> GPUs
    pci_root = tmp_path / "bus" / "pci" / "devices"
    sw = tmp_path / "devices" / "pci0000:00" / "0000:08:00.0"
    dp0 = sw / "0000:09:00.0"
    dp1 = sw / "0000:09:01.0"
    g0 = dp0 / "0000:10:00.0"
    g1 = dp1 / "0000:11:00.0"
    for d in (pci_root, g0, g1):
        d.mkdir(parents=True)
    os.symlink(g0, pci_root / "0000:10:00.0")
    os.symlink(g1, pci_root / "0000:11:00.0")

    # Helper to craft 0x120-byte PCIe config space with ACS cap at 0x100
    def _pci_cfg_with_acs(acs_ctrl: int) -> bytes:
        buf = bytearray(0x120)
        struct.pack_into("<I", buf, 0x100, p2p_mod._PCI_EXT_CAP_ACS)  # cap_id=0x000D, next=0
        struct.pack_into("<H", buf, 0x106, acs_ctrl)
        return bytes(buf)

    # Without bridge config space -> ACS unverified -> REJECT (fail closed!)
    ok, note = p2p_mod.check_host_p2p_platform("0000:10:00.0", "0000:11:00.0", sysfs=tmp_path)
    assert not ok and "platform-acs-unverified" in note

    # With ACS disabled (ctrl=0) on downstream ports and IOMMU off -> OK!
    (dp0 / "config").write_bytes(_pci_cfg_with_acs(0x0000))
    (dp1 / "config").write_bytes(_pci_cfg_with_acs(0x0000))
    ok, note = p2p_mod.check_host_p2p_platform("0000:10:00.0", "0000:11:00.0", sysfs=tmp_path)
    assert ok and "iommu-off" in note and "acs-off" in note

    # With ACS Request Redirect enabled on one downstream port -> REJECT!
    (dp1 / "config").write_bytes(_pci_cfg_with_acs(0x0004))
    ok, note = p2p_mod.check_host_p2p_platform("0000:10:00.0", "0000:11:00.0", sysfs=tmp_path)
    assert not ok and "platform-acs-redirect" in note
    (dp1 / "config").write_bytes(_pci_cfg_with_acs(0x0000))

    # IOMMU identity -> OK; IOMMU DMA-FQ -> REJECT
    (g0 / "iommu_group").mkdir()
    (g0 / "iommu_group" / "type").write_text("identity\n")
    assert p2p_mod.check_host_p2p_platform("0000:10:00.0", "0000:11:00.0", sysfs=tmp_path)[0] is True

    (g1 / "iommu_group").mkdir()
    (g1 / "iommu_group" / "type").write_text("DMA-FQ\n")
    ok, note = p2p_mod.check_host_p2p_platform("0000:10:00.0", "0000:11:00.0", sysfs=tmp_path)
    assert not ok and "iommu-dma-active" in note


# ===========================================================================
# 2. Transactional setup, rollback ordering, borrowed enables, canary failure
# ===========================================================================

def test_setup_transaction():
    u0 = "gpu-00000000-0000-0000-0000-000000000000"
    u1 = "gpu-11111111-1111-1111-1111-111111111111"
    nonce = os.urandom(16).hex()

    def _run_pair(fail_r0=None, fail_r1=None, matrix=None, already_r0=(), corrupt_canary=False, run_schema=True):
        fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0), can_access_matrix=matrix,
                                     corrupt_canary=corrupt_canary)
        s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
                "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": True}
        cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
                "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": True}
        ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1], already_enabled_peers=set(already_r0), fail_on=fail_r0)
        ad1 = _FakeIpcAdapter(fabric, 1, [u1, u0], fail_on=fail_r1)
        m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
        m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
        st0, st1 = _FakeStream(fabric), _FakeStream(fabric)
        rs0, rs1 = _FakeStream(fabric), _FakeStream(fabric)

        def _worker(mgr, sock, stage_s, recv_s, peer):
            mgr.negotiate_hello({peer: sock}, stage_streams={peer: stage_s}, recv_stream_fn=lambda _: recv_s)
            routes = None
            if run_schema:
                routes = mgr.prepare_schema_routes(
                    {peer: sock}, "schemaA", 1, b"0123456789abcdef", {peer: 4096}, {peer: 4096}
                )
            mgr.collective_close({peer: sock}, 1, b"chain0123456789a", drain_fn=lambda _t: None)
            sock.close()
            return routes

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f0 = pool.submit(_worker, m0, s0, st0, rs0, 1)
                f1 = pool.submit(_worker, m1, s1, st1, rs1, 0)
                return fabric, ad0, ad1, m0, m1, f0.result(), f1.result()
        finally:
            fabric.shutdown()

    # Case A: Happy path with borrowed enable on rank 0 -> rank 0 MUST NOT disable borrowed peer access!
    fab, ad0, ad1, m0, m1, r0, r1 = _run_pair(already_r0={1})
    assert m0.peers[1].p2p_capable and m0.peers[1].canary_passed
    assert r0[1].mode == "p2p" and r1[0].mode == "p2p"
    assert ad0.disabled_peers == []           # borrowed enable preserved!
    assert ad1.disabled_peers == [(0, 1)]     # owned enable cleaned up!
    assert len(ad0.opened_mem) == len(ad0.closed_mem) >= 2  # canary + schema closed once each
    assert len(ad1.opened_mem) == len(ad1.closed_mem) >= 2

    # Case B: Asymmetric canAccessPeer (0->1 True, 1->0 False) -> both cleanly settle on SHM
    fab, ad0, ad1, m0, m1, r0, r1 = _run_pair(matrix={(u0, u1): True, (u1, u0): False})
    assert not m0.peers[1].p2p_capable and not m1.peers[0].p2p_capable
    assert ad0.opened_mem == [] and ad1.opened_mem == []

    # Case C: Canary detects bit corruption -> rejects pair cleanly to SHM
    fab, ad0, ad1, m0, m1, r0, r1 = _run_pair(corrupt_canary=True)
    assert not m0.peers[1].p2p_capable and not m1.peers[0].p2p_capable
    assert "canary-rejected" in m0.peers[1].reason

    # Case D: Recoverable import failure on rank 1 during OFFER -> both roll back to SHM,
    # rank 0 closes imports BEFORE rank 1 frees (verified inside _FakeIpcAdapter.free_raw!).
    fab_fail = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fab_fail, 0, [u0, u1])
    ad1 = _FakeIpcAdapter(fab_fail, 1, [u1, u0], fail_on={"ipc_open_mem_handle": RuntimeError("ipc limit")})
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: (m0.negotiate_hello({1: s0}),
                                      m0.prepare_schema_routes({1: s0}, "S", 1, b"a" * 16, {1: 4096}, {1: 4096})))
            f1 = pool.submit(lambda: (m1.negotiate_hello({0: s1}),
                                      m1.prepare_schema_routes({0: s1}, "S", 1, b"a" * 16, {0: 4096}, {0: 4096})))
            _, rt0 = f0.result()
            _, rt1 = f1.result()
        assert rt0[1].mode == "shm" and rt1[0].mode == "shm"
        assert len(ad0.opened_mem) == 1 and ad0.closed_mem == ad0.opened_mem
        assert len(ad0.freed_raw) == 1 and len(ad1.freed_raw) == 1
        # Verify close happened strictly before free in fabric ops_log!
        close_idx = next(i for i, op in enumerate(fab_fail.ops_log) if op[0] == "ipc_close_mem")
        free_r1_idx = next(i for i, op in enumerate(fab_fail.ops_log) if op[0] == "free_raw" and op[1][0] == 1)
        assert close_idx < free_r1_idx
    finally:
        s0.close()
        s1.close()
        fab_fail.shutdown()


def test_a_pair_that_falls_back_to_host_memory_says_so(monkeypatch, capsys):
    """0.7.13 with CuPy 14.3.0: P2P was asked for, its check failed on every pair, the halos went through host memory
    and the run's own output said nothing."""
    from woof.hex import turbo_controls
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    u0, u1 = "gpu-00000000-0000-0000-0000-000000000000", "gpu-11111111-1111-1111-1111-111111111111"

    def lines(pix=True, canary=True, fail=None):
        monkeypatch.setattr(turbo_controls, "_NOT_TAKEN", {})
        fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
        socks = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        nonce = os.urandom(16).hex()

        def rank(me, peer, uuids):
            cfg = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": me, "own_uuid": uuids[0],
                   "peer_uuids": {peer: uuids[1]}, "pix_peers": [peer] if pix else [],
                   "peer_reasons": {} if pix else {peer: "topology-not-pix:NODE"}, "run_canary": canary}
            adapter = _FakeIpcAdapter(fabric, me, list(uuids), fail_on=fail)
            manager = p2p_mod.P2PManager(rank=me, device=0, neighbours=[peer], p2p_config=cfg, adapter=adapter,
                                         memfd_factory=_memfd)
            stage, receive = _FakeStream(fabric), _FakeStream(fabric)
            manager.negotiate_hello({peer: socks[me]}, stage_streams={peer: stage}, recv_stream_fn=lambda _: receive)
            for schema in ("A", "B"):
                manager.prepare_schema_routes({peer: socks[me]}, schema, 1, b"a" * 16, {peer: 4096}, {peer: 4096})
            manager.collective_close({peer: socks[me]}, 1, b"c" * 16, drain_fn=lambda _t: None)

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for job in [pool.submit(rank, 0, 1, (u0, u1)), pool.submit(rank, 1, 0, (u1, u0))]:
                    job.result()
        finally:
            for sock in socks:
                sock.close()
            fabric.shutdown()
        return capsys.readouterr().err.splitlines()

    assert lines() == []
    broken = {"ipc_open_mem_handle": OverflowError("value too large to convert to char")}
    for case, why in ((dict(fail=broken), "value too large to convert to char"),
                      (dict(fail=broken, canary=False), "value too large to convert to char"),
                      (dict(pix=False), "topology-not-pix:NODE")):
        said = lines(**case)
        assert len(said) == 1, said
        assert said[0].startswith("fast mode: card-to-card halos between ranks 0 and 1 (WOOF_HEX_P2P_HALO=1) not taken: ")
        assert why in said[0] and said[0].endswith("; these halos go through host memory"), said


def test_the_switch_says_when_nccl_carries_the_halos(monkeypatch, capsys):
    from woof.hex import numerics, turbo_controls
    monkeypatch.setattr(numerics, "_mode", "fast")       # the suite itself runs strict
    monkeypatch.setattr(turbo_controls, "_NOT_TAKEN", {})
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.delenv("WOOF_HEX_P2P_HALO", raising=False)
    turbo_controls.p2p_halo_passed_over("NCCL")
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("WOOF_HEX_P2P_HALO", "1")
    turbo_controls.p2p_halo_passed_over("NCCL")
    assert "not taken: the halos go through NCCL" in capsys.readouterr().err


# ===========================================================================
# 3. Nonblocking all-peer wire protocol over real Unix socketpairs + SCM_RIGHTS
# ===========================================================================

def test_wire_protocol():
    nonce = os.urandom(16)
    ch = p2p_mod.P2PWireChannel(nonce)

    # 4-rank concurrent exchange with tiny socket buffers + FD passing + large payload
    nbrs = {0: [1, 2, 3], 1: [0, 2, 3], 2: [0, 1, 3], 3: [0, 1, 2]}
    links = _make_mesh_links(nbrs)
    socks = {r: {p: s for p, (s, _f) in peers.items()} for r, peers in links.items()}
    for r_socks in socks.values():
        for s in r_socks.values():
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    blob = "x" * 12000

    def _run_rank(r):
        out = {}
        owned_fds = []
        for p in reversed(nbrs[r]):  # permuted neighbor order
            fd = _memfd(f"wire-{r}-{p}", 4096) if r < p else None
            if fd is not None:
                os.pwrite(fd, f"from-{r}-to-{p}".encode(), 0)
                owned_fds.append(fd)
            out[p] = (p2p_mod.MSG_OFFER, {"from": r, "to": p, "blob": blob}, fd)
        try:
            res = ch.exchange_frames(socks[r], out, timeout=10.0)
        finally:
            for fd in owned_fds:
                os.close(fd)
        for p, (mt, body, rfd) in res.items():
            assert mt == p2p_mod.MSG_OFFER
            assert body["from"] == p and body["to"] == r and body["blob"] == blob
            if p < r:
                assert rfd is not None
                assert os.pread(rfd, 16, 0).startswith(f"from-{p}-to-{r}".encode())
                os.close(rfd)
            else:
                assert rfd is None
        return True

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(_run_rank, range(4)))
    finally:
        for peers in links.values():
            for s, fd in peers.values():
                s.close()
                os.close(fd)

    # Wrong nonce rejected cleanly
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch_bad = p2p_mod.P2PWireChannel(os.urandom(16))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(ch.exchange_frames, {1: a}, {1: (p2p_mod.MSG_HELLO, {"ok": 1}, None)}, timeout=5.0)
            fb = pool.submit(ch_bad.exchange_frames, {0: b}, {0: (p2p_mod.MSG_HELLO, {"ok": 1}, None)}, timeout=5.0)
            with pytest.raises(SameHostTransportError, match="nonce mismatch"):
                fa.result()
            with pytest.raises(SameHostTransportError, match="nonce mismatch"):
                fb.result()
    finally:
        a.close()
        b.close()

    # EOF disconnect fails boundedly
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    b.close()
    try:
        with pytest.raises(SameHostTransportError):
            ch.exchange_frames({1: a}, {1: (p2p_mod.MSG_HELLO, {"ok": 1}, None)}, timeout=2.0)
    finally:
        a.close()


# ===========================================================================
# 4. Async host-enqueue vs GPU-execution interleaving model on 2-slot ring
# ===========================================================================

def test_event_interleavings():
    """Verify 2-slot pull protocol with generation-announced IPC events under async GPU scheduling,
    and prove that dropping either the ready notice or the consumed wait triggers a caught race.
    """
    def _run_protocol(*, skip_ready_notice: bool = False, skip_consumed_wait: bool = False, rounds: int = 12):
        fabric = _SimulatedGpuFabric(async_delay_range=(0.0002, 0.0015), seed=1337)
        fd = _memfd("interleave-ctrl", 4096)
        ctrl_a = p2p_mod.SharedSlotControl(fd, owner_fd=False)
        ctrl_b = p2p_mod.SharedSlotControl(os.dup(fd), owner_fd=True)
        os.close(fd)
        ad_a = _FakeIpcAdapter(fabric, 0, ["gpu-0", "gpu-1"])
        ad_b = _FakeIpcAdapter(fabric, 1, ["gpu-1", "gpu-0"])
        stride = 256
        base_a = ad_a.malloc_raw(p2p_mod.round_up_2mib(2 * stride))
        imp_b = ad_b.ipc_open_mem_handle(ad_a.ipc_get_mem_handle(base_a))
        ready_a = [ad_a.create_ipc_event(), ad_a.create_ipc_event()]
        ready_b = [ad_b.ipc_open_event_handle(ad_a.ipc_get_event_handle(e)) for e in ready_a]
        cons_b = [ad_b.create_ipc_event(), ad_b.create_ipc_event()]
        cons_a = [ad_a.ipc_open_event_handle(ad_b.ipc_get_event_handle(e)) for e in cons_b]
        stage = _FakeStream(fabric)
        recv = _FakeStream(fabric)
        src_buf = fabric.alloc_mem(stride, "src")
        dst_buf = fabric.alloc_mem(stride, "dst")
        ready_offs = p2p_mod._DIR_OFFSETS[0]["ready"]
        cons_offs = p2p_mod._DIR_OFFSETS[0]["consumed"]
        slot_gen = [0, 0]
        # Alternating global generation numbers (simulating interleaved schemas / empty rounds)
        gens = [g * 3 + 1 for g in range(rounds)]
        mismatches: list[tuple[int, bytes, bytes]] = []
        # Without the ready notice the sender writes only after the receiver's first read has run, so the stale read is
        # shown on every run. A 10 ms sleep stood here and missed under a loaded host (0.7.10 fold, HX4).
        first_read = threading.Event()

        def sender():
            if skip_ready_notice:
                assert first_read.wait(10.0)
            for k, g in enumerate(gens):
                s = k & 1
                if slot_gen[s]:
                    ctrl_a.wait_for_generation(cons_offs[s], slot_gen[s], timeout=10.0)
                    if not skip_consumed_wait:
                        ad_a.stream_wait_event(stage, cons_a[s])
                payload = struct.pack("!Q", g) * (stride // 8)
                # Write into src_buf on stage stream then copy into slot s
                stage.enqueue(lambda p=payload: fabric.mem[src_buf].__setitem__(slice(0, stride), p))
                ad_a.memcpy_d2d_async(base_a + s * stride, src_buf, stride, stage)
                ad_a.event_record(ready_a[s], stage)
                if not skip_ready_notice:
                    ctrl_a.store_release(ready_offs[s], g)
                slot_gen[s] = g
                if k % 3 == 0:
                    time.sleep(0.0005)
            stage.synchronize()

        def receiver():
            for k, g in enumerate(gens):
                s = k & 1
                if not skip_ready_notice:
                    ctrl_b.wait_for_generation(ready_offs[s], g, timeout=10.0)
                ad_b.stream_wait_event(recv, ready_b[s])
                if skip_consumed_wait and k == 0:
                    # Slow down consumer GPU pull on round 0 BEFORE copying from slot 0 so sender
                    # wraps slot 0 early when GPU consumed wait is omitted.
                    recv.enqueue(lambda: time.sleep(0.03))
                ad_b.memcpy_d2d_async(dst_buf, imp_b + s * stride, stride, recv)
                expected = struct.pack("!Q", g) * (stride // 8)

                def _check(exp=expected, gen=g):
                    got = bytes(fabric.mem[dst_buf][:stride])
                    if got != exp:
                        mismatches.append((gen, got[:16], exp[:16]))
                    first_read.set()

                recv.enqueue(_check)
                ad_b.event_record(cons_b[s], recv)
                ctrl_b.store_release(cons_offs[s], g)
            recv.synchronize()

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(sender)
                fb = pool.submit(receiver)
                fa.result()
                fb.result()
            return mismatches
        finally:
            ad_b.ipc_close_mem_handle(imp_b)
            ad_a.free_raw(base_a)
            ctrl_a.close()
            ctrl_b.close()
            fabric.shutdown()

    # Correct protocol: ZERO stale reads or premature overwrites across 12 rounds
    assert _run_protocol(rounds=12) == []
    # Removing ready notice produces a stale read on round 0 (binding wait to empty event!)
    assert len(_run_protocol(skip_ready_notice=True, rounds=2)) > 0
    # Removing consumed wait produces a premature overwrite on slot reuse!
    assert len(_run_protocol(skip_consumed_wait=True, rounds=6)) > 0


# ===========================================================================
# 5. End-to-end 4-rank mixed PIX (P2P IPC) + NODE (SHM) ProcessHaloTransport
# ===========================================================================

def _build_4rank_fields(xp_by_rank, tables, seed_offset=0, *, alt_schema: bool = False):
    fields = {}
    storage = {}
    for r, t in enumerate(tables):
        w = t.n_local_cells
        # Non-contiguous strided float32 with NaN payloads & signed zero + garbage extra column
        bits = np.resize(np.array([0, 0x80000000, 0x7FC01234, 0xFFC05678, 0x3F800000, 0x00000001],
                                  dtype=np.uint32), (3, 2 * w + 2))
        bits[:, ::2][:, :t.n_owned_cells] ^= np.uint32(((r + 1) * 0x100 + seed_offset) & 0xFFFFFFFF)
        backing32 = xp_by_rank[r].asarray(bits.view(np.float32))
        # Contiguous float64 edge field
        ebits = np.arange(2 * t.n_local_edges, dtype=np.uint64).reshape(2, t.n_local_edges)
        ebits[:, :t.n_owned_edges] ^= np.uint64(((r + 1) << 16) ^ seed_offset)
        edges = xp_by_rank[r].asarray(ebits.view(np.float64))
        if alt_schema:
            fields[r] = (("f64_edge_alt", edges, "edge"),)
        else:
            fields[r] = (
                ("f32_strided", backing32[:, 0:2 * w:2], "cell"),
                ("f64_edge", edges, "edge"),
            )
        storage[r] = (backing32, edges)
    return fields, storage


@pytest.mark.parametrize("parallel_recv", ["0", "1"])
def test_packet_and_stream_lifetimes_4rank_mixed_pix_bitexact(monkeypatch, parallel_recv):
    """Run a 4-rank mesh where (0,1) & (2,3) use GPU-Direct P2P IPC and (0,2) & (1,3) use /dev/shm.

    Verify bit-exact equality (including NaN bit-patterns & signed zero) against pure /dev/shm!
    """
    monkeypatch.setenv("WOOF_HEX_HALO_PARALLEL_RECV", parallel_recv)
    monkeypatch.setenv("WOOF_HEX_HALO_FIELD_RELEASE", "fence")
    tables, nbr_map = _ring_tables(ranks=4, owned=3)

    def _run_4rank(enable_p2p: bool):
        fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0004), seed=7)
        links = _make_mesh_links(nbr_map)
        xps = {r: _FakeXp(fabric) for r in range(4)}
        uuids = {r: f"gpu-{r:08x}-0000-0000-0000-000000000000" for r in range(4)}
        bdfs = {0: "0000:10:00.0", 1: "0000:11:00.0", 2: "0000:80:00.0", 3: "0000:81:00.0"}
        topo = {
            (0, 1): p2p_mod.NVML_TOPOLOGY_SINGLE, (1, 0): p2p_mod.NVML_TOPOLOGY_SINGLE,
            (2, 3): p2p_mod.NVML_TOPOLOGY_SINGLE, (3, 2): p2p_mod.NVML_TOPOLOGY_SINGLE,
            (0, 2): 40, (2, 0): 40, (1, 3): 40, (3, 1): 40,
        }
        plan = (p2p_mod.build_p2p_launch_plan(
            [0, 1, 2, 3], nbr_map,
            nvml_probe=lambda cards: {"uuids": uuids, "bdfs": bdfs, "topology": topo},
            platform_probe=lambda a, b: (True, "iommu-off"),
        ) if enable_p2p else None)

        orig_driver = proc_mod._Driver
        orig_memfd = proc_mod._memfd
        monkeypatch.setattr(proc_mod, "_memfd", _memfd)

        transports = {}
        adapters = {}
        try:
            for r in range(4):
                monkeypatch.setattr(proc_mod, "_Driver", lambda _xp=xps[r]: _FakeDriver(_xp))
                vis = [uuids[r]] + [uuids[c] for c in (plan["peer_visibility"][r] if plan else [])]
                ad = _FakeIpcAdapter(fabric, r, vis) if enable_p2p else None
                adapters[r] = ad
                transports[r] = proc_mod.ProcessHaloTransport(
                    tables, [0, 0, 0, 0], r, links[r], xp=xps[r], timeout=15.0,
                    measure_gpu=False,
                    p2p_config=(plan["rank_configs"][r] if plan else None),
                    p2p_adapter=ad,
                    p2p_memfd_factory=_memfd,
                )
            monkeypatch.setattr(proc_mod, "_Driver", orig_driver)

            f_s1, st_s1 = _build_4rank_fields(xps, tables, seed_offset=11, alt_schema=False)
            f_s2, st_s2 = _build_4rank_fields(xps, tables, seed_offset=29, alt_schema=True)
            interior_ran = {r: 0 for r in range(4)}

            def _rank_body(r):
                t = transports[r]
                t.negotiate_p2p()
                # Exercise 5 rounds across 2 alternating schemas + interior_work callback
                for step in range(5):
                    cur_fields = f_s1[r] if step % 2 == 0 else f_s2[r]
                    t.exchange(r, f"step{step}:C", cur_fields,
                               interior_work=lambda _r=r: interior_ran.__setitem__(_r, interior_ran[_r] + 1))
                xps[r].cuda.get_current_stream().synchronize()
                out_s1 = [arr.to_numpy().view(np.uint8).copy() for _, arr, _ in f_s1[r]]
                out_s2 = [arr.to_numpy().view(np.uint8).copy() for _, arr, _ in f_s2[r]]
                t.close(timeout=15.0)
                return out_s1, out_s2, t.receipt()

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = {r: pool.submit(_rank_body, r) for r in range(4)}
                results = {r: futs[r].result() for r in range(4)}
            assert all(v == 5 for v in interior_ran.values())
            return results, adapters
        finally:
            monkeypatch.setattr(proc_mod, "_Driver", orig_driver)
            monkeypatch.setattr(proc_mod, "_memfd", orig_memfd)
            fabric.shutdown()

    shm_res, _ = _run_4rank(enable_p2p=False)
    p2p_res, p2p_adapters = _run_4rank(enable_p2p=True)

    # Bit-exact verification across every rank and every field (including NaN payloads & -0.0!)
    for r in range(4):
        for a, b in zip(shm_res[r][0], p2p_res[r][0]):
            assert np.array_equal(a, b), f"rank {r} schema1 bit mismatch!"
        for a, b in zip(shm_res[r][1], p2p_res[r][1]):
            assert np.array_equal(a, b), f"rank {r} schema2 bit mismatch!"

        rc = p2p_res[r][2]
        st = rc["stats"]
        assert st["bytes"] == st["peer_bytes"] + st["staged_bytes"]
        assert st["peer_bytes"] > 0, f"rank {r} should have moved bytes over PIX P2P!"
        assert st["staged_bytes"] > 0, f"rank {r} should have moved bytes over SHM for NODE peer!"
        assert st["p2p_rounds"] == 5
        assert st["p2p_ipc_alloc_bytes"] >= 2 * p2p_mod.P2P_ALLOC_GRANULARITY
        routes = {row["destination_rank"]: row for row in rc["routes"]}
        pix_peer = {0: 1, 1: 0, 2: 3, 3: 2}[r]
        node_peer = {0: 2, 1: 3, 2: 0, 3: 1}[r]
        assert routes[pix_peer]["host_legs"] == 0
        assert "P2P" in routes[pix_peer]["actual"]
        assert routes[node_peer]["host_legs"] == 2
        # All opened IPC handles were closed exactly once and all exports freed cleanly!
        ad = p2p_adapters[r]
        assert len(ad.opened_mem) == len(ad.closed_mem) >= 3  # canary + 2 schemas
        assert len(ad.freed_raw) >= 3


# ===========================================================================
# 6. Capture guard, collective close errors, abort containment, bounded drain
# ===========================================================================

def test_graph_capture_guard_and_shutdown(monkeypatch):
    tables, nbr_map = _ring_tables(ranks=2, owned=2)
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    links = _make_mesh_links(nbr_map)
    xp0 = _FakeXp(fabric)
    u0, u1 = "gpu-00000000-0000-0000-0000-000000000000", "gpu-11111111-1111-1111-1111-111111111111"
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1], capturing=True)
    monkeypatch.setattr(proc_mod, "_Driver", lambda: _FakeDriver(xp0))
    t0 = proc_mod.ProcessHaloTransport(tables, [0, 0], 0, links[0], xp=xp0, timeout=5.0,
                                       measure_gpu=False, p2p_config=cfg0, p2p_adapter=ad0,
                                       p2p_memfd_factory=_memfd)
    try:
        fields = (("f", xp0.empty((2, tables[0].n_local_cells), np.float32), "cell"),)
        with pytest.raises(SameHostTransportError, match="CUDA stream capture"):
            t0.exchange(0, "cap:C", fields)
        # Zero state mutation on capture rejection!
        assert t0._generation == 0
        assert t0._round_check.round == 0
        assert t0._error is None
        assert t0._p2p._hello_done is False

        # Bounded synchronize timeout raises instead of hanging forever on a stuck stream
        t0._copy_stream._stuck = True
        t0._copy_stream.enqueue(lambda: None)
        with pytest.raises(SameHostTransportError, match="timed out draining"):
            t0.synchronize(timeout=0.05)
        t0._copy_stream._stuck = False
    finally:
        t0.abort("cleanup")
        t0.close(timeout=2.0)
        # Duplicate close is idempotent
        t0.close(timeout=2.0)
        for s, fd in links[1].values():
            s.close()
            os.close(fd)
        fabric.shutdown()


def test_abort_wakes_cpu_waiter_without_synthesizing_ready_or_freeing_unconfirmed_exports():
    fd = _memfd("abort-ctrl", 4096)
    ctrl_waiter = p2p_mod.SharedSlotControl(fd, owner_fd=False)
    ctrl_aborter = p2p_mod.SharedSlotControl(os.dup(fd), owner_fd=True)
    os.close(fd)
    off = p2p_mod._DIR_OFFSETS[0]["ready"][0]

    def _trigger():
        time.sleep(0.02)
        ctrl_aborter.signal_abort()

    th = threading.Thread(target=_trigger)
    th.start()
    try:
        with pytest.raises(SameHostTransportError, match="aborted"):
            ctrl_waiter.wait_for_generation(off, 7, timeout=5.0)
        # Abort NEVER wrote generation 7 into the ready word!
        assert ctrl_waiter.load_acquire(off) == 0
        assert ctrl_waiter.is_aborted() is True
    finally:
        th.join()
        ctrl_waiter.close()
        ctrl_aborter.close()

    # On aborted collective_close, owner MUST NOT free exported base when peer never confirmed SHUTDOWN_CLOSED!
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0, u1 = "gpu-00000000-0000-0000-0000-000000000000", "gpu-11111111-1111-1111-1111-111111111111"
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1])
    ad1 = _FakeIpcAdapter(fabric, 1, [u1, u0])
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: (m0.negotiate_hello({1: s0}),
                                      m0.prepare_schema_routes({1: s0}, "S", 1, b"z" * 16, {1: 4096}, {1: 4096})))
            f1 = pool.submit(lambda: (m1.negotiate_hello({0: s1}),
                                      m1.prepare_schema_routes({0: s1}, "S", 1, b"z" * 16, {0: 4096}, {0: 4096})))
            f0.result()
            f1.result()
        # Simulate rank 1 dying without closing its import; rank 0 aborts and closes.
        m0.signal_abort()
        m0.collective_close({1: s0}, 1, b"c" * 16, drain_fn=lambda _t: None, aborted=True)
        # Rank 0 closed its own import, did NOT free its export while rank 1's import is live!
        assert len(ad0.closed_mem) == 1
        assert ad0.freed_raw == []
    finally:
        s0.close()
        s1.close()
        fabric.shutdown()


# ===========================================================================
# 7. Factory gating, legacy receipt stability, and protected source integrity
# ===========================================================================

def test_factory_and_legacy_disabled_invariance(monkeypatch):
    # Disabled path runs ProcessHaloTransport with p2p_config omitted -> zero P2P hooks
    captured = {}

    class _StubTransport:
        def __init__(self, tables, devices, rank, links, **kw):
            captured.update(kw)

    monkeypatch.setattr(proc_mod, "ProcessHaloTransport", _StubTransport)
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False)))
    factory_mod.process_halo_transport([], [0], 0, {}, xp=xp, requested="shared")
    assert "p2p_config" not in captured

    # When p2p_config is supplied on CUDA shared route, it reaches ProcessHaloTransport
    cfg = {"enabled": True}
    factory_mod.process_halo_transport([], [0], 0, {}, xp=xp, requested="shared", p2p_config=cfg)
    assert captured["p2p_config"] is cfg


def test_unequal_final_rounds_caught_at_collective_close():
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0, u1 = "gpu-00000000-0000-0000-0000-000000000000", "gpu-11111111-1111-1111-1111-111111111111"
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1])
    ad1 = _FakeIpcAdapter(fabric, 1, [u1, u0])
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(m0.negotiate_hello, {1: s0})
            f1 = pool.submit(m1.negotiate_hello, {0: s1})
            f0.result()
            f1.result()
            c0 = pool.submit(m0.collective_close, {1: s0}, 5, b"a" * 16, drain_fn=lambda _t: None)
            c1 = pool.submit(m1.collective_close, {0: s1}, 4, b"a" * 16, drain_fn=lambda _t: None)
            with pytest.raises(SameHostTransportError, match="disagree at P2P close"):
                c0.result()
            with pytest.raises(SameHostTransportError, match="disagree at P2P close"):
                c1.result()
    finally:
        s0.close()
        s1.close()
        fabric.shutdown()


# ===========================================================================
# 8. Regression tests for each finding of the external review
# ===========================================================================

def test_review_finding1_uuid_sanitization_and_hello_identity_mismatch():
    # Exact 16-byte raw UUID works; corrupted 19-byte non-ASCII blob (CuPy 14 quirk) is rejected!
    raw16 = bytes.fromhex("0a24fd79c9360535892b0f90afbec78a")
    assert p2p_mod.canonical_gpu_uuid(raw16) == "gpu-0a24fd79-c936-0535-892b-0f90afbec78a"
    assert p2p_mod.canonical_gpu_uuid(raw16 + b"\x01\x02\x03") == ""

    # HELLO + HELLO_ACK with canary ENABLED: rank 0 rejects mismatched peer UUID AND rank 1 agrees
    # via HELLO_ACK so neither enters canary or desynchronizes!
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0 = "gpu-00000000-0000-0000-0000-000000000000"
    u1_planned = "gpu-11111111-1111-1111-1111-111111111111"
    u1_actual = "gpu-22222222-2222-2222-2222-222222222222"
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1_planned}, "pix_peers": [1], "peer_reasons": {}, "run_canary": True}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1_actual, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": True}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1_planned])
    ad1 = _FakeIpcAdapter(fabric, 1, [u1_actual, u0])
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    st0, st1 = _FakeStream(fabric), _FakeStream(fabric)
    rs0, rs1 = _FakeStream(fabric), _FakeStream(fabric)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(m0.negotiate_hello, {1: s0}, stage_streams={1: st0}, recv_stream_fn=lambda _: rs0)
            f1 = pool.submit(m1.negotiate_hello, {0: s1}, stage_streams={0: st1}, recv_stream_fn=lambda _: rs1)
            f0.result()
            f1.result()
        assert m0.peers[1].p2p_capable is False
        assert m1.peers[0].p2p_capable is False
        assert m0.peers[1].reason == "peer-uuid-mismatch"
        assert "peer-rejected" in m1.peers[0].reason
        assert ad0.disabled_peers == [(0, 1)]
        assert ad1.disabled_peers == [(0, 1)]
    finally:
        s0.close()
        s1.close()
        fabric.shutdown()


@pytest.mark.parametrize("parallel_recv", ["0", "1"])
def test_review_finding2_parallel_recv_compute_pool_reuse_race(monkeypatch, parallel_recv):
    """Verify first receive on newly allocated buffers waits on `produced` when HALO_PARALLEL_RECV=1."""
    monkeypatch.setenv("WOOF_HEX_HALO_PARALLEL_RECV", parallel_recv)
    tables, nbr_map = _ring_tables(ranks=2, owned=2)
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    links = _make_mesh_links(nbr_map)
    xps = {r: _FakeXp(fabric) for r in range(2)}
    nonce = os.urandom(16).hex()
    u = {0: "gpu-00000000-0000-0000-0000-000000000000", 1: "gpu-11111111-1111-1111-1111-111111111111"}
    ads = {}
    ts = {}
    orig_driver = proc_mod._Driver
    try:
        for r in range(2):
            monkeypatch.setattr(proc_mod, "_Driver", lambda _xp=xps[r]: _FakeDriver(_xp))
            cfg = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": r,
                   "own_uuid": u[r], "peer_uuids": {1 - r: u[1 - r]}, "pix_peers": [1 - r],
                   "peer_reasons": {}, "run_canary": False}
            ads[r] = _FakeIpcAdapter(fabric, r, [u[r], u[1 - r]])
            ts[r] = proc_mod.ProcessHaloTransport(
                tables, [0, 0], r, links[r], xp=xps[r], timeout=5.0, measure_gpu=False,
                p2p_config=cfg, p2p_adapter=ads[r], p2p_memfd_factory=_memfd,
            )
        monkeypatch.setattr(proc_mod, "_Driver", orig_driver)

        # Simulate CuPy compute-stream arena handing out a block still written by an older compute kernel!
        block = xps[0].empty(16)
        released = threading.Event()

        def older_compute_use():
            released.wait(0.15)
            fabric.mem[block.data.ptr][:] = bytes([0xAA]) * 16

        xps[0].cuda.get_current_stream().enqueue(older_compute_use)
        orig_empty = xps[0].empty
        calls = []

        def pool_empty(n, dtype=np.uint8):
            calls.append(n)
            return block if len(calls) == 2 else orig_empty(n, dtype)

        xps[0].empty = pool_empty
        orig_d2d = ads[0].memcpy_d2d_async

        def spy_d2d(dst, src, n, stream):
            orig_d2d(dst, src, n, stream)
            if dst == block.data.ptr:
                stream.enqueue(released.set)

        ads[0].memcpy_d2d_async = spy_d2d

        def go(r):
            a = xps[r].asarray(np.array([r * 10 + 1, r * 10 + 2, 0, 0], dtype=np.int64))
            ts[r].exchange(r, "T", (("f", a, "cell"),))
            xps[r].cuda.get_current_stream().synchronize()
            ret = a.to_numpy().tolist()
            ts[r].close(timeout=5.0)
            return ret

        with ThreadPoolExecutor(max_workers=2) as pool:
            res = list(pool.map(go, range(2)))
        assert res[0][2:] == [11, 12], f"parallel_recv={parallel_recv} corrupted halo: {res[0][2:]}"
    finally:
        monkeypatch.setattr(proc_mod, "_Driver", orig_driver)
        fabric.shutdown()


def test_review_finding3_failed_import_close_and_abort_drain_guard():
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0 = "gpu-00000000-0000-0000-0000-000000000000"
    u1 = "gpu-11111111-1111-1111-1111-111111111111"
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1])
    ad1 = _FakeIpcAdapter(fabric, 1, [u1, u0], fail_on={"ipc_close_mem_handle": RuntimeError("close failed")})
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: (m0.negotiate_hello({1: s0}),
                                      m0.prepare_schema_routes({1: s0}, "S", 1, b"x" * 16, {1: 4096}, {1: 4096})))
            f1 = pool.submit(lambda: (m1.negotiate_hello({0: s1}),
                                      m1.prepare_schema_routes({0: s1}, "S", 1, b"x" * 16, {0: 4096}, {0: 4096})))
            f0.result()
            f1.result()
            c0 = pool.submit(m0.collective_close, {1: s0}, 1, b"c" * 16, drain_fn=lambda _t: None)
            c1 = pool.submit(m1.collective_close, {0: s1}, 1, b"c" * 16, drain_fn=lambda _t: None)
            # BOTH ranks raise on negative close acknowledgment (never silently swallowed on rank 0!)
            with pytest.raises(SameHostTransportError, match="import close failed"):
                c0.result()
            with pytest.raises(SameHostTransportError, match="import close failed"):
                c1.result()
        # Rank 0 did NOT free its exported base because rank 1 reported closed=False!
        assert ad0.freed_raw == []
        # Rank 1 DID free its exported base because rank 0 cleanly closed its import and reported closed=True!
        assert len(ad1.freed_raw) == 1
    finally:
        s0.close()
        s1.close()
        fabric.shutdown()

    # On abort with a stuck drain, collective_close MUST NOT close imports in flight!
    fabric2 = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ad0 = _FakeIpcAdapter(fabric2, 0, [u0, u1])
    ad1 = _FakeIpcAdapter(fabric2, 1, [u1, u0])
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: (m0.negotiate_hello({1: s0}),
                                      m0.prepare_schema_routes({1: s0}, "S", 1, b"y" * 16, {1: 4096}, {1: 4096})))
            f1 = pool.submit(lambda: (m1.negotiate_hello({0: s1}),
                                      m1.prepare_schema_routes({0: s1}, "S", 1, b"y" * 16, {0: 4096}, {0: 4096})))
            f0.result()
            f1.result()
        m0.signal_abort()

        def failing_drain(_rem):
            raise SameHostTransportError("stuck stream")

        m0.collective_close({1: s0}, 1, b"c" * 16, drain_fn=failing_drain, aborted=True)
        assert ad0.closed_mem == []
        assert ad0.freed_raw == []
    finally:
        s0.close()
        s1.close()
        fabric2.shutdown()


def test_review_finding4_early_closing_rank_fails_fast(monkeypatch):
    """When rank 0 closes after round 1 and rank 1 issues round 2, both fail fast (<1s) instead of hanging."""
    tables, nbr_map = _ring_tables(ranks=2, owned=2)
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    links = _make_mesh_links(nbr_map)
    xps = {r: _FakeXp(fabric) for r in range(2)}
    nonce = os.urandom(16).hex()
    u = {0: "gpu-00000000-0000-0000-0000-000000000000", 1: "gpu-11111111-1111-1111-1111-111111111111"}
    ts = {}
    orig_driver = proc_mod._Driver
    bar = threading.Barrier(2)
    try:
        for r in range(2):
            monkeypatch.setattr(proc_mod, "_Driver", lambda _xp=xps[r]: _FakeDriver(_xp))
            cfg = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": r,
                   "own_uuid": u[r], "peer_uuids": {1 - r: u[1 - r]}, "pix_peers": [1 - r],
                   "peer_reasons": {}, "run_canary": False}
            ad = _FakeIpcAdapter(fabric, r, [u[r], u[1 - r]])
            ts[r] = proc_mod.ProcessHaloTransport(
                tables, [0, 0], r, links[r], xp=xps[r], timeout=10.0, measure_gpu=False,
                p2p_config=cfg, p2p_adapter=ad, p2p_memfd_factory=_memfd,
            )
        monkeypatch.setattr(proc_mod, "_Driver", orig_driver)

        def worker(r):
            f = (("f", xps[r].asarray(np.ones(4, dtype=np.int64)), "cell"),)
            ts[r].exchange(r, "g1", f)
            bar.wait()
            t0 = time.monotonic()
            try:
                if r == 1:
                    ts[r].exchange(r, "g2", f)
                else:
                    ts[r].close(timeout=10.0)
                return None, time.monotonic() - t0
            except BaseException as err:
                return err, time.monotonic() - t0

        with ThreadPoolExecutor(max_workers=2) as pool:
            (e0, d0), (e1, d1) = list(pool.map(worker, range(2)))
        assert isinstance(e1, SameHostTransportError)
        assert "closed after 1 halo rounds" in str(e1)
        assert d1 < 1.5 and d0 < 1.5, f"early-close took too long: d0={d0:.2f}s d1={d1:.2f}s"
    finally:
        monkeypatch.setattr(proc_mod, "_Driver", orig_driver)
        for t in ts.values():
            try:
                t.abort("cleanup")
                t.close(timeout=1.0)
            except Exception:
                pass
        fabric.shutdown()


def test_review_finding5_rank_group_collective_close_error_still_cleans_up():
    from woof.hex.drivers.samehost_rank_group_v841 import ProcessRankGroup
    seen = []
    lp = SimpleNamespace(
        send=lambda m: seen.append(("send", m)),
        recv=lambda: ("closed", {"exit_code": 0}),
    )
    gp = SimpleNamespace(
        rank0_responded=lambda: seen.append("rank0_responded"),
        step_links={1: lp},
        join=lambda timeout: {1: 0},
        kill=lambda: seen.append("kill"),
        close=lambda: seen.append("group.close"),
        failure=None,
    )

    class _FailingCollectiveTransport:
        collective_close = True

        def close(self):
            raise SameHostTransportError("rank 0 FINAL mismatch")

    g = ProcessRankGroup.__new__(ProcessRankGroup)
    g.started = True
    g.size = 2
    g.group = gp
    g.failed = False
    g.failure = None
    g.ctx = SimpleNamespace(transport=_FailingCollectiveTransport())
    g.receivers = {}
    g.remote = []
    with pytest.raises(SameHostTransportError, match="rank 0 FINAL mismatch"):
        g.close()
    assert g.started is False
    assert "group.close" in seen


def test_review_finding6_receive_only_event_export_not_destroyed_without_peer_ack():
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0 = "gpu-00000000-0000-0000-0000-000000000000"
    u1 = "gpu-11111111-1111-1111-1111-111111111111"
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1])
    ad1 = _FakeIpcAdapter(fabric, 1, [u1, u0])
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1, adapter=ad1, memfd_factory=_memfd)
    try:
        # Rank 0 is receive-only (send=0, recv=4096) -> owns exported Consumed events, send_ipc_base is None!
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: (m0.negotiate_hello({1: s0}),
                                      m0.prepare_schema_routes({1: s0}, "RO", 1, b"r" * 16, {1: 0}, {1: 4096})))
            f1 = pool.submit(lambda: (m1.negotiate_hello({0: s1}),
                                      m1.prepare_schema_routes({0: s1}, "RO", 1, b"r" * 16, {0: 4096}, {0: 0})))
            _, rt0 = f0.result()
            _, rt1 = f1.result()
        assert rt0[1].mode == "p2p" and rt0[1].send_ipc_base is None and len(rt0[1].consumed_events) == 2
        exported_evs = tuple(rt0[1].consumed_events)
        # Abort close without peer confirmation -> exported Consumed events MUST NOT be destroyed!
        m0.signal_abort()
        m0.collective_close({1: s0}, 1, b"c" * 16, drain_fn=lambda _t: None, aborted=True)
        for ev in exported_evs:
            assert fabric.events[ev]["destroyed"] is False
    finally:
        s0.close()
        s1.close()
        fabric.shutdown()


def test_review_finding7_unverified_atomics_and_pre_kill_quiesce_order():
    # Unverified atomic backend cleanly declines P2P to SHM!
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0 = "gpu-00000000-0000-0000-0000-000000000000"
    u1 = "gpu-11111111-1111-1111-1111-111111111111"
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    cfg1 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 1,
            "own_uuid": u1, "peer_uuids": {0: u0}, "pix_peers": [0], "peer_reasons": {}, "run_canary": False}
    unverified = p2p_mod.AtomicU64Ops()
    unverified.verified_release_acquire = False
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0,
                            adapter=_FakeIpcAdapter(fabric, 0, [u0, u1]),
                            memfd_factory=_memfd, atomic_ops=unverified)
    m1 = p2p_mod.P2PManager(rank=1, device=0, neighbours=[0], p2p_config=cfg1,
                            adapter=_FakeIpcAdapter(fabric, 1, [u1, u0]), memfd_factory=_memfd)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(m0.negotiate_hello, {1: s0})
            f1 = pool.submit(m1.negotiate_hello, {0: s1})
            f0.result()
            f1.result()
        assert m0.peers[1].p2p_capable is False
        assert m0.peers[1].reason == "atomic-acquire-release-unavailable"
        assert m1.peers[0].p2p_capable is False
    finally:
        s0.close()
        s1.close()
        fabric.shutdown()

    # ProcessRankGroup.abort() calls quiesce_p2p_before_kill BEFORE group.abort() kills children!
    from woof.hex.drivers.samehost_rank_group_v841 import ProcessRankGroup
    order = []
    g = ProcessRankGroup.__new__(ProcessRankGroup)
    g.failed = False
    g.failure = None
    g.group = SimpleNamespace(abort=lambda r: order.append("group.abort"))
    g.ctx = SimpleNamespace(transport=SimpleNamespace(
        quiesce_p2p_before_kill=lambda r: (order.append("quiesce_p2p_before_kill"), True)[1],
        abort=lambda r: order.append("transport.abort"),
    ))
    g.abort("boom")
    assert order == ["quiesce_p2p_before_kill", "group.abort", "transport.abort"]

    # P0: When quiesce_p2p_before_kill returns False (drain timed out / imports still live),
    # ProcessRankGroup.abort MUST NOT kill surviving exporters!
    order.clear()
    g2 = ProcessRankGroup.__new__(ProcessRankGroup)
    g2.failed = False
    g2.failure = None
    g2.group = SimpleNamespace(abort=lambda r: order.append("group.abort"))
    g2.ctx = SimpleNamespace(transport=SimpleNamespace(
        quiesce_p2p_before_kill=lambda r: (order.append("quiesce_failed"), False)[1],
        abort=lambda r: order.append("transport.abort"),
    ))
    with pytest.raises(SameHostTransportError, match="refusing to kill surviving exporters"):
        g2.abort("boom")
    assert order == ["quiesce_failed"]


def test_review_round2_acs_malformed_configs_fail_closed(tmp_path):
    """P1 #2: Truncated ACS cap, cyclic chain, OOB next ptr, and all-ones MUST return unreadable (never disabled)."""
    def _check(cfg: bytes) -> str:
        d = tmp_path / hashlib.blake2b(cfg, digest_size=6).hexdigest()
        d.mkdir(exist_ok=True)
        (d / "config").write_bytes(cfg)
        return p2p_mod._inspect_pci_bridge_acs(d)

    # 1. All-ones header
    b_ones = bytearray(0x120)
    struct.pack_into("<I", b_ones, 0x100, 0xFFFFFFFF)
    assert _check(bytes(b_ones)) == "unreadable"

    # 2. Truncated ACS capability (only 4 bytes at 0x100, control reg at +6 missing)
    b_trunc = bytearray(0x104)
    struct.pack_into("<I", b_trunc, 0x100, p2p_mod._PCI_EXT_CAP_ACS)
    assert _check(bytes(b_trunc)) == "unreadable"

    # 3. Cyclic extended capability chain (0x100 -> 0x100)
    b_cyc = bytearray(0x120)
    struct.pack_into("<I", b_cyc, 0x100, 0x0001 | (0x100 << 20))
    assert _check(bytes(b_cyc)) == "unreadable"

    # 4. Out-of-range next pointer (0x100 -> 0x200 past len=0x120)
    b_oob = bytearray(0x120)
    struct.pack_into("<I", b_oob, 0x100, 0x0001 | (0x200 << 20))
    assert _check(bytes(b_oob)) == "unreadable"


def test_review_round2_shutdown_digest_and_export_free_error_and_group_join_cleanup():
    """P1 #4, #5, #6: Reject mismatched shutdown chain, raise & retry export free failure, clean up on join error."""
    # P1 #4: Mismatched chain in SHUTDOWN_CLOSED rejected and export NOT freed!
    fabric = _SimulatedGpuFabric(async_delay_range=(0.0, 0.0))
    u0 = "gpu-00000000-0000-0000-0000-000000000000"
    u1 = "gpu-11111111-1111-1111-1111-111111111111"
    nonce = os.urandom(16).hex()
    cfg0 = {"enabled": True, "protocol_version": 1, "run_nonce": nonce, "rank": 0,
            "own_uuid": u0, "peer_uuids": {1: u1}, "pix_peers": [1], "peer_reasons": {}, "run_canary": False}
    ad0 = _FakeIpcAdapter(fabric, 0, [u0, u1])
    m0 = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad0, memfd_factory=_memfd)
    m0.peers[1] = p2p_mod.P2PPeerState(peer=1, peer_uuid=u1, p2p_capable=True)
    ptr = ad0.malloc_raw(4096)
    m0.routes[(1, "S")] = p2p_mod.P2PSchemaRoute(peer=1, schema="S", mode="p2p", send_size=4096, send_ipc_base=ptr)
    chain = b"x" * 16

    def _fake_exchange(socks, out, **kw):
        mt = out[1][0]
        if mt == p2p_mod.MSG_FINAL:
            return {1: (mt, {"last_generation": 3, "chain": chain.hex()}, None)}
        return {1: (mt, {"rank": 1, "closed": True, "last_generation": 3, "chain": "00" * 16}, None)}

    m0.wire.exchange_frames = _fake_exchange
    with pytest.raises(SameHostTransportError, match="invalid or negative shutdown ack"):
        m0.collective_close({}, 3, chain, drain_fn=lambda _t: None)
    assert ad0.freed_raw == []

    # P1 #5: free_raw failure raises on close() and retries on second close()!
    ad_free = _FakeIpcAdapter(fabric, 0, [u0, u1], fail_on={"free_raw": RuntimeError("free failed")})
    m_free = p2p_mod.P2PManager(rank=0, device=0, neighbours=[1], p2p_config=cfg0, adapter=ad_free, memfd_factory=_memfd)
    m_free.peers[1] = p2p_mod.P2PPeerState(peer=1, peer_uuid=u1, p2p_capable=True)
    ptr2 = ad_free.malloc_raw(4096)
    m_free.routes[(1, "S")] = p2p_mod.P2PSchemaRoute(peer=1, schema="S", mode="p2p", send_size=4096, send_ipc_base=ptr2)

    def _ok_exchange(socks, out, **kw):
        mt = out[1][0]
        if mt == p2p_mod.MSG_FINAL:
            return {1: (mt, {"last_generation": 3, "chain": chain.hex()}, None)}
        return {1: (mt, {"rank": 1, "closed": True, "last_generation": 3, "chain": chain.hex()}, None)}

    m_free.wire.exchange_frames = _ok_exchange
    with pytest.raises(SameHostTransportError, match="export free failed"):
        m_free.collective_close({}, 3, chain, drain_fn=lambda _t: None)
    ad_free.fail_on.clear()
    m_free.collective_close({}, 3, chain, drain_fn=lambda _t: None)
    assert ad_free.freed_raw == [ptr2]
    fabric.shutdown()

    # P1 #6: ProcessRankGroup.close() cleans up even if join() raises AND surfaces child transport_close_error!
    from woof.hex.drivers.samehost_rank_group_v841 import ProcessRankGroup
    seen = []
    lp = SimpleNamespace(send=lambda m: None, recv=lambda: ("closed", {"exit_code": 1, "transport_close_error": "ipc err"}))
    gp_join_fail = SimpleNamespace(
        rank0_responded=lambda: None, step_links={1: lp},
        join=lambda timeout: (_ for _ in ()).throw(RuntimeError("join boom")),
        kill=lambda: seen.append("kill"), close=lambda: seen.append("group.close"), failure=None,
    )
    g_j = ProcessRankGroup.__new__(ProcessRankGroup)
    g_j.started, g_j.size, g_j.group, g_j.failed, g_j.failure = True, 2, gp_join_fail, False, None
    g_j.ctx, g_j.receivers, g_j.remote = SimpleNamespace(transport=None), {1: SimpleNamespace(close=lambda: seen.append("recv.close"))}, []
    with pytest.raises(RuntimeError, match="join boom"):
        g_j.close()
    assert g_j.started is False and "recv.close" in seen and "group.close" in seen

    # Child-only close failure raises even when watcher flips self.failed=True during join!
    def _join_sets_failed(timeout):
        g_c.failed = True
        return {1: 1}

    gp_child_fail = SimpleNamespace(
        rank0_responded=lambda: None, step_links={1: lp},
        join=_join_sets_failed, kill=lambda: None, close=lambda: None, failure="child exited 1",
    )
    g_c = ProcessRankGroup.__new__(ProcessRankGroup)
    g_c.started, g_c.size, g_c.group, g_c.failed, g_c.failure = True, 2, gp_child_fail, False, None
    g_c.ctx, g_c.receivers, g_c.remote = SimpleNamespace(transport=None), {}, []
    with pytest.raises(RuntimeError, match="rank transport close failed"):
        g_c.close()
