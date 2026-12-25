"""Opt-in GPU-Direct P2P IPC halo transport helper for same-host rank processes.

Implements the audited PCIe-switch (PIX) GPU-Direct P2P fast path for
:class:`~woof.hex.partition_process_transport_v841.ProcessHaloTransport`:

- Strictly opt-in via ``GPUWM_FWD_SPEED=1`` and ``WOOF_HEX_P2P_HALO=1``
  (default OFF; disabled runs execute zero NVML probes, zero visibility
  changes, zero IPC allocations, and zero extra wire framing).
- Per-pair ``(src_rank, dst_rank)`` admission gated on distinct physical GPU
  UUIDs, verified single-switch ``PIX`` topology, safe host IOMMU/ACS state,
  explicit bidirectional ``cudaDeviceCanAccessPeer`` + ``cudaDeviceEnablePeerAccess``,
  and a bidirectional patterned IPC canary before model data.
- Sender-owned raw 2 MiB-rounded ``cudaMalloc`` double-buffered IPC staging
  allocations (never sub-allocated from a CuPy pool slab), receiver-issued
  peer ``cudaMemcpyAsync(..., D2D)`` pulls, and two reusable interprocess CUDA
  events per slot (``Ready[s]``, ``Consumed[s]``) paired with process-shared
  lock-free release/acquire atomic submission notices in CPU-only shared memory.
- Deadlock-free nonblocking all-peer selector wire protocol for ``HELLO``,
  canary, transactional per-schema ``OFFER``/``OPEN_RESULT``/``DECISION``
  setup (with ``IMPORTS_CLOSED`` rollback before ``free``), and collective
  shutdown.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import mmap
import os
from pathlib import Path
import secrets
import selectors
import socket
import struct
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .partition_samehost_transport_v841 import SameHostTransportError

__all__ = [
    "AtomicU64Ops",
    "CudaIpcAdapter",
    "NVML_TOPOLOGY_INTERNAL",
    "NVML_TOPOLOGY_SINGLE",
    "P2PManager",
    "P2PPeerState",
    "P2PSchemaRoute",
    "P2PWireChannel",
    "P2P_ALLOC_GRANULARITY",
    "P2P_PROTOCOL_VERSION",
    "P2P_SLOTS",
    "P2P_SLOT_ALIGN",
    "SharedSlotControl",
    "align_up",
    "build_p2p_launch_plan",
    "canonical_gpu_uuid",
    "check_host_p2p_platform",
    "probe_nvml_topology",
    "round_up_2mib",
]

P2P_PROTOCOL_VERSION = 1
P2P_SLOTS = 2
P2P_SLOT_ALIGN = 256
P2P_ALLOC_GRANULARITY = 2 * 1024 * 1024  # 2 MiB raw cudaMalloc rounding
P2P_CANARY_BYTES = 4096

# NVML nvmlGpuTopologyLevel_t values (nvml.h)
NVML_TOPOLOGY_INTERNAL = 0   # Same board / NVLink internal
NVML_TOPOLOGY_SINGLE = 10    # Single PCIe switch (PIX), NOTE: NVML header enum!
# Wait: verify exact NVML enum values! In nvml.h:
#   NVML_TOPOLOGY_INTERNAL = 0
#   NVML_TOPOLOGY_SINGLE   = 10  (PIX)
#   NVML_TOPOLOGY_MULTIPLE = 20  (PXB)
#   NVML_TOPOLOGY_HOSTBRIDGE = 30 (PHB)
#   NVML_TOPOLOGY_NODE     = 40  (NODE)
#   NVML_TOPOLOGY_SYSTEM   = 50  (SYS)
_NVML_LEVEL_NAMES = {
    0: "INTERNAL",
    10: "PIX",
    20: "PXB",
    30: "PHB",
    40: "NODE",
    50: "SYS",
}

_FRAME_MAGIC = b"HX2P"
_FRAME_HDR = struct.Struct("!4sBBH16sI")
_MAX_FRAME_PAYLOAD = 65536

MSG_HELLO = 1
MSG_CANARY_OFFER = 2
MSG_CANARY_DONE = 3
MSG_CANARY_CLOSED = 4
MSG_HELLO_ACK = 5
MSG_OFFER = 10
MSG_OPEN_RESULT = 11
MSG_DECISION = 12
MSG_DECISION_ACK = 13
MSG_IMPORTS_CLOSED = 14
MSG_FINAL = 20
MSG_SHUTDOWN_CLOSED = 21

_CONTROL_PAGE_BYTES = 4096
_ABORT_OFFSET = 0
# Direction 0 = low_rank -> high_rank; Direction 1 = high_rank -> low_rank.
# Each atomic uint64 sits on its own 64-byte cache line.
_DIR_OFFSETS = {
    0: {"ready": (64, 128), "consumed": (192, 256)},
    1: {"ready": (320, 384), "consumed": (448, 512)},
}

_CUDA_ERR_PEER_ALREADY_ENABLED = 704
_CUDA_EVENT_DISABLE_TIMING = 0x2
_CUDA_EVENT_INTERPROCESS = 0x4
_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1


def align_up(nbytes: int, alignment: int = P2P_SLOT_ALIGN) -> int:
    n = int(nbytes)
    a = int(alignment)
    if n <= 0:
        return 0
    return ((n + a - 1) // a) * a


def round_up_2mib(nbytes: int) -> int:
    return align_up(int(nbytes), P2P_ALLOC_GRANULARITY)


def canonical_gpu_uuid(raw: Any) -> str:
    """Normalize a CUDA/NVML GPU UUID into canonical lowercase ``gpu-xxxxxxxx-...`` form.

    Accepts exact 16-byte raw ``CUuuid`` / ``cudaUUID_t`` bytes or valid ASCII
    UUID strings. Rejects corrupted/non-ASCII byte blobs (returns ``""``).
    """
    if raw is None:
        return ""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        b = bytes(raw)
        if len(b) == 16:
            h = b.hex()
            return f"gpu-{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
        # Only accept printable ASCII UUID strings (e.g., NVML "GPU-..."), never arbitrary binary blobs.
        trimmed = b.rstrip(b"\x00")
        if not trimmed or any(c < 0x20 or c > 0x7E for c in trimmed):
            return ""
        text = trimmed.decode("ascii").strip().lower()
    else:
        text = str(raw).strip().lower()
    if len(text) == 32 and all(c in "0123456789abcdef" for c in text):
        return f"gpu-{text[0:8]}-{text[8:12]}-{text[12:16]}-{text[16:20]}-{text[20:32]}"
    if text.startswith("gpu-") and len(text) == 40:
        hex_part = text[4:].replace("-", "")
        if len(hex_part) == 32 and all(c in "0123456789abcdef" for c in hex_part):
            return text
    if not text.startswith("gpu-") and len(text) == 36 and text.count("-") == 4:
        hex_part = text.replace("-", "")
        if len(hex_part) == 32 and all(c in "0123456789abcdef" for c in hex_part):
            return "gpu-" + text
    # Allow explicit synthetic test identifiers containing only safe ASCII characters when non-hex.
    if text and all(c.isalnum() or c in "-_:" for c in text):
        return text
    return ""


def _canonical_bdf(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        text = bytes(raw).decode("ascii", errors="ignore").strip("\x00").strip().lower()
    else:
        text = str(raw).strip().lower()
    parts = text.split(":")
    if len(parts) == 3 and len(parts[0]) == 8:
        # NVML pciBusIdLegacy vs pciBusId (00000000:bb:dd.f -> 0000:bb:dd.f)
        parts[0] = parts[0][-4:]
        text = ":".join(parts)
    return text


# ---------------------------------------------------------------------------
# Process-shared lock-free release/acquire 64-bit atomics
# ---------------------------------------------------------------------------

class AtomicU64Ops:
    """Lock-free C11/GCC release/acquire 64-bit atomics over shared memory."""

    _MEMORY_ORDER_ACQUIRE = 2
    _MEMORY_ORDER_RELEASE = 3

    def __init__(self, *, load_fn: Callable[[int], int] | None = None,
                 store_fn: Callable[[int, int], None] | None = None) -> None:
        if load_fn is not None and store_fn is not None:
            self._load = load_fn
            self._store = store_fn
            self.backend = "injected"
            self.verified_release_acquire = True
            return
        lib = self._load_libatomic()
        if lib is not None:
            fn_load = getattr(lib, "__atomic_load_8")
            fn_load.argtypes = [ctypes.c_void_p, ctypes.c_int]
            fn_load.restype = ctypes.c_uint64
            fn_store = getattr(lib, "__atomic_store_8")
            fn_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
            fn_store.restype = None
            acq = self._MEMORY_ORDER_ACQUIRE
            rel = self._MEMORY_ORDER_RELEASE
            self._load = lambda addr: int(fn_load(ctypes.c_void_p(addr), acq))
            self._store = lambda addr, val: fn_store(ctypes.c_void_p(addr), ctypes.c_uint64(int(val)), rel)
            self.backend = "libatomic"
            self.verified_release_acquire = True
        else:
            # Non-verified fallback: P2P admission refuses to use this backend on production hosts.
            self._load = lambda addr: int(ctypes.c_uint64.from_address(addr).value)

            def _fallback_store(addr: int, val: int) -> None:
                ctypes.c_uint64.from_address(addr).value = int(val)

            self._store = _fallback_store
            self.backend = "ctypes-aligned"
            self.verified_release_acquire = False

    @staticmethod
    def _load_libatomic():
        for name in ("libatomic.so.1", "libatomic.so"):
            try:
                lib = ctypes.CDLL(name)
                if hasattr(lib, "__atomic_load_8") and hasattr(lib, "__atomic_store_8"):
                    return lib
            except OSError:
                continue
        return None

    def load_acquire(self, address: int) -> int:
        return int(self._load(int(address)))

    def store_release(self, address: int, value: int) -> None:
        self._store(int(address), int(value))


_DEFAULT_ATOMICS: AtomicU64Ops | None = None


def _default_atomics() -> AtomicU64Ops:
    global _DEFAULT_ATOMICS
    if _DEFAULT_ATOMICS is None:
        _DEFAULT_ATOMICS = AtomicU64Ops()
    return _DEFAULT_ATOMICS


class SharedSlotControl:
    """CPU-only 4 KiB process-shared atomic notice page for one ``(pair, schema)``."""

    def __init__(self, fd: int, *, owner_fd: bool = True,
                 atomic_ops: AtomicU64Ops | None = None) -> None:
        self._lock = threading.RLock()
        self._fd: int | None = int(fd) if owner_fd else None
        self._map: mmap.mmap | None = mmap.mmap(int(fd), _CONTROL_PAGE_BYTES,
                                                mmap.MAP_SHARED,
                                                mmap.PROT_READ | mmap.PROT_WRITE)
        self._buf = (ctypes.c_char * _CONTROL_PAGE_BYTES).from_buffer(self._map)
        self.base_address = ctypes.addressof(self._buf)
        self._atomics = _default_atomics() if atomic_ops is None else atomic_ops
        self._closed = False

    def close_fd(self) -> None:
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None

    def load_acquire(self, offset: int) -> int:
        with self._lock:
            if self._closed or self._map is None:
                raise SameHostTransportError("P2P shared control page is closed")
            return self._atomics.load_acquire(self.base_address + int(offset))

    def store_release(self, offset: int, value: int) -> None:
        with self._lock:
            if self._closed or self._map is None:
                raise SameHostTransportError("P2P shared control page is closed")
            self._atomics.store_release(self.base_address + int(offset), int(value))

    def signal_abort(self) -> None:
        with self._lock:
            if not self._closed and self._map is not None:
                try:
                    self._atomics.store_release(self.base_address + _ABORT_OFFSET, 1)
                except Exception:
                    pass

    def is_aborted(self) -> bool:
        with self._lock:
            if self._closed or self._map is None:
                return True
            return self._atomics.load_acquire(self.base_address + _ABORT_OFFSET) != 0

    def wait_for_generation(self, offset: int, target: int, *, timeout: float,
                            is_aborted: Callable[[], bool] | None = None,
                            peer_check: Callable[[], None] | None = None,
                            label: str = "P2P submission notice") -> float:
        """Wait until ``offset`` reaches ``target`` (exact equality), abortable & bounded.

        Cancellation always takes precedence over accepting a matching generation
        so no additional GPU work is queued after abort.
        """
        started = time.monotonic()
        deadline = started + float(timeout)
        spins = 0
        while True:
            if self.is_aborted() or (is_aborted is not None and is_aborted()):
                raise SameHostTransportError(f"{label} aborted while waiting for generation {target}")
            val = self.load_acquire(offset)
            if val == int(target):
                if self.is_aborted() or (is_aborted is not None and is_aborted()):
                    raise SameHostTransportError(f"{label} aborted while waiting for generation {target}")
                return time.monotonic() - started
            if peer_check is not None and (spins == 0 or (spins & 63) == 0):
                peer_check()
            now = time.monotonic()
            if now >= deadline:
                raise SameHostTransportError(
                    f"{label} timed out after {timeout:.1f} s waiting for generation {target} (observed {val})"
                )
            spins += 1
            if spins < 256:
                continue
            if spins < 1024 and hasattr(os, "sched_yield"):
                os.sched_yield()
            else:
                time.sleep(min(0.0002, max(0.0, deadline - now)))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._buf = None
            if self._map is not None:
                try:
                    self._map.close()
                except Exception:
                    pass
                self._map = None
            self.close_fd()


# ---------------------------------------------------------------------------
# Physical GPU identity, NVML PIX topology, and IOMMU/ACS admission
# ---------------------------------------------------------------------------

_PCI_EXT_CAP_ACS = 0x000D
_PCI_ACS_REDIRECT_MASK = 0x0004 | 0x0008 | 0x0010  # ReqRedir | CmpltRedir | UpstreamFwd


def _inspect_pci_bridge_acs(bridge_dir: Path) -> str:
    """Inspect PCIe Extended Capability 0x000D (ACS) in a bridge's config space.

    Returns ``"disabled"``, ``"redirect"``, or ``"unreadable"`` (fail-closed on
    all-ones, truncated headers, out-of-range pointers, or cycles).
    """
    cfg_path = bridge_dir / "config"
    try:
        data = cfg_path.read_bytes()
    except OSError:
        return "unreadable"
    if len(data) < 0x104:
        return "unreadable"
    pos = 0x100
    seen: set[int] = set()
    while True:
        if pos < 0x100 or pos + 4 > len(data):
            return "unreadable"
        if pos in seen:
            return "unreadable"
        seen.add(pos)
        hdr = struct.unpack_from("<I", data, pos)[0]
        if hdr == 0xFFFFFFFF:
            return "unreadable"
        if hdr == 0:
            return "disabled"
        cap_id = hdr & 0xFFFF
        next_off = (hdr >> 20) & 0xFFC
        if cap_id == _PCI_EXT_CAP_ACS:
            # ACS Control Register is at cap_base + 0x06 (16-bit); require full 8 bytes.
            if pos + 8 > len(data):
                return "unreadable"
            acs_ctrl = struct.unpack_from("<H", data, pos + 6)[0]
            if acs_ctrl & _PCI_ACS_REDIRECT_MASK:
                return "redirect"
            return "disabled"
        if next_off == 0:
            return "disabled"
        pos = next_off


def _pci_ancestor_bridges(dev_dir: Path) -> list[Path]:
    """Return resolved PCI bridge directories from device parent upward."""
    try:
        cur = dev_dir.resolve().parent
    except OSError:
        return []
    bridges: list[Path] = []
    while cur != cur.parent:
        name = cur.name.lower()
        # Match PCI BDF directory names (dddd:bb:dd.f)
        if len(name) >= 12 and name.count(":") == 2 and "." in name:
            bridges.append(cur)
            cur = cur.parent
        else:
            break
    return bridges


def check_host_p2p_platform(bdf_a: str, bdf_b: str, *, sysfs: Path = Path("/sys")) -> tuple[bool, str]:
    """Verify host IOMMU and PCIe ACS state for bare-metal Linux PCIe P2P.

    NVIDIA documents possible silent corruption for unsupported IOMMU DMA
    remapping on bare-metal Linux PCIe P2P, and ACS redirect/upstream-forwarding
    can silently bounce peer traffic through the root complex. Unknown or
    unverified states stay on shared host memory.
    """
    a = _canonical_bdf(bdf_a)
    b = _canonical_bdf(bdf_b)
    if not a or not b:
        return False, "platform-bdf-unknown"
    dev_root = Path(sysfs) / "bus" / "pci" / "devices"
    if not dev_root.is_dir():
        return False, "platform-sysfs-unavailable"

    statuses: list[str] = []
    dev_dirs: list[Path] = []
    for bdf in (a, b):
        dev_dir = dev_root / bdf
        if not dev_dir.exists():
            return False, f"platform-pci-device-missing:{bdf}"
        dev_dirs.append(dev_dir)
        group_link = dev_dir / "iommu_group"
        if not group_link.exists():
            statuses.append("iommu-off")
            continue
        type_file = group_link / "type"
        try:
            gtype = type_file.read_text(encoding="ascii", errors="ignore").strip().lower()
        except OSError:
            return False, f"platform-iommu-type-unreadable:{bdf}"
        if gtype.startswith("identity"):
            statuses.append("iommu-identity")
        elif gtype.startswith("dma"):
            return False, f"platform-iommu-dma-active:{bdf}:{gtype}"
        else:
            return False, f"platform-iommu-unknown:{bdf}:{gtype or 'empty'}"

    # Check PCIe ACS on bridges strictly below the common PCIe switch ancestor.
    anc_a = _pci_ancestor_bridges(dev_dirs[0])
    anc_b = _pci_ancestor_bridges(dev_dirs[1])
    set_b = set(anc_b)
    common = next((br for br in anc_a if br in set_b), None)
    if common is None:
        return False, "platform-acs-no-common-switch"
    path_bridges: list[Path] = []
    for chain in (anc_a, anc_b):
        for br in chain:
            if br == common:
                break
            if br not in path_bridges:
                path_bridges.append(br)
    if not path_bridges:
        # Both endpoints sit directly on the same bridge; inspect that bridge too.
        path_bridges = [common]
    allow_unverified_acs = (
        os.environ.get("WOOF_HEX_P2P_ALLOW_UNVERIFIED_ACS", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    acs_unverified_used = False
    for br in path_bridges:
        acs_state = _inspect_pci_bridge_acs(br)
        if acs_state == "redirect":
            return False, f"platform-acs-redirect:{br.name}"
        if acs_state == "unreadable" and allow_unverified_acs:
            # Container without CAP_SYS_ADMIN truncates PCI config reads to 64 B.
            # Opt-in override is ONLY allowed here (after IOMMU off/identity passed
            # and acs_state is unreadable, never for iommu-dma-active or acs-redirect).
            acs_unverified_used = True
            continue
        if acs_state != "disabled":
            return False, f"platform-acs-unverified:{br.name}"
    statuses.append("acs-unverified-override" if acs_unverified_used else "acs-off")
    return True, "+".join(sorted(set(statuses)))


def _resolve_visible_nvml_tokens(cards: Sequence[int], environ: Mapping[str, str] | None = None) -> list[str]:
    env = os.environ if environ is None else environ
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not str(visible).strip():
        return [str(int(c)) for c in cards]
    entries = [tok.strip() for tok in str(visible).split(",") if tok.strip()]
    out = []
    for c in cards:
        idx = int(c)
        if not 0 <= idx < len(entries):
            raise ValueError(f"card ordinal {idx} outside CUDA_VISIBLE_DEVICES={visible!r}")
        out.append(entries[idx])
    return out


def probe_nvml_topology(cards: Sequence[int], *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Resolve physical GPU UUID, PCI BDF, and pairwise NVML topology without creating a CUDA context."""
    unique_cards = sorted(set(int(c) for c in cards))
    if not unique_cards:
        return {"uuids": {}, "bdfs": {}, "topology": {}}
    try:
        tokens = _resolve_visible_nvml_tokens(unique_cards, environ=environ)
    except ValueError as err:
        return {"error": str(err), "uuids": {}, "bdfs": {}, "topology": {}}

    nvml = None
    for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            nvml = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if nvml is None:
        return {"error": "nvml-unavailable", "uuids": {}, "bdfs": {}, "topology": {}}

    class _NvmlPciInfo(ctypes.Structure):
        _fields_ = [
            ("busIdLegacy", ctypes.c_char * 16),
            ("domain", ctypes.c_uint32),
            ("bus", ctypes.c_uint32),
            ("device", ctypes.c_uint32),
            ("pciDeviceId", ctypes.c_uint32),
            ("pciSubSystemId", ctypes.c_uint32),
            ("busId", ctypes.c_char * 32),
        ]

    init_fn = getattr(nvml, "nvmlInit_v2", getattr(nvml, "nvmlInit", None))
    shutdown_fn = getattr(nvml, "nvmlShutdown", None)
    by_idx = getattr(nvml, "nvmlDeviceGetHandleByIndex_v2", getattr(nvml, "nvmlDeviceGetHandleByIndex", None))
    by_uuid = getattr(nvml, "nvmlDeviceGetHandleByUUID", None)
    get_uuid = getattr(nvml, "nvmlDeviceGetUUID", None)
    get_pci = getattr(nvml, "nvmlDeviceGetPciInfo_v3", getattr(nvml, "nvmlDeviceGetPciInfo_v2", None))
    get_topo = getattr(nvml, "nvmlDeviceGetTopologyCommonAncestor", None)
    if not all((init_fn, shutdown_fn, by_idx, get_uuid, get_pci, get_topo)):
        return {"error": "nvml-symbols-missing", "uuids": {}, "bdfs": {}, "topology": {}}

    if init_fn() != 0:
        return {"error": "nvml-init-failed", "uuids": {}, "bdfs": {}, "topology": {}}

    handles: dict[int, ctypes.c_void_p] = {}
    uuids: dict[int, str] = {}
    bdfs: dict[int, str] = {}
    topology: dict[tuple[int, int], int] = {}
    try:
        from .card_order import smi_word    # a number here is CUDA's, and NVML counts as nvidia-smi does
        for card, token in zip(unique_cards, [smi_word(token, environ) for token in tokens]):
            handle = ctypes.c_void_p()
            if token.isdigit():
                rc = by_idx(ctypes.c_uint(int(token)), ctypes.byref(handle))
            elif by_uuid is not None:
                rc = by_uuid(token.encode("ascii"), ctypes.byref(handle))
            else:
                return {"error": f"nvml-token-unsupported:{token}", "uuids": {}, "bdfs": {}, "topology": {}}
            if rc != 0:
                return {"error": f"nvml-handle-failed:{token}:rc={rc}", "uuids": {}, "bdfs": {}, "topology": {}}
            handles[card] = handle
            ubuf = ctypes.create_string_buffer(96)
            if get_uuid(handle, ubuf, ctypes.c_uint(len(ubuf))) != 0:
                return {"error": f"nvml-uuid-failed:{token}", "uuids": {}, "bdfs": {}, "topology": {}}
            uuids[card] = canonical_gpu_uuid(ubuf.value)
            pci = _NvmlPciInfo()
            if get_pci(handle, ctypes.byref(pci)) != 0:
                return {"error": f"nvml-pci-failed:{token}", "uuids": {}, "bdfs": {}, "topology": {}}
            bdfs[card] = _canonical_bdf(pci.busId or pci.busIdLegacy)

        for i, a in enumerate(unique_cards):
            for b in unique_cards[i + 1:]:
                level = ctypes.c_int(-1)
                rc = get_topo(handles[a], handles[b], ctypes.byref(level))
                if rc == 0:
                    topology[(a, b)] = int(level.value)
                    topology[(b, a)] = int(level.value)
        return {"uuids": uuids, "bdfs": bdfs, "topology": topology}
    finally:
        try:
            shutdown_fn()
        except Exception:
            pass


def build_p2p_launch_plan(
    devices: Sequence[int],
    neighbours: Mapping[int, Sequence[int]],
    *,
    environ: Mapping[str, str] | None = None,
    nvml_probe: Callable[[Sequence[int]], Mapping[str, Any]] | None = None,
    platform_probe: Callable[[str, str], tuple[bool, str]] | None = None,
    run_nonce: bytes | None = None,
    run_canary: bool = True,
    allow_internal: bool = False,
) -> dict[str, Any]:
    """Compute per-rank P2P admission configs and child peer visibility before launching workers.

    Never infers PIX from adjacent ordinals. Unknown identity, unknown
    topology, non-PIX links (PXB/PHB/NODE/SYS), same physical GPU, or unsafe
    IOMMU/ACS stay cleanly on shared host memory.
    """
    dev_list = [int(d) for d in devices]
    n_ranks = len(dev_list)
    nonce = secrets.token_bytes(16) if run_nonce is None else bytes(run_nonce)
    if len(nonce) != 16:
        raise ValueError("P2P run_nonce must be exactly 16 bytes")

    probe_fn = probe_nvml_topology if nvml_probe is None else nvml_probe
    plat_fn = check_host_p2p_platform if platform_probe is None else platform_probe
    topo_info = dict(probe_fn(sorted(set(dev_list)))) if n_ranks > 1 else {"uuids": {}, "bdfs": {}, "topology": {}}
    probe_error = topo_info.get("error")
    uuids_by_card = {int(k): canonical_gpu_uuid(v) for k, v in (topo_info.get("uuids") or {}).items()}
    bdfs_by_card = {int(k): _canonical_bdf(v) for k, v in (topo_info.get("bdfs") or {}).items()}
    topo_map = {(int(a), int(b)): int(v) for (a, b), v in (topo_info.get("topology") or {}).items()}

    admitted_pairs: set[tuple[int, int]] = set()
    pair_reasons: dict[tuple[int, int], str] = {}

    for rank in range(n_ranks):
        for peer in sorted(set(int(p) for p in neighbours.get(rank, ()))):
            if peer == rank or peer < 0 or peer >= n_ranks:
                continue
            pair = (min(rank, peer), max(rank, peer))
            if pair in pair_reasons:
                continue
            card_a, card_b = dev_list[pair[0]], dev_list[pair[1]]
            if probe_error:
                pair_reasons[pair] = f"probe-error:{probe_error}"
                continue
            uuid_a, uuid_b = uuids_by_card.get(card_a, ""), uuids_by_card.get(card_b, "")
            bdf_a, bdf_b = bdfs_by_card.get(card_a, ""), bdfs_by_card.get(card_b, "")
            if not uuid_a or not uuid_b:
                pair_reasons[pair] = "gpu-uuid-unknown"
                continue
            if card_a == card_b or uuid_a == uuid_b:
                pair_reasons[pair] = "same-physical-gpu"
                continue
            level = topo_map.get((card_a, card_b))
            if level is None:
                pair_reasons[pair] = "topology-unknown"
                continue
            allowed_levels = (NVML_TOPOLOGY_SINGLE, NVML_TOPOLOGY_INTERNAL) if allow_internal else (NVML_TOPOLOGY_SINGLE,)
            if level not in allowed_levels:
                lvl_name = _NVML_LEVEL_NAMES.get(level, str(level))
                pair_reasons[pair] = f"topology-not-pix:{lvl_name}"
                continue
            plat_ok, plat_note = plat_fn(bdf_a, bdf_b)
            if not plat_ok:
                pair_reasons[pair] = str(plat_note)
                continue
            admitted_pairs.add(pair)
            lvl_name = _NVML_LEVEL_NAMES.get(level, str(level))
            tag = "pix-admitted" if level == NVML_TOPOLOGY_SINGLE else "internal-admitted"
            pair_reasons[pair] = f"{tag}:{lvl_name}:{plat_note}"

    peer_visibility: dict[int, list[int]] = {}
    rank_configs: dict[int, dict[str, Any]] = {}
    for rank in range(n_ranks):
        rank_peers = sorted(set(int(p) for p in neighbours.get(rank, ()) if int(p) != rank))
        pix_peers = [p for p in rank_peers if (min(rank, p), max(rank, p)) in admitted_pairs]
        # Distinct parent logical card ordinals of authorized PIX peers to expose
        # after this rank's own card in CUDA_VISIBLE_DEVICES.
        extra_cards: list[int] = []
        seen_cards = {dev_list[rank]}
        for p in pix_peers:
            c = dev_list[p]
            if c not in seen_cards:
                seen_cards.add(c)
                extra_cards.append(c)
        peer_visibility[rank] = extra_cards
        peer_reasons_here = {
            p: pair_reasons.get((min(rank, p), max(rank, p)), "not-neighbour")
            for p in rank_peers
        }
        rank_configs[rank] = {
            "enabled": True,
            "protocol_version": P2P_PROTOCOL_VERSION,
            "run_nonce": nonce.hex(),
            "rank": rank,
            "own_card": dev_list[rank],
            "own_uuid": uuids_by_card.get(dev_list[rank], ""),
            "peer_uuids": {p: uuids_by_card.get(dev_list[p], "") for p in rank_peers},
            "pix_peers": pix_peers,
            "peer_reasons": peer_reasons_here,
            "run_canary": bool(run_canary),
        }

    summary = {
        "enabled": True,
        "protocol_version": P2P_PROTOCOL_VERSION,
        "admitted_pairs": [list(p) for p in sorted(admitted_pairs)],
        "pair_reasons": {f"{a}-{b}": r for (a, b), r in sorted(pair_reasons.items())},
        "peer_visibility": {str(r): v for r, v in sorted(peer_visibility.items())},
    }
    return {
        "enabled": True,
        "run_nonce": nonce.hex(),
        "peer_visibility": peer_visibility,
        "rank_configs": rank_configs,
        "admitted_pairs": sorted(admitted_pairs),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Nonblocking all-peer framed control channel over existing Unix pair sockets
# ---------------------------------------------------------------------------

class P2PWireChannel:
    """Deadlock-free nonblocking all-peer framed control protocol over Unix sockets."""

    def __init__(self, run_nonce: bytes, *, protocol_version: int = P2P_PROTOCOL_VERSION) -> None:
        self.nonce = bytes(run_nonce)
        if len(self.nonce) != 16:
            raise ValueError("P2PWireChannel nonce must be 16 bytes")
        self.version = int(protocol_version)

    def encode_frame(self, msg_type: int, payload: Mapping[str, Any], *, has_fd: bool = False) -> bytes:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(body) > _MAX_FRAME_PAYLOAD:
            raise SameHostTransportError(f"P2P control payload too large ({len(body)} > {_MAX_FRAME_PAYLOAD})")
        header = _FRAME_HDR.pack(_FRAME_MAGIC, self.version, int(msg_type), 1 if has_fd else 0, self.nonce, len(body))
        return header + body

    def _validate_header(self, raw_hdr: bytes, peer: int) -> tuple[int, bool, int]:
        magic, ver, msg_type, has_fd, nonce, length = _FRAME_HDR.unpack(raw_hdr)
        if magic != _FRAME_MAGIC:
            raise SameHostTransportError(f"peer {peer}: bad P2P frame magic {magic!r}")
        if ver != self.version:
            raise SameHostTransportError(f"peer {peer}: P2P protocol version mismatch ({ver} != {self.version})")
        if nonce != self.nonce:
            raise SameHostTransportError(f"peer {peer}: P2P run nonce mismatch")
        if has_fd not in (0, 1):
            raise SameHostTransportError(f"peer {peer}: invalid P2P frame has_fd flag {has_fd}")
        if length > _MAX_FRAME_PAYLOAD:
            raise SameHostTransportError(f"peer {peer}: P2P frame length {length} exceeds maximum")
        return int(msg_type), bool(has_fd), int(length)

    def exchange_frames(
        self,
        sockets_by_peer: Mapping[int, socket.socket],
        outbound_by_peer: Mapping[int, tuple[int, Mapping[str, Any], int | None]],
        *,
        expected_types: Mapping[int, Sequence[int]] | None = None,
        timeout: float = 60.0,
        is_aborted: Callable[[], bool] | None = None,
    ) -> dict[int, tuple[int, dict[str, Any], int | None]]:
        """Concurrently send and receive one bounded frame per peer using nonblocking selector I/O."""
        if not outbound_by_peer:
            return {}
        peers = sorted(outbound_by_peer)
        saved_timeouts: dict[int, float | None] = {}
        tx_buf: dict[int, memoryview] = {}
        tx_pos: dict[int, int] = {}
        tx_fd: dict[int, int | None] = {}
        rx_hdr: dict[int, bytearray] = {p: bytearray() for p in peers}
        rx_meta: dict[int, tuple[int, bool, int] | None] = {p: None for p in peers}
        rx_body: dict[int, bytearray] = {p: bytearray() for p in peers}
        rx_fds: dict[int, list[int]] = {p: [] for p in peers}
        rx_done: dict[int, bool] = {p: False for p in peers}
        tx_done: dict[int, bool] = {p: False for p in peers}

        for p in peers:
            msg_type, payload, fd = outbound_by_peer[p]
            raw = self.encode_frame(msg_type, payload, has_fd=(fd is not None))
            tx_buf[p] = memoryview(raw)
            tx_pos[p] = 0
            tx_fd[p] = fd

        sel = selectors.DefaultSelector()
        deadline = time.monotonic() + float(timeout)
        succeeded = False
        try:
            for p in peers:
                sock = sockets_by_peer[p]
                saved_timeouts[p] = sock.gettimeout()
                sock.setblocking(False)
                sel.register(sock, selectors.EVENT_READ | selectors.EVENT_WRITE, p)

            while not (all(tx_done.values()) and all(rx_done.values())):
                if is_aborted is not None and is_aborted():
                    raise SameHostTransportError("P2P control exchange aborted")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    pending_rx = [p for p in peers if not rx_done[p]]
                    pending_tx = [p for p in peers if not tx_done[p]]
                    raise SameHostTransportError(
                        f"P2P control exchange timed out after {timeout:.1f} s "
                        f"(pending_tx={pending_tx}, pending_rx={pending_rx})"
                    )
                events = sel.select(timeout=min(0.05, remaining))
                for key, mask in events:
                    p = key.data
                    sock = sockets_by_peer[p]
                    if (mask & selectors.EVENT_WRITE) and not tx_done[p]:
                        view = tx_buf[p][tx_pos[p]:]
                        try:
                            if tx_fd[p] is not None:
                                sent = socket.send_fds(sock, [view], [tx_fd[p]])
                                if sent > 0:
                                    tx_fd[p] = None
                            else:
                                sent = sock.send(view)
                        except BlockingIOError:
                            sent = 0
                        except OSError as err:
                            raise SameHostTransportError(
                                f"P2P control send to peer {p} failed ({err})"
                            ) from err
                        if sent == 0 and tx_pos[p] < len(tx_buf[p]):
                            # Nonblocking socket not yet writable or zero progress; try next tick.
                            pass
                        else:
                            tx_pos[p] += sent
                            if tx_pos[p] >= len(tx_buf[p]):
                                tx_done[p] = True
                                if rx_done[p]:
                                    sel.unregister(sock)
                                else:
                                    sel.modify(sock, selectors.EVENT_READ, p)

                    if (mask & selectors.EVENT_READ) and not rx_done[p]:
                        meta = rx_meta[p]
                        want = (_FRAME_HDR.size - len(rx_hdr[p])) if meta is None else (meta[2] - len(rx_body[p]))
                        try:
                            chunk, fds, flags, _addr = socket.recv_fds(sock, max(1, want), 4)
                        except BlockingIOError:
                            continue
                        except OSError as err:
                            raise SameHostTransportError(
                                f"P2P control receive from peer {p} failed ({err})"
                            ) from err
                        if fds:
                            rx_fds[p].extend(fds)
                        if flags & getattr(socket, "MSG_CTRUNC", 0):
                            raise SameHostTransportError(f"peer {p}: P2P ancillary FD control message truncated")
                        if not chunk:
                            raise SameHostTransportError(f"peer {p}: closed halo control link unexpectedly (EOF)")
                        if meta is None:
                            rx_hdr[p].extend(chunk)
                            if len(rx_hdr[p]) == _FRAME_HDR.size:
                                rx_meta[p] = self._validate_header(bytes(rx_hdr[p]), p)
                                if rx_meta[p][2] == 0:
                                    rx_done[p] = True
                        else:
                            rx_body[p].extend(chunk)
                            if len(rx_body[p]) == meta[2]:
                                rx_done[p] = True
                        if rx_done[p]:
                            if tx_done[p]:
                                sel.unregister(sock)
                            else:
                                sel.modify(sock, selectors.EVENT_WRITE, p)

            decoded_by_peer: dict[int, tuple[int, dict[str, Any]]] = {}
            for p in peers:
                msg_type, has_fd, _length = rx_meta[p]
                fds = rx_fds[p]
                if bool(has_fd) != bool(fds) or len(fds) > 1:
                    raise SameHostTransportError(
                        f"peer {p}: malformed P2P FD count (has_fd={has_fd}, received={len(fds)})"
                    )
                if expected_types is not None and msg_type not in expected_types[p]:
                    raise SameHostTransportError(
                        f"peer {p}: unexpected P2P frame type {msg_type} (expected {expected_types[p]})"
                    )
                try:
                    decoded = json.loads(bytes(rx_body[p]).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as err:
                    raise SameHostTransportError(f"peer {p}: malformed P2P JSON frame ({err})") from err
                if not isinstance(decoded, dict):
                    raise SameHostTransportError(f"peer {p}: P2P frame body must be a JSON object")
                decoded_by_peer[p] = (msg_type, decoded)
            # Transfer FD ownership only after every peer's frame passed validation (prevents partial FD leaks).
            results: dict[int, tuple[int, dict[str, Any], int | None]] = {}
            for p in peers:
                msg_type, decoded = decoded_by_peer[p]
                fd_out = rx_fds[p].pop(0) if rx_fds[p] else None
                results[p] = (msg_type, decoded, fd_out)
            succeeded = True
            return results
        finally:
            try:
                sel.close()
            except Exception:
                pass
            for p, old_timeout in saved_timeouts.items():
                try:
                    sockets_by_peer[p].settimeout(old_timeout)
                except OSError:
                    pass
            if not succeeded:
                for fds in rx_fds.values():
                    for fd in fds:
                        try:
                            os.close(fd)
                        except OSError:
                            pass


# ---------------------------------------------------------------------------
# Injectable CUDA IPC Adapter (real CuPy/CUDA runtime or CPU test double)
# ---------------------------------------------------------------------------

class CudaIpcAdapter:
    """Thin adapter isolating all CUDA peer/IPC/event/capture calls for testability."""

    def __init__(self, xp: Any, device: int) -> None:
        self.xp = xp
        self.device = int(device)
        self._cu_lib: Any = None
        self._cu_is_capturing: Any = None

    def get_device_count(self) -> int:
        return int(self.xp.cuda.runtime.getDeviceCount())

    def get_device_uuid(self, dev: int) -> str:
        """Resolve exact 16-byte GPU UUID matching NVML/nvidia-smi.

        Uses CUDA Driver ``cuDeviceGetUuid_v2``/``cuDeviceGetUuid`` or NVML by
        PCI BDF first, avoiding CuPy 14 ``getDeviceProperties['uuid']`` byte
        truncation/padding bugs.
        """
        d = int(dev)
        # 1. Exact CUDA Driver API 16-byte CUuuid
        try:
            if self._cu_lib is None:
                self._cu_lib = ctypes.CDLL("libcuda.so.1")
            cu_dev_get = getattr(self._cu_lib, "cuDeviceGet", None)
            cu_uuid = getattr(self._cu_lib, "cuDeviceGetUuid_v2",
                              getattr(self._cu_lib, "cuDeviceGetUuid", None))
            if cu_dev_get is not None and cu_uuid is not None:
                cu_dev = ctypes.c_int(0)
                if cu_dev_get(ctypes.byref(cu_dev), ctypes.c_int(d)) == 0:
                    buf = (ctypes.c_ubyte * 16)()
                    if cu_uuid(ctypes.byref(buf), cu_dev) == 0:
                        return canonical_gpu_uuid(bytes(buf))
        except Exception:
            pass
        # 2. NVML lookup by CUDA PCI Bus ID
        try:
            bdf = _canonical_bdf(self.xp.cuda.runtime.deviceGetPCIBusId(d))
            if bdf:
                nvml = None
                for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
                    try:
                        nvml = ctypes.CDLL(name)
                        break
                    except OSError:
                        continue
                if nvml is not None:
                    init_fn = getattr(nvml, "nvmlInit_v2", getattr(nvml, "nvmlInit", None))
                    shut_fn = getattr(nvml, "nvmlShutdown", None)
                    by_pci = getattr(nvml, "nvmlDeviceGetHandleByPciBusId_v2",
                                     getattr(nvml, "nvmlDeviceGetHandleByPciBusId", None))
                    get_u = getattr(nvml, "nvmlDeviceGetUUID", None)
                    if init_fn and shut_fn and by_pci and get_u and init_fn() == 0:
                        try:
                            h = ctypes.c_void_p()
                            if by_pci(bdf.encode("ascii"), ctypes.byref(h)) == 0:
                                ubuf = ctypes.create_string_buffer(96)
                                if get_u(h, ubuf, ctypes.c_uint(len(ubuf))) == 0:
                                    res = canonical_gpu_uuid(ubuf.value)
                                    if res:
                                        return res
                        finally:
                            try:
                                shut_fn()
                            except Exception:
                                pass
        except Exception:
            pass
        # 3. Fallback to CuPy Device.uuid / getDeviceProperties only when canonical
        try:
            dev_obj = self.xp.cuda.Device(d)
            uuid_attr = getattr(dev_obj, "uuid", None)
            if uuid_attr:
                res = canonical_gpu_uuid(uuid_attr)
                if res:
                    return res
        except Exception:
            pass
        try:
            props = self.xp.cuda.runtime.getDeviceProperties(d)
            if isinstance(props, Mapping) and props.get("uuid"):
                raw_u = props["uuid"]
                if isinstance(raw_u, (bytes, bytearray)) and len(raw_u) != 16:
                    return ""
                return canonical_gpu_uuid(raw_u)
        except Exception:
            pass
        return ""

    def can_access_peer(self, dev_a: int, dev_b: int) -> bool:
        if int(dev_a) == int(dev_b):
            return False
        return bool(self.xp.cuda.runtime.deviceCanAccessPeer(int(dev_a), int(dev_b)))

    def enable_peer_access(self, my_dev: int, peer_dev: int) -> bool:
        """Enable peer access from ``my_dev`` to ``peer_dev``.

        Returns ``True`` if this call newly enabled peer access (owned by caller)
        or ``False`` if it was already enabled (``cudaErrorPeerAccessAlreadyEnabled``).
        """
        rt = self.xp.cuda.runtime
        with self.xp.cuda.Device(int(my_dev)):
            try:
                rt.deviceEnablePeerAccess(int(peer_dev))
                return True
            except Exception as err:
                status = getattr(err, "status", None)
                if status == _CUDA_ERR_PEER_ALREADY_ENABLED or "PeerAccessAlreadyEnabled" in str(err):
                    if hasattr(rt, "getLastError"):
                        try:
                            rt.getLastError()
                        except Exception:
                            pass
                    return False
                if hasattr(rt, "getLastError"):
                    try:
                        rt.getLastError()
                    except Exception:
                        pass
                raise

    def disable_peer_access(self, my_dev: int, peer_dev: int) -> None:
        with self.xp.cuda.Device(int(my_dev)):
            self.xp.cuda.runtime.deviceDisablePeerAccess(int(peer_dev))

    def malloc_raw(self, nbytes: int) -> int:
        with self.xp.cuda.Device(self.device):
            return int(self.xp.cuda.runtime.malloc(int(nbytes)))

    def free_raw(self, ptr: int) -> None:
        with self.xp.cuda.Device(self.device):
            self.xp.cuda.runtime.free(int(ptr))

    def ipc_get_mem_handle(self, ptr: int) -> bytes:
        with self.xp.cuda.Device(self.device):
            return bytes(self.xp.cuda.runtime.ipcGetMemHandle(int(ptr)))

    def ipc_open_mem_handle(self, handle: bytes) -> int:
        from .cuda_backend.ipc_handles import open_memory
        with self.xp.cuda.Device(self.device):
            return open_memory(self.xp, handle, _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)

    def ipc_close_mem_handle(self, ptr: int) -> None:
        with self.xp.cuda.Device(self.device):
            self.xp.cuda.runtime.ipcCloseMemHandle(int(ptr))

    def create_ipc_event(self) -> int:
        rt = self.xp.cuda.runtime
        flags = (getattr(rt, "eventDisableTiming", _CUDA_EVENT_DISABLE_TIMING)
                 | getattr(rt, "eventInterprocess", _CUDA_EVENT_INTERPROCESS))
        with self.xp.cuda.Device(self.device):
            return int(rt.eventCreateWithFlags(int(flags)))

    def destroy_event(self, event: int) -> None:
        with self.xp.cuda.Device(self.device):
            self.xp.cuda.runtime.eventDestroy(int(event))

    def ipc_get_event_handle(self, event: int) -> bytes:
        with self.xp.cuda.Device(self.device):
            return bytes(self.xp.cuda.runtime.ipcGetEventHandle(int(event)))

    def ipc_open_event_handle(self, handle: bytes) -> int:
        from .cuda_backend.ipc_handles import open_event
        with self.xp.cuda.Device(self.device):
            return open_event(self.xp, handle)

    def event_record(self, event: int, stream: Any) -> None:
        with self.xp.cuda.Device(self.device):
            self.xp.cuda.runtime.eventRecord(int(event), int(stream.ptr))

    def stream_wait_event(self, stream: Any, event: int) -> None:
        with self.xp.cuda.Device(self.device):
            self.xp.cuda.runtime.streamWaitEvent(int(stream.ptr), int(event), 0)

    def memcpy_d2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream: Any) -> None:
        rt = self.xp.cuda.runtime
        with self.xp.cuda.Device(self.device):
            rt.memcpyAsync(int(dst_ptr), int(src_ptr), int(nbytes), rt.memcpyDeviceToDevice, int(stream.ptr))

    def memcpy_h2d_async(self, dst_ptr: int, data: bytes, stream: Any) -> Any:
        """Stream-ordered H2D upload returning the host buffer owner to keep alive until stream completes."""
        rt = self.xp.cuda.runtime
        arr = np.frombuffer(bytes(data), dtype=np.uint8).copy()
        with self.xp.cuda.Device(self.device):
            rt.memcpyAsync(int(dst_ptr), int(arr.ctypes.data), int(arr.nbytes), rt.memcpyHostToDevice, int(stream.ptr))
        return arr

    def drain_stream_bounded(self, stream: Any, deadline: float, label: str = "P2P stream") -> None:
        """Wait for ``stream`` using nonblocking event polling up to ``deadline``."""
        with self.xp.cuda.Device(self.device):
            ev = self.xp.cuda.Event(disable_timing=True)
            ev.record(stream)
            while not ev.done:
                rem = float(deadline) - time.monotonic()
                if rem <= 0.0:
                    raise SameHostTransportError(f"timed out draining {label}")
                time.sleep(min(0.005, rem))

    def memcpy_h2d_sync(self, dst_ptr: int, data: bytes) -> None:
        rt = self.xp.cuda.runtime
        arr = np.frombuffer(data, dtype=np.uint8)
        with self.xp.cuda.Device(self.device):
            rt.memcpy(int(dst_ptr), int(arr.ctypes.data), int(arr.nbytes), rt.memcpyHostToDevice)

    def memcpy_d2h_sync(self, src_ptr: int, nbytes: int) -> bytes:
        rt = self.xp.cuda.runtime
        out = bytearray(int(nbytes))
        arr = np.frombuffer(out, dtype=np.uint8)
        with self.xp.cuda.Device(self.device):
            rt.memcpy(int(arr.ctypes.data), int(src_ptr), int(nbytes), rt.memcpyDeviceToHost)
        return bytes(out)

    def is_stream_capturing(self, stream: Any) -> bool:
        """Fail closed (return True) if capture state cannot be determined."""
        rt = self.xp.cuda.runtime
        fn = getattr(rt, "streamIsCapturing", None)
        if fn is not None:
            try:
                status = int(fn(int(stream.ptr)))
                return status != 0
            except Exception:
                return True
        if self._cu_is_capturing is None:
            try:
                if self._cu_lib is None:
                    self._cu_lib = ctypes.CDLL("libcuda.so.1")
                sym = getattr(self._cu_lib, "cuStreamIsCapturing", None)
                if sym is not None:
                    sym.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
                    sym.restype = ctypes.c_int
                self._cu_is_capturing = sym or False
            except OSError:
                self._cu_is_capturing = False
        if self._cu_is_capturing:
            status = ctypes.c_int(0)
            rc = self._cu_is_capturing(ctypes.c_void_p(int(stream.ptr)), ctypes.byref(status))
            if rc == 0:
                return int(status.value) != 0
        return True


# ---------------------------------------------------------------------------
# Route & peer state + transactional P2P manager
# ---------------------------------------------------------------------------

@dataclass
class P2PPeerState:
    peer: int
    peer_uuid: str
    peer_local_dev: int | None = None
    enabled_owned: bool = False
    p2p_capable: bool = False
    reason: str = "uninitialized"
    canary_passed: bool = False


@dataclass
class P2PSchemaRoute:
    peer: int
    schema: Any
    mode: str  # "p2p" or "shm"
    reason: str = ""
    # Outbound (sender owns raw allocation + Ready events; imports peer Consumed events)
    send_size: int = 0
    send_slot_stride: int = 0
    send_alloc_bytes: int = 0
    send_ipc_base: int | None = None
    ready_events: tuple[int, ...] = ()
    imported_consumed: tuple[int, ...] = ()
    send_slot_gen: list[int] = field(default_factory=lambda: [0, 0])
    send_uses: int = 0
    # Inbound (receiver imports peer raw allocation + Ready events; owns Consumed events)
    recv_size: int = 0
    recv_slot_stride: int = 0
    recv_alloc_bytes: int = 0
    recv_imported_base: int | None = None
    imported_ready: tuple[int, ...] = ()
    consumed_events: tuple[int, ...] = ()
    recv_uses: int = 0
    # Shared atomic submission notice page and directional slot offsets
    control: SharedSlotControl | None = None
    ready_out_offsets: tuple[int, int] = (0, 0)
    consumed_out_offsets: tuple[int, int] = (0, 0)
    ready_in_offsets: tuple[int, int] = (0, 0)
    consumed_in_offsets: tuple[int, int] = (0, 0)
    # Teardown ledger flags (guarantee single close / single free / order invariant)
    imports_closed: bool = False
    exports_freed: bool = False


def _canary_bytes(rank: int, peer: int, nbytes: int = P2P_CANARY_BYTES) -> bytes:
    """Deterministic bit pattern exercising NaN payloads, signed zero, and byte variation."""
    header = np.array([
        0x00000000, 0x80000000, 0x7FC01234, 0xFFC05678,
        0x3F800000, 0xBF800000, 0x00000001, 0x7F7FFFFF,
    ], dtype=np.uint32).tobytes()
    seed = hashlib.blake2b(f"hx2p-canary:{rank}->{peer}".encode(), digest_size=32).digest()
    out = bytearray(header)
    counter = 0
    while len(out) < nbytes:
        out.extend(hashlib.blake2b(seed + struct.pack("!I", counter), digest_size=32).digest())
        counter += 1
    return bytes(out[:nbytes])


class P2PManager:
    """Owns P2P capability probing, wire handshakes, per-schema IPC routes, and collective teardown."""

    def __init__(
        self,
        *,
        rank: int,
        device: int,
        neighbours: Sequence[int],
        p2p_config: Mapping[str, Any],
        adapter: CudaIpcAdapter,
        memfd_factory: Callable[[str, int], int] | None = None,
        atomic_ops: AtomicU64Ops | None = None,
    ) -> None:
        self.rank = int(rank)
        self.device = int(device)
        self.neighbours = tuple(sorted(int(p) for p in neighbours))
        self.config = dict(p2p_config)
        self.adapter = adapter
        self._memfd_factory = memfd_factory
        self._atomic_ops = atomic_ops

        nonce_hex = str(self.config.get("run_nonce") or "")
        try:
            self.run_nonce = bytes.fromhex(nonce_hex)
        except ValueError as err:
            raise SameHostTransportError(f"invalid P2P run_nonce: {nonce_hex!r}") from err
        self.wire = P2PWireChannel(self.run_nonce,
                                   protocol_version=int(self.config.get("protocol_version", P2P_PROTOCOL_VERSION)))
        self.own_uuid = canonical_gpu_uuid(self.config.get("own_uuid"))
        self.peer_uuids = {int(k): canonical_gpu_uuid(v) for k, v in (self.config.get("peer_uuids") or {}).items()}
        self.pix_peers = set(int(p) for p in (self.config.get("pix_peers") or ()))
        self.peer_reasons = {int(k): str(v) for k, v in (self.config.get("peer_reasons") or {}).items()}
        self.run_canary = bool(self.config.get("run_canary", True))

        self.peers: dict[int, P2PPeerState] = {}
        self.routes: dict[tuple[int, Any], P2PSchemaRoute] = {}
        self._staged_routes: list[P2PSchemaRoute] = []
        self._canary_open_imports: set[int] = set()
        self._route_lock = threading.RLock()
        self._owned_peer_enables: dict[tuple[int, int], int] = {}
        self._hello_done = False
        self._aborted = False
        self._closed = False
        self._confirmed_closed_peers: set[int] = set()
        self.ipc_alloc_bytes = 0
        self.fallback_events: list[dict[str, Any]] = []

    def _effective_atomics(self) -> AtomicU64Ops:
        return _default_atomics() if self._atomic_ops is None else self._atomic_ops

    @staticmethod
    def _route_has_exports(route: P2PSchemaRoute) -> bool:
        return (route.send_ipc_base is not None
                or bool(route.ready_events)
                or bool(route.consumed_events))

    @staticmethod
    def _route_has_imports(route: P2PSchemaRoute) -> bool:
        return (route.recv_imported_base is not None
                or bool(route.imported_ready)
                or bool(route.imported_consumed))

    def _create_memfd(self, name: str, size: int) -> int:
        if self._memfd_factory is not None:
            return int(self._memfd_factory(name, size))
        from .rank_processes import memfd
        return int(memfd(name, size))

    def _resolve_visible_uuids(self) -> dict[str, int]:
        mapping: dict[str, int] = {}
        count = self.adapter.get_device_count()
        for dev in range(count):
            u = canonical_gpu_uuid(self.adapter.get_device_uuid(dev))
            if u and u not in mapping:
                mapping[u] = dev
        return mapping

    def _probe_local_peer(self, peer: int, visible_by_uuid: Mapping[str, int],
                          actual_own_uuid: str) -> P2PPeerState:
        peer_uuid = self.peer_uuids.get(peer, "")
        state = P2PPeerState(peer=peer, peer_uuid=peer_uuid)
        if peer not in self.pix_peers:
            state.reason = self.peer_reasons.get(peer, "not-pix-admitted")
            return state
        if not self._effective_atomics().verified_release_acquire:
            state.reason = "atomic-acquire-release-unavailable"
            return state
        if not actual_own_uuid:
            state.reason = "own-uuid-unobserved"
            return state
        if self.own_uuid and actual_own_uuid != self.own_uuid:
            state.reason = "own-uuid-mismatch"
            return state
        if not peer_uuid:
            state.reason = "peer-uuid-unavailable"
            return state
        if actual_own_uuid == peer_uuid:
            state.reason = "same-physical-gpu"
            return state
        peer_dev = visible_by_uuid.get(peer_uuid)
        if peer_dev is None:
            state.reason = "peer-device-not-visible"
            return state
        if int(peer_dev) == self.device:
            state.reason = "same-local-ordinal"
            return state
        state.peer_local_dev = int(peer_dev)
        try:
            fwd = bool(self.adapter.can_access_peer(self.device, int(peer_dev)))
            rev = bool(self.adapter.can_access_peer(int(peer_dev), self.device))
        except Exception as err:
            state.reason = f"can-access-peer-error:{type(err).__name__}"
            return state
        if not (fwd and rev):
            state.reason = f"peer-access-unsupported:fwd={int(fwd)},rev={int(rev)}"
            return state
        dev_pair = (self.device, int(peer_dev))
        if dev_pair in self._owned_peer_enables:
            self._owned_peer_enables[dev_pair] += 1
            state.enabled_owned = True
        else:
            try:
                owned = bool(self.adapter.enable_peer_access(self.device, int(peer_dev)))
            except Exception as err:
                state.reason = f"enable-peer-access-failed:{type(err).__name__}"
                return state
            if owned:
                self._owned_peer_enables[dev_pair] = 1
            state.enabled_owned = owned
        state.p2p_capable = True
        state.reason = "local-probe-ok"
        return state

    def _disable_peer_if_owned(self, state: P2PPeerState) -> None:
        if state.enabled_owned and state.peer_local_dev is not None:
            dev_pair = (self.device, int(state.peer_local_dev))
            state.enabled_owned = False
            remaining = self._owned_peer_enables.get(dev_pair, 0) - 1
            if remaining > 0:
                self._owned_peer_enables[dev_pair] = remaining
                return
            self._owned_peer_enables.pop(dev_pair, None)
            try:
                self.adapter.disable_peer_access(self.device, dev_pair[1])
            except Exception:
                pass

    def negotiate_hello(
        self,
        sockets_by_peer: Mapping[int, socket.socket],
        *,
        stage_streams: Mapping[int, Any] | None = None,
        recv_stream_fn: Callable[[int], Any] | None = None,
        timeout: float = 60.0,
        is_aborted: Callable[[], bool] | None = None,
    ) -> dict[int, P2PPeerState]:
        """Run symmetric HELLO + mutual HELLO_ACK + optional bidirectional patterned IPC canary."""
        if self._hello_done:
            return self.peers
        if not self.neighbours:
            self._hello_done = True
            return self.peers

        visible_by_uuid = self._resolve_visible_uuids()
        actual_own_uuid = canonical_gpu_uuid(self.adapter.get_device_uuid(self.device))
        local_states: dict[int, P2PPeerState] = {}
        outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        for peer in self.neighbours:
            st = self._probe_local_peer(peer, visible_by_uuid, actual_own_uuid)
            local_states[peer] = st
            outbound[peer] = (
                MSG_HELLO,
                {
                    "rank": self.rank,
                    "peer": peer,
                    "own_uuid": actual_own_uuid,
                    "eligible": bool(st.p2p_capable),
                    "reason": st.reason,
                },
                None,
            )

        replies = self.wire.exchange_frames(
            sockets_by_peer, outbound,
            expected_types={p: (MSG_HELLO,) for p in self.neighbours},
            timeout=timeout, is_aborted=is_aborted,
        )

        # Evaluate local view of pair agreement, then mutually confirm via MSG_HELLO_ACK
        # before either endpoint enters the canary phase.
        local_admit: dict[int, bool] = {}
        ack_outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        for peer in self.neighbours:
            st = local_states[peer]
            _, msg, _ = replies[peer]
            their_rank = int(msg.get("rank", -1))
            their_peer = int(msg.get("peer", -1))
            if their_rank != peer or their_peer != self.rank:
                raise SameHostTransportError(
                    f"rank {self.rank}: HELLO rank mismatch from peer {peer} (got rank={their_rank}, peer={their_peer})"
                )
            their_uuid = canonical_gpu_uuid(msg.get("own_uuid"))
            their_ok = (msg.get("eligible") is True)
            their_reason = str(msg.get("reason", ""))
            expected_peer_uuid = st.peer_uuid
            peer_uuid_matches = (not expected_peer_uuid) or (their_uuid == expected_peer_uuid)
            admit = bool(
                st.p2p_capable and their_ok and actual_own_uuid and their_uuid
                and actual_own_uuid != their_uuid and peer_uuid_matches
            )
            if admit:
                st.peer_uuid = their_uuid
                st.reason = "pix-p2p-admitted"
            else:
                st.p2p_capable = False
                if not st.reason or st.reason == "local-probe-ok":
                    if not actual_own_uuid:
                        st.reason = "own-uuid-unobserved"
                    elif not their_uuid:
                        st.reason = "peer-uuid-unobserved"
                    elif actual_own_uuid == their_uuid:
                        st.reason = "same-physical-gpu"
                    elif not peer_uuid_matches:
                        st.reason = "peer-uuid-mismatch"
                    else:
                        st.reason = f"peer-declined:{their_reason or 'ineligible'}"
            local_admit[peer] = admit
            ack_outbound[peer] = (
                MSG_HELLO_ACK,
                {"rank": self.rank, "peer": peer, "admit": admit, "reason": st.reason},
                None,
            )

        ack_replies = self.wire.exchange_frames(
            sockets_by_peer, ack_outbound,
            expected_types={p: (MSG_HELLO_ACK,) for p in self.neighbours},
            timeout=timeout, is_aborted=is_aborted,
        )

        canary_peers: list[int] = []
        for peer in self.neighbours:
            st = local_states[peer]
            _, ack_msg, _ = ack_replies[peer]
            if int(ack_msg.get("rank", -1)) != peer or int(ack_msg.get("peer", -1)) != self.rank:
                raise SameHostTransportError(f"rank {self.rank}: HELLO_ACK rank mismatch from peer {peer}")
            peer_admit = (ack_msg.get("admit") is True)
            if local_admit[peer] and peer_admit:
                st.p2p_capable = True
                canary_peers.append(peer)
            else:
                st.p2p_capable = False
                if local_admit[peer] and not peer_admit:
                    st.reason = f"peer-rejected:{ack_msg.get('reason') or 'ineligible'}"
                self._disable_peer_if_owned(st)
            self.peers[peer] = st

        if canary_peers and self.run_canary and stage_streams is not None and recv_stream_fn is not None:
            self._run_canary(sockets_by_peer, canary_peers, stage_streams, recv_stream_fn,
                             timeout=timeout, is_aborted=is_aborted)

        self._hello_done = True
        for peer, st in self.peers.items():
            if not st.p2p_capable:
                self._say_host_memory(peer, st.reason)
        return self.peers

    def _say_host_memory(self, peer: int, reason: str) -> None:
        """Print, once per pair of ranks, that its halos go through host memory although P2P was asked for, and why.
        The lower rank of the pair speaks.

        THE BREAKAGE THIS PREVENTS (0.7.13): with CuPy 14.3.0 every P2P check failed, the run staged its halos through
        host memory, and only the transport's receipt said so."""
        if self.rank < peer:
            from .turbo_controls import fast_part_not_taken
            fast_part_not_taken(f"card-to-card halos between ranks {self.rank} and {peer} (WOOF_HEX_P2P_HALO=1)",
                                f"{reason}; these halos go through host memory")

    def _run_canary(
        self,
        sockets_by_peer: Mapping[int, socket.socket],
        peers: Sequence[int],
        stage_streams: Mapping[int, Any],
        recv_stream_fn: Callable[[int], Any],
        *,
        timeout: float,
        is_aborted: Callable[[], bool] | None,
    ) -> None:
        """Bidirectional patterned 4 KiB IPC canary with stream-ordered upload and bounded drain."""
        alloc_size = round_up_2mib(P2P_CANARY_BYTES)
        deadline = time.monotonic() + float(timeout)
        exports: dict[int, tuple[int | None, int | None, Any]] = {}
        outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        for p in peers:
            pattern = _canary_bytes(self.rank, p, P2P_CANARY_BYTES)
            ptr = ev = host_owner = None
            upload_queued = False
            try:
                ptr = self.adapter.malloc_raw(alloc_size)
                # Stream-ordered upload on the same staging stream as the Ready event record!
                host_owner = self.adapter.memcpy_h2d_async(ptr, pattern, stage_streams[p])
                upload_queued = True
                mh = self.adapter.ipc_get_mem_handle(ptr)
                ev = self.adapter.create_ipc_event()
                eh = self.adapter.ipc_get_event_handle(ev)
                self.adapter.event_record(ev, stage_streams[p])
                exports[p] = (ptr, ev, host_owner)
                outbound[p] = (MSG_CANARY_OFFER, {"ok": True, "mem": mh.hex(), "ev": eh.hex()}, None)
            except Exception as err:
                stage_drained = not upload_queued
                if upload_queued:
                    try:
                        self.adapter.drain_stream_bounded(
                            stage_streams[p], min(deadline, time.monotonic() + 1.0),
                            label=f"canary upload cleanup stage-{p}",
                        )
                        stage_drained = True
                    except Exception:
                        stage_drained = False
                if ev is not None and stage_drained:
                    try:
                        self.adapter.destroy_event(ev)
                    except Exception:
                        pass
                if ptr is not None and stage_drained:
                    try:
                        self.adapter.free_raw(ptr)
                    except Exception:
                        pass
                exports[p] = (None, None, None)
                outbound[p] = (MSG_CANARY_OFFER, {"ok": False, "error": f"{type(err).__name__}: {err}"}, None)
                if upload_queued and not stage_drained:
                    raise SameHostTransportError(
                        f"rank {self.rank}: canary upload stream on peer {p} could not be drained after error: {err}"
                    ) from err

        offers = self.wire.exchange_frames(
            sockets_by_peer, outbound,
            expected_types={p: (MSG_CANARY_OFFER,) for p in peers},
            timeout=max(0.5, deadline - time.monotonic()), is_aborted=is_aborted,
        )

        # Pull peer canary, drain boundedly, verify bit-exact match, close imported handles BEFORE signaling CLOSED.
        done_outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        fatal_canary_drain_error: BaseException | None = None
        local_canary_close_errors: list[str] = []
        for p in peers:
            _, msg, _ = offers[p]
            my_ptr = exports[p][0]
            imp_ptr = imp_ev = local_dst = None
            verified = False
            imp_closed_ok = True
            reason = ""
            if my_ptr is not None and (msg.get("ok") is True):
                rstream_drained = False
                pull_queued = False
                try:
                    imp_ptr = self.adapter.ipc_open_mem_handle(bytes.fromhex(str(msg["mem"])))
                    with self._route_lock:
                        self._canary_open_imports.add(imp_ptr)
                    imp_ev = self.adapter.ipc_open_event_handle(bytes.fromhex(str(msg["ev"])))
                    local_dst = self.adapter.malloc_raw(P2P_CANARY_BYTES)
                    rstream = recv_stream_fn(p)
                    pull_queued = True
                    self.adapter.stream_wait_event(rstream, imp_ev)
                    self.adapter.memcpy_d2d_async(local_dst, imp_ptr, P2P_CANARY_BYTES, rstream)
                    self.adapter.drain_stream_bounded(rstream, deadline, label=f"canary recv-{p}")
                    rstream_drained = True
                    got = self.adapter.memcpy_d2h_sync(local_dst, P2P_CANARY_BYTES)
                    expected = _canary_bytes(p, self.rank, P2P_CANARY_BYTES)
                    if got == expected:
                        verified = True
                    else:
                        reason = "canary-byte-mismatch"
                except Exception as err:
                    reason = f"canary-failed:{type(err).__name__}:{err}"
                    if pull_queued and not rstream_drained:
                        try:
                            self.adapter.drain_stream_bounded(
                                recv_stream_fn(p), min(deadline, time.monotonic() + 1.0),
                                label=f"canary recovery recv-{p}",
                            )
                            rstream_drained = True
                        except Exception as drain_err:
                            fatal_canary_drain_error = SameHostTransportError(
                                f"rank {self.rank}: canary pull on peer {p} could not be drained ({drain_err})"
                            )
                finally:
                    can_release_imports = (not pull_queued) or rstream_drained
                    if local_dst is not None and can_release_imports:
                        try:
                            self.adapter.free_raw(local_dst)
                        except Exception:
                            pass
                    if imp_ev is not None and can_release_imports:
                        try:
                            self.adapter.destroy_event(imp_ev)
                        except Exception as ev_err:
                            imp_closed_ok = False
                            verified = False
                            local_canary_close_errors.append(f"peer {p} event: {ev_err}")
                    if imp_ptr is not None:
                        if can_release_imports:
                            try:
                                self.adapter.ipc_close_mem_handle(imp_ptr)
                                with self._route_lock:
                                    self._canary_open_imports.discard(imp_ptr)
                            except Exception as close_err:
                                imp_closed_ok = False
                                verified = False
                                reason = f"canary-import-close-failed:{type(close_err).__name__}:{close_err}"
                                local_canary_close_errors.append(f"peer {p}: {reason}")
                        else:
                            imp_closed_ok = False
                            verified = False
            else:
                reason = str(msg.get("error") or "canary-export-failed")
            done_outbound[p] = (
                MSG_CANARY_CLOSED,
                {"rank": self.rank, "ok": bool(verified and imp_closed_ok),
                 "closed": bool(imp_closed_ok), "reason": reason},
                None,
            )

        if fatal_canary_drain_error is not None:
            raise fatal_canary_drain_error

        done_replies = self.wire.exchange_frames(
            sockets_by_peer, done_outbound,
            expected_types={p: (MSG_CANARY_CLOSED,) for p in peers},
            timeout=max(0.5, deadline - time.monotonic()), is_aborted=is_aborted,
        )

        # Drain our own canary stage upload stream boundedly, then free exports ONLY when peer sent literal closed=True.
        canary_close_errors: list[str] = list(local_canary_close_errors)
        for p in peers:
            ptr, ev, _host_owner = exports[p]
            _, peer_msg, _ = done_replies[p]
            peer_closed = (peer_msg.get("closed") is True and int(peer_msg.get("rank", -1)) == p)
            local_closed = (done_outbound[p][1]["closed"] is True)
            if ptr is not None:
                self.adapter.drain_stream_bounded(stage_streams[p], deadline, label=f"canary stage-{p}")
            if peer_closed:
                if ev is not None:
                    try:
                        self.adapter.destroy_event(ev)
                    except Exception as ev_err:
                        canary_close_errors.append(f"peer {p}: canary export event destroy failed ({ev_err})")
                if ptr is not None:
                    try:
                        self.adapter.free_raw(ptr)
                    except Exception as free_err:
                        canary_close_errors.append(f"peer {p}: canary export free failed ({free_err})")
            elif ptr is not None or ev is not None:
                canary_close_errors.append(f"peer {p}: canary import close was not confirmed")
            my_ok = (done_outbound[p][1]["ok"] is True)
            peer_ok = (peer_msg.get("ok") is True)
            st = self.peers[p]
            if my_ok and peer_ok and peer_closed and local_closed:
                st.canary_passed = True
                st.reason = "pix-p2p-canary-verified"
            else:
                st.p2p_capable = False
                st.canary_passed = False
                st.reason = f"canary-rejected:local={done_outbound[p][1]['reason'] or 'ok'},peer={peer_msg.get('reason') or 'ok'}"
                if peer_closed and local_closed:
                    self._disable_peer_if_owned(st)
                self.fallback_events.append({"peer": p, "phase": "canary", "reason": st.reason})
        if canary_close_errors:
            raise SameHostTransportError("P2P canary teardown failed: " + "; ".join(canary_close_errors))

    def prepare_schema_routes(
        self,
        sockets_by_peer: Mapping[int, socket.socket],
        schema: Any,
        generation: int,
        digest: bytes,
        send_sizes: Mapping[int, int],
        recv_sizes: Mapping[int, int],
        *,
        timeout: float = 60.0,
        is_aborted: Callable[[], bool] | None = None,
    ) -> dict[int, P2PSchemaRoute]:
        """Transactionally negotiate P2P IPC routes for ``schema`` across all due P2P-capable peers.

        Peers that are not P2P-capable are untouched (they use the legacy SHM
        path). Schedule/digest/size disagreements abort the run immediately;
        recoverable CUDA allocation/import failures roll back cleanly with
        ``IMPORTS_CLOSED`` before freeing exports and fall back to SHM for this
        same generation before any payload is submitted.
        """
        due_peers = [
            p for p in self.neighbours
            if self.peers.get(p) is not None and self.peers[p].p2p_capable and (p, schema) not in self.routes
        ]
        if not due_peers:
            return {p: self.routes[(p, schema)] for p in self.neighbours if (p, schema) in self.routes}

        # Phase 1: OFFER (allocate sender raw 2-slot buffer + events + lower-rank control memfd)
        staged: dict[int, P2PSchemaRoute] = {}
        offer_outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        offer_ok_local: dict[int, bool] = {}
        ctrl_fds_to_close: list[int] = []

        for p in due_peers:
            s_size = int(send_sizes.get(p, 0))
            r_size = int(recv_sizes.get(p, 0))
            route = P2PSchemaRoute(peer=p, schema=schema, mode="pending", send_size=s_size, recv_size=r_size)
            low = self.rank < p
            out_dir = 0 if low else 1
            in_dir = 1 if low else 0
            route.ready_out_offsets = _DIR_OFFSETS[out_dir]["ready"]
            route.consumed_out_offsets = _DIR_OFFSETS[out_dir]["consumed"]
            route.ready_in_offsets = _DIR_OFFSETS[in_dir]["ready"]
            route.consumed_in_offsets = _DIR_OFFSETS[in_dir]["consumed"]

            send_fd: int | None = None
            payload: dict[str, Any] = {
                "generation": int(generation),
                "digest": bytes(digest).hex(),
                "send_size": s_size,
                "recv_size": r_size,
                "slots": P2P_SLOTS,
            }
            try:
                if s_size > 0 or r_size > 0:
                    if low:
                        cfd = self._create_memfd(f"hex-p2p-ctrl-{self.rank}-{p}", _CONTROL_PAGE_BYTES)
                        route.control = SharedSlotControl(cfd, owner_fd=True, atomic_ops=self._atomic_ops)
                        send_fd = route.control._fd
                        ctrl_fds_to_close.append(p)
                if s_size > 0:
                    stride = align_up(s_size, P2P_SLOT_ALIGN)
                    alloc_bytes = round_up_2mib(P2P_SLOTS * stride)
                    base_ptr = self.adapter.malloc_raw(alloc_bytes)
                    route.send_slot_stride = stride
                    route.send_alloc_bytes = alloc_bytes
                    route.send_ipc_base = base_ptr
                    mem_handle = self.adapter.ipc_get_mem_handle(base_ptr)
                    ready_handles = []
                    for _ in range(P2P_SLOTS):
                        ev = self.adapter.create_ipc_event()
                        # Register immediately so a 2nd-slot failure never leaks slot 0.
                        route.ready_events = (*route.ready_events, ev)
                        ready_handles.append(self.adapter.ipc_get_event_handle(ev).hex())
                    payload.update(
                        send_slot_stride=stride,
                        send_alloc_bytes=alloc_bytes,
                        mem_handle=mem_handle.hex(),
                        ready_handles=ready_handles,
                    )
                if r_size > 0:
                    consumed_handles = []
                    for _ in range(P2P_SLOTS):
                        ev = self.adapter.create_ipc_event()
                        route.consumed_events = (*route.consumed_events, ev)
                        consumed_handles.append(self.adapter.ipc_get_event_handle(ev).hex())
                    payload["consumed_handles"] = consumed_handles
                payload["offer_ok"] = True
                offer_ok_local[p] = True
            except Exception as err:
                self._destroy_local_exports(route)
                if route.control is not None:
                    route.control.close()
                    route.control = None
                send_fd = None
                payload["offer_ok"] = False
                payload["error"] = f"{type(err).__name__}: {err}"
                offer_ok_local[p] = False
            staged[p] = route
            with self._route_lock:
                self._staged_routes.append(route)
            offer_outbound[p] = (MSG_OFFER, payload, send_fd)

        try:
            offer_replies = self.wire.exchange_frames(
                sockets_by_peer, offer_outbound,
                expected_types={p: (MSG_OFFER,) for p in due_peers},
                timeout=timeout, is_aborted=is_aborted,
            )
        finally:
            for p in ctrl_fds_to_close:
                if staged[p].control is not None:
                    staged[p].control.close_fd()

        # Phase 2: Validate schedule/sizes strictly BEFORE importing, then OPEN_RESULT
        open_outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        open_ok_local: dict[int, bool] = {}
        offer_digests: dict[int, str] = {}

        # Track remaining unconsumed FDs from offer_replies so an early error closes later peers' FDs too.
        unconsumed_offer_fds: dict[int, int | None] = {p: offer_replies[p][2] for p in due_peers}
        for p in due_peers:
            route = staged[p]
            _, msg, _ = offer_replies[p]
            recv_fd = unconsumed_offer_fds.pop(p, None)
            try:
                their_gen = int(msg.get("generation", -1))
                their_digest = str(msg.get("digest", ""))
                their_send = int(msg.get("send_size", -1))
                their_recv = int(msg.get("recv_size", -1))
                their_slots = int(msg.get("slots", -1))
                if (their_gen != int(generation) or their_digest != bytes(digest).hex()
                        or their_send != route.recv_size or their_recv != route.send_size
                        or their_slots != P2P_SLOTS):
                    raise SameHostTransportError(
                        f"round {generation} rank {self.rank} and rank {p} disagree on P2P schema/size "
                        f"(got gen={their_gen}, send={their_send} vs recv={route.recv_size}, "
                        f"recv={their_recv} vs send={route.send_size})"
                    )
                offer_digests[p] = hashlib.blake2b(
                    f"{generation}:{bytes(digest).hex()}:{min(self.rank, p)}:{max(self.rank, p)}:"
                    f"{route.send_size if self.rank < p else route.recv_size}:"
                    f"{route.recv_size if self.rank < p else route.send_size}".encode(),
                    digest_size=16,
                ).hexdigest()

                both_offered = offer_ok_local[p] and bool(msg.get("offer_ok", False))
                if not both_offered:
                    if recv_fd is not None:
                        os.close(recv_fd)
                        recv_fd = None
                    open_ok_local[p] = False
                    open_outbound[p] = (
                        MSG_OPEN_RESULT,
                        {"open_ok": False, "offer_digest": offer_digests[p],
                         "reason": str(msg.get("error") or offer_outbound[p][1].get("error") or "offer-failed")},
                        None,
                    )
                    continue

                if route.send_size > 0 or route.recv_size > 0:
                    if self.rank > p:
                        if recv_fd is None:
                            raise SameHostTransportError(f"peer {p}: missing control page FD in P2P OFFER")
                        route.control = SharedSlotControl(recv_fd, owner_fd=True, atomic_ops=self._atomic_ops)
                        route.control.close_fd()
                        recv_fd = None
                    elif recv_fd is not None:
                        raise SameHostTransportError(f"peer {p}: unexpected control page FD from higher rank")
                elif recv_fd is not None:
                    os.close(recv_fd)
                    recv_fd = None

                # Import peer allocation & events into cleanup ledger.
                try:
                    if route.recv_size > 0:
                        r_stride = int(msg["send_slot_stride"])
                        r_alloc = int(msg["send_alloc_bytes"])
                        if r_stride < route.recv_size or P2P_SLOTS * r_stride > r_alloc:
                            raise SameHostTransportError(
                                f"peer {p}: invalid P2P allocation bounds (stride={r_stride}, alloc={r_alloc}, recv={route.recv_size})"
                            )
                        route.recv_slot_stride = r_stride
                        route.recv_alloc_bytes = r_alloc
                        route.recv_imported_base = self.adapter.ipc_open_mem_handle(
                            bytes.fromhex(str(msg["mem_handle"]))
                        )
                        r_handles = msg.get("ready_handles") or []
                        if len(r_handles) != P2P_SLOTS:
                            raise SameHostTransportError(f"peer {p}: expected {P2P_SLOTS} ready handles")
                        for h_hex in r_handles:
                            ev = self.adapter.ipc_open_event_handle(bytes.fromhex(str(h_hex)))
                            route.imported_ready = (*route.imported_ready, ev)

                    if route.send_size > 0:
                        c_handles = msg.get("consumed_handles") or []
                        if len(c_handles) != P2P_SLOTS:
                            raise SameHostTransportError(f"peer {p}: expected {P2P_SLOTS} consumed handles")
                        for h_hex in c_handles:
                            ev = self.adapter.ipc_open_event_handle(bytes.fromhex(str(h_hex)))
                            route.imported_consumed = (*route.imported_consumed, ev)

                    open_ok_local[p] = True
                    open_outbound[p] = (
                        MSG_OPEN_RESULT,
                        {"open_ok": True, "offer_digest": offer_digests[p], "reason": "ok"},
                        None,
                    )
                except SameHostTransportError:
                    raise
                except Exception as err:
                    # Recoverable CUDA IPC import failure -> roll back partial imports cleanly.
                    self._close_route_imports(route)
                    open_ok_local[p] = False
                    open_outbound[p] = (
                        MSG_OPEN_RESULT,
                        {"open_ok": False, "offer_digest": offer_digests[p],
                         "reason": f"import-failed:{type(err).__name__}:{err}"},
                        None,
                    )
            except BaseException:
                if recv_fd is not None:
                    try:
                        os.close(recv_fd)
                    except OSError:
                        pass
                for leftover_fd in unconsumed_offer_fds.values():
                    if leftover_fd is not None:
                        try:
                            os.close(leftover_fd)
                        except OSError:
                            pass
                unconsumed_offer_fds.clear()
                # Clean up staged routes on protocol/schedule abort.
                for r in staged.values():
                    self._close_route_imports(r)
                    if r.control is not None:
                        r.control.close()
                raise

        open_replies = self.wire.exchange_frames(
            sockets_by_peer, open_outbound,
            expected_types={p: (MSG_OPEN_RESULT,) for p in due_peers},
            timeout=timeout, is_aborted=is_aborted,
        )

        # Phase 3: DECISION (lower rank decides, higher rank validates and acknowledges)
        decisions: dict[int, tuple[str, str]] = {}
        dec_outbound: dict[int, tuple[int, dict[str, Any], int | None]] = {}
        for p in due_peers:
            _, peer_open, _ = open_replies[p]
            if str(peer_open.get("offer_digest")) != offer_digests[p]:
                raise SameHostTransportError(f"peer {p}: P2P OPEN_RESULT offer_digest mismatch")
            agreed = "p2p" if (open_ok_local[p] and bool(peer_open.get("open_ok", False))) else "shm"
            reason = ("ok" if agreed == "p2p"
                      else f"local={open_outbound[p][1]['reason']},peer={peer_open.get('reason')}")
            decisions[p] = (agreed, reason)
            msg_type = MSG_DECISION if self.rank < p else MSG_DECISION_ACK
            dec_outbound[p] = (
                msg_type,
                {"decision": agreed, "offer_digest": offer_digests[p], "reason": reason},
                None,
            )

        dec_replies = self.wire.exchange_frames(
            sockets_by_peer, dec_outbound,
            expected_types={p: (MSG_DECISION_ACK if self.rank < p else MSG_DECISION,) for p in due_peers},
            timeout=timeout, is_aborted=is_aborted,
        )

        rollback_peers: list[int] = []
        for p in due_peers:
            _, peer_dec, _ = dec_replies[p]
            agreed, reason = decisions[p]
            if str(peer_dec.get("offer_digest")) != offer_digests[p] or str(peer_dec.get("decision")) != agreed:
                raise SameHostTransportError(f"peer {p}: P2P DECISION disagreement")
            route = staged[p]
            if agreed == "p2p":
                route.mode = "p2p"
                route.reason = "committed"
                with self._route_lock:
                    self.routes[(p, schema)] = route
                    if route in self._staged_routes:
                        self._staged_routes.remove(route)
                self.ipc_alloc_bytes += route.send_alloc_bytes
            else:
                rollback_peers.append(p)
                route.mode = "shm"
                route.reason = reason

        # Phase 4 (only for rejected pairs): close imports -> IMPORTS_CLOSED -> free exports
        if rollback_peers:
            closed_out: dict[int, tuple[int, dict[str, Any], int | None]] = {}
            rollback_close_errors: list[str] = []
            for p in rollback_peers:
                route = staged[p]
                closed_ok, err_text = self._close_route_imports(route)
                if not closed_ok:
                    rollback_close_errors.append(f"peer {p}: {err_text}")
                closed_out[p] = (
                    MSG_IMPORTS_CLOSED,
                    {"rank": self.rank, "offer_digest": offer_digests[p], "closed": bool(closed_ok)},
                    None,
                )
            closed_replies = self.wire.exchange_frames(
                sockets_by_peer, closed_out,
                expected_types={p: (MSG_IMPORTS_CLOSED,) for p in rollback_peers},
                timeout=timeout, is_aborted=is_aborted,
            )
            for p in rollback_peers:
                route = staged[p]
                _, peer_closed_msg, _ = closed_replies[p]
                ack_valid = (
                    peer_closed_msg.get("closed") is True
                    and peer_closed_msg.get("offer_digest") == offer_digests[p]
                    and int(peer_closed_msg.get("rank", -1)) == p
                )
                if not ack_valid:
                    rollback_close_errors.append(
                        f"peer {p}: invalid or negative rollback ack "
                        f"(closed={peer_closed_msg.get('closed')!r}, digest_ok={peer_closed_msg.get('offer_digest') == offer_digests[p]})"
                    )
                if ack_valid or not self._route_has_exports(route):
                    exp_ok, exp_err = self._destroy_local_exports(route)
                    if not exp_ok:
                        rollback_close_errors.append(f"peer {p}: rollback export free failed ({exp_err})")
                if route.control is not None:
                    route.control.close()
                    route.control = None
                with self._route_lock:
                    self.routes[(p, schema)] = route
                    if route in self._staged_routes:
                        self._staged_routes.remove(route)
                self.fallback_events.append({"peer": p, "schema": repr(schema), "phase": "offer", "reason": route.reason})
                self._say_host_memory(p, route.reason)
            if rollback_close_errors:
                raise SameHostTransportError("P2P rollback import close failed: " + "; ".join(rollback_close_errors))

        return {p: self.routes[(p, schema)] for p in self.neighbours if (p, schema) in self.routes}

    def _close_route_imports(self, route: P2PSchemaRoute) -> tuple[bool, str]:
        """Close all imported events and IPC memory handle for ``route`` once.

        Retains any handle whose close/destroy failed so retries never report false
        success. Returns ``(True, "")`` only when every imported memory and event
        handle has been released cleanly.
        """
        if route.imports_closed and not self._route_has_imports(route):
            return True, ""
        errors: list[str] = []
        rem_ready = []
        for ev in route.imported_ready:
            try:
                self.adapter.destroy_event(ev)
            except Exception as err:
                rem_ready.append(ev)
                errors.append(f"destroy_event(ready):{type(err).__name__}:{err}")
        route.imported_ready = tuple(rem_ready)

        rem_consumed = []
        for ev in route.imported_consumed:
            try:
                self.adapter.destroy_event(ev)
            except Exception as err:
                rem_consumed.append(ev)
                errors.append(f"destroy_event(consumed):{type(err).__name__}:{err}")
        route.imported_consumed = tuple(rem_consumed)

        if route.recv_imported_base is not None:
            ptr = route.recv_imported_base
            try:
                self.adapter.ipc_close_mem_handle(ptr)
                route.recv_imported_base = None
            except Exception as err:
                errors.append(f"ipc_close_mem_handle:{type(err).__name__}:{err}")

        all_closed = (not self._route_has_imports(route)) and (not errors)
        if all_closed:
            route.imports_closed = True
        return all_closed, "; ".join(errors)

    def _destroy_local_exports(self, route: P2PSchemaRoute) -> tuple[bool, str]:
        """Destroy exported events and free exported raw base, retaining any handle that failed."""
        if route.exports_freed and not self._route_has_exports(route):
            return True, ""
        errors: list[str] = []
        rem_ready = []
        for ev in route.ready_events:
            try:
                self.adapter.destroy_event(ev)
            except Exception as err:
                rem_ready.append(ev)
                errors.append(f"destroy_event(ready):{type(err).__name__}:{err}")
        route.ready_events = tuple(rem_ready)
        rem_consumed = []
        for ev in route.consumed_events:
            try:
                self.adapter.destroy_event(ev)
            except Exception as err:
                rem_consumed.append(ev)
                errors.append(f"destroy_event(consumed):{type(err).__name__}:{err}")
        route.consumed_events = tuple(rem_consumed)
        if route.send_ipc_base is not None:
            ptr = route.send_ipc_base
            try:
                self.adapter.free_raw(ptr)
                route.send_ipc_base = None
            except Exception as err:
                errors.append(f"free_raw:{type(err).__name__}:{err}")
        all_freed = (not self._route_has_exports(route)) and (not errors)
        if all_freed:
            route.exports_freed = True
        return all_freed, "; ".join(errors)

    def signal_abort(self) -> None:
        """Wake any CPU submission waiter via distinct ABORT word (never synthesizes Ready/Consumed)."""
        with self._route_lock:
            self._aborted = True
            all_routes = (*self.routes.values(), *self._staged_routes)
            for route in all_routes:
                ctrl = route.control
                if ctrl is not None:
                    ctrl.signal_abort()

    def active_p2p_peers(self) -> list[int]:
        return sorted(p for p, st in self.peers.items() if st.p2p_capable)

    def has_live_ipc_routes(self) -> bool:
        with self._route_lock:
            return (
                any(r.mode == "p2p" for r in self.routes.values())
                or bool(self._staged_routes)
                or bool(self._canary_open_imports)
            )

    def has_any_open_imports(self) -> bool:
        with self._route_lock:
            all_routes = (*self.routes.values(), *self._staged_routes)
            return bool(self._canary_open_imports) or any(self._route_has_imports(r) for r in all_routes)

    def close_all_local_imports(self) -> tuple[bool, str]:
        """Close all local IPC imports (committed, staged, and canary) after streams have drained."""
        errors: list[str] = []
        with self._route_lock:
            all_routes = list(self.routes.values()) + list(self._staged_routes)
            canary_ptrs = list(self._canary_open_imports)
        for route in all_routes:
            if self._route_has_imports(route):
                ok, err = self._close_route_imports(route)
                if not ok:
                    errors.append(f"peer {route.peer}: {err}")
        for ptr in canary_ptrs:
            try:
                self.adapter.ipc_close_mem_handle(ptr)
                with self._route_lock:
                    self._canary_open_imports.discard(ptr)
            except Exception as err:
                errors.append(f"canary_close:{type(err).__name__}:{err}")
        return (not errors and not self.has_any_open_imports()), "; ".join(errors)

    def collective_close(
        self,
        sockets_by_peer: Mapping[int, socket.socket],
        last_generation: int,
        chain: bytes,
        *,
        drain_fn: Callable[[float], None],
        timeout: float = 60.0,
        aborted: bool = False,
    ) -> None:
        """Four-phase collective IPC shutdown: FINAL -> bounded drain -> close imports -> free exports."""
        with self._route_lock:
            if self._closed:
                # Retry freeing any previously confirmed exports whose first free attempt failed.
                retry_errors: list[str] = []
                for route in (*self.routes.values(), *self._staged_routes):
                    if self._route_has_exports(route) and route.peer in self._confirmed_closed_peers:
                        ok, err = self._destroy_local_exports(route)
                        if not ok:
                            retry_errors.append(f"peer {route.peer}: {err}")
                if retry_errors:
                    raise SameHostTransportError("P2P export free retry failed: " + "; ".join(retry_errors))
                return
            self._closed = True
        deadline = time.monotonic() + float(timeout)
        p2p_peers = self.active_p2p_peers()
        peers_confirmed_closed: set[int] = set()
        close_error: BaseException | None = None
        export_free_errors: list[str] = []
        drained = False
        chain_hex = bytes(chain).hex()

        try:
            if not aborted and not self._aborted and p2p_peers:
                # 1. Exchange FINAL(last_generation, chain) before draining to catch unequal schedules early.
                final_out = {
                    p: (MSG_FINAL, {"last_generation": int(last_generation), "chain": chain_hex}, None)
                    for p in p2p_peers
                }
                final_replies = self.wire.exchange_frames(
                    sockets_by_peer, final_out,
                    expected_types={p: (MSG_FINAL,) for p in p2p_peers},
                    timeout=max(0.5, deadline - time.monotonic()),
                )
                for p in p2p_peers:
                    _, msg, _ = final_replies[p]
                    their_gen = int(msg.get("last_generation", -1))
                    their_chain = str(msg.get("chain", ""))
                    if their_gen != int(last_generation) or their_chain != chain_hex:
                        raise SameHostTransportError(
                            f"rank {self.rank} and rank {p} disagree at P2P close "
                            f"(rounds {last_generation} vs {their_gen})"
                        )

                # 2. Bounded stream drain before closing any imported handle or event.
                drain_fn(max(0.1, deadline - time.monotonic()))
                drained = True

                # 3. Close every imported IPC handle & event once, reporting strict per-peer status.
                peer_close_ok = {p: True for p in p2p_peers}
                local_close_errors: list[str] = []
                with self._route_lock:
                    close_targets = list(self.routes.values()) + list(self._staged_routes)
                for route in close_targets:
                    if self._route_has_imports(route):
                        ok, err_text = self._close_route_imports(route)
                        if not ok:
                            if route.peer in peer_close_ok:
                                peer_close_ok[route.peer] = False
                            local_close_errors.append(f"peer {route.peer}: {err_text}")

                closed_out = {
                    p: (
                        MSG_SHUTDOWN_CLOSED,
                        {
                            "rank": self.rank,
                            "closed": bool(peer_close_ok[p]),
                            "last_generation": int(last_generation),
                            "chain": chain_hex,
                        },
                        None,
                    )
                    for p in p2p_peers
                }
                closed_replies = self.wire.exchange_frames(
                    sockets_by_peer, closed_out,
                    expected_types={p: (MSG_SHUTDOWN_CLOSED,) for p in p2p_peers},
                    timeout=max(0.5, deadline - time.monotonic()),
                )
                remote_close_errors: list[str] = []
                for p in p2p_peers:
                    _, msg, _ = closed_replies[p]
                    ack_ok = (
                        msg.get("closed") is True
                        and int(msg.get("rank", -1)) == p
                        and int(msg.get("last_generation", -1)) == int(last_generation)
                        and msg.get("chain") == chain_hex
                    )
                    if ack_ok:
                        peers_confirmed_closed.add(p)
                    else:
                        remote_close_errors.append(
                            f"peer {p}: invalid or negative shutdown ack "
                            f"(closed={msg.get('closed')!r}, gen={msg.get('last_generation')!r}, "
                            f"chain_ok={msg.get('chain') == chain_hex})"
                        )
                if local_close_errors or remote_close_errors:
                    raise SameHostTransportError(
                        "P2P import close failed during shutdown: "
                        + "; ".join(local_close_errors + remote_close_errors)
                    )
        except BaseException as err:
            close_error = err
            self.signal_abort()
        finally:
            with self._route_lock:
                self._confirmed_closed_peers.update(peers_confirmed_closed)
                all_routes = list(self.routes.values()) + list(self._staged_routes)
            has_open_imports = self.has_any_open_imports()
            # Never close an imported IPC memory or event handle while local GPU streams may still reference it.
            if has_open_imports and not drained:
                try:
                    drain_fn(min(1.0, max(0.05, deadline - time.monotonic())))
                    drained = True
                except Exception:
                    drained = False
            if drained:
                self.close_all_local_imports()
            # Only free exported memory/events when the peer confirmed SHUTDOWN_CLOSED with literal closed=True
            # and matching generation/chain, or when the route owns no exports.
            for route in all_routes:
                if route.peer in peers_confirmed_closed or not self._route_has_exports(route):
                    ok, exp_err = self._destroy_local_exports(route)
                    if not ok:
                        export_free_errors.append(f"peer {route.peer}: {exp_err}")
                with self._route_lock:
                    if route.control is not None:
                        route.control.close()
                        route.control = None
            # Disable explicit peer access only when exclusively owned and peer confirmed closed (or no live exports).
            for p, st in self.peers.items():
                peer_has_unfreed_exports = any(
                    r.peer == p and self._route_has_exports(r) for r in all_routes
                )
                if st.enabled_owned and (p in peers_confirmed_closed or not peer_has_unfreed_exports):
                    self._disable_peer_if_owned(st)

        if close_error is not None:
            if export_free_errors:
                BaseException.add_note(close_error, "export free errors: " + "; ".join(export_free_errors))
            raise close_error
        if export_free_errors:
            raise SameHostTransportError("P2P export free failed during shutdown: " + "; ".join(export_free_errors))
