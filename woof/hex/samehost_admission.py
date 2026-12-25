"""Read free memory for named CUDA cards before creating forecast contexts."""
from __future__ import annotations

import ctypes
import os

from .device_admission import MIB


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


#: Card memory a forecast process holds beside CuPy's pool: its CUDA context and kernel images (rank_ledger's
#: ``process_bytes``, measured). A limit on the pool leaves the run this much more than its own number.
BESIDE_THE_POOL_BYTES = 573 * MIB
_SAID: set = set()


def within_pool_limit(free: int, total: int, processes: int = 1) -> int:
    """``free`` bytes of a card, or what ``CUPY_GPU_MEMORY_LIMIT`` lets ``processes`` forecast processes take of it.

    THE BREAKAGE THIS PREVENTS (0.7.15): the limit holds CuPy's pool, where a run's arrays live, and no admission looked
    at it: a run with an empty card and a limit under its price was let on, took the full work areas, and ended with an
    out-of-memory error in its first steps instead of taking the small ones or being refused at once."""
    words = os.environ.get("CUPY_GPU_MEMORY_LIMIT", "").strip()
    try:        # CuPy's own reading: bytes, or a share of the card
        limit = int(float(words[:-1]) / 100.0 * int(total)) if words.endswith("%") else int(words or 0)
    except ValueError:
        return int(free)            # CuPy says what is wrong with it
    room = max(1, int(processes)) * (limit + BESIDE_THE_POOL_BYTES)
    if limit <= 0 or room >= int(free):
        return int(free)
    if (words, processes) not in _SAID:
        _SAID.add((words, processes))
        print(f"memory: CUPY_GPU_MEMORY_LIMIT={words} leaves this run {room / MIB:,.0f} MiB of the "
              f"{int(free) / MIB:,.0f} MiB free on the card", flush=True)
    return room


def within_pool_limits(memory, ranks=()):
    """:func:`cuda_card_memory`'s answer under the same limit. ``ranks``: the card of each process that will run there,
    for each has a pool of its own."""
    return {device: (within_pool_limit(free, total, list(ranks).count(device)), total)
            for device, (free, total) in memory.items()}


def cuda_card_memory(cp, devices):
    """Map CUDA-visible ordinals to NVML memory by UUID, even with reordered devices."""
    from .partition_p2p_ipc_v841 import CudaIpcAdapter

    for variable in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"):
        if os.environ.get(variable, "") not in ("", "0"):
            raise ValueError(f"{variable} is set; same-host admission cannot query local cards")
    count = cp.cuda.runtime.getDeviceCount()
    for device in devices:
        if device >= count:
            raise ValueError(f"device {device} is outside the visible {count} cards")
    adapter = CudaIpcAdapter(cp, 0)
    try:
        nvml = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        initialize = nvml.nvmlInit_v2
        by_uuid = nvml.nvmlDeviceGetHandleByUUID
        memory_info = nvml.nvmlDeviceGetMemoryInfo
        shutdown = nvml.nvmlShutdown
    except (OSError, AttributeError) as error:
        raise ValueError(f"cannot measure free memory on CUDA cards {','.join(map(str, devices))} before launch: "
                         f"NVML is unavailable ({error})") from error
    status = initialize()
    if status:
        raise ValueError(f"cannot measure free memory on CUDA cards {','.join(map(str, devices))} before launch: "
                         f"NVML initialization returned {status}")
    memory = {}
    try:
        for device in devices:
            properties = cp.cuda.runtime.getDeviceProperties(device)
            name = properties["name"]
            name = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
            uuid = adapter.get_device_uuid(device).removeprefix("gpu-").removeprefix("mig-")
            handle = ctypes.c_void_p()
            status = by_uuid(f"GPU-{uuid}".encode("ascii"), ctypes.byref(handle))
            if status:
                status = by_uuid(f"MIG-{uuid}".encode("ascii"), ctypes.byref(handle))
            result = _NvmlMemory()
            if status == 0:
                status = memory_info(handle, ctypes.byref(result))
            if status or result.total == 0:
                raise ValueError(f"cannot measure free memory on card {device} ({name}) before launch: "
                                 f"NVML could not read the CUDA-visible device (status {status})")
            memory[device] = (result.free, result.total)
    finally:
        shutdown()
    return memory


def split_fit_words(cards, required, memory):
    """Report the free-memory target for this exact split, rounded upward to whole MiB."""
    names = ",".join(str(card) for card in cards)
    target = (max(required.values()) + MIB - 1) // MIB
    if all(memory[card][1] >= required[card] for card in cards):
        if all(memory[card][1] >= target * MIB for card in cards):
            return f"this split fits on cards {names} with {target:,} MiB free each"
        sizes = ", ".join(f"{(required[card] + MIB - 1) // MIB:,} MiB on card {card}" for card in cards)
        return f"this split fits with {sizes} free"
    return (f"this split needs {target:,} MiB free on its largest rank's card; "
            "use larger cards or split the grid over more cards")
