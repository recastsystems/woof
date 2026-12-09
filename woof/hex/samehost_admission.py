"""Read free memory for named CUDA cards before creating forecast contexts."""
from __future__ import annotations

import ctypes
import os

from .device_admission import MIB


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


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
