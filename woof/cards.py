# SPDX-License-Identifier: Apache-2.0
"""The NVIDIA cards in this machine, read from the driver's management library.

Nothing here starts CUDA, so the answer can be had before a run forks its workers, and in a process that must not touch
the card.  Every card in the machine is listed, whatever ``CUDA_VISIBLE_DEVICES`` says.
"""
from __future__ import annotations

import ctypes
import functools
import os
from typing import NamedTuple


class Card(NamedTuple):
    name: str
    #: The compute capability as the kernel packs spell it: ``sm_86`` for 8.6.
    architecture: str
    memory_bytes: int
    free_bytes: int = 0


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _library():
    if os.name == "nt":
        return ctypes.WinDLL("nvml.dll")
    try:
        return ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return ctypes.CDLL("/usr/lib/wsl/lib/libnvidia-ml.so.1")    # WSL keeps it outside the loader's folders


@functools.lru_cache(maxsize=1)
def installed_cards() -> tuple[Card, ...]:
    """Every readable card; empty where there is no driver, no card, or a driver that does not answer."""
    try:
        nvml = _library()
        if nvml.nvmlInit_v2():
            return ()
    except (OSError, AttributeError):
        return ()
    cards = []
    try:
        count = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)):
            return ()
        for index in range(count.value):
            device, name = ctypes.c_void_p(), ctypes.create_string_buffer(96)
            major, minor, memory = ctypes.c_int(), ctypes.c_int(), _Memory()
            if (nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(device))
                    or nvml.nvmlDeviceGetCudaComputeCapability(device, ctypes.byref(major), ctypes.byref(minor))):
                continue
            nvml.nvmlDeviceGetName(device, name, ctypes.c_uint(len(name)))
            nvml.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory))
            cards.append(Card(name.value.decode("utf-8", "replace") or "unnamed card",
                              f"sm_{major.value}{minor.value}", int(memory.total), int(memory.free)))
    except AttributeError:
        return ()
    finally:
        nvml.nvmlShutdown()
    return tuple(cards)


def driver_version() -> str | None:
    """The NVIDIA driver's version (``580.95.05``), or None when no driver answers."""
    try:
        nvml = _library()
        if nvml.nvmlInit_v2():
            return None
    except (OSError, AttributeError):
        return None
    try:
        version = ctypes.create_string_buffer(96)
        failed = nvml.nvmlSystemGetDriverVersion(version, ctypes.c_uint(len(version)))
        return None if failed else version.value.decode("utf-8", "replace") or None
    finally:
        nvml.nvmlShutdown()


def installed_architectures() -> tuple[str, ...]:
    """Each card family in this machine once, sorted; empty when no card can be read."""
    return tuple(sorted({card.architecture for card in installed_cards()}))
