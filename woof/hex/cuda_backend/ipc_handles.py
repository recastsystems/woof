# SPDX-License-Identifier: Apache-2.0
"""Open another process's CUDA IPC handle on every CuPy release.

THE BREAKAGE THIS PREVENTS (CuPy 14.3.0): ``cupy.cuda.runtime.ipcOpenMemHandle`` and ``ipcOpenEventHandle`` copy the
64 handle bytes one by one into C ``char``, which is signed on x86, and any byte over 127 raises ``OverflowError:
value too large to convert to char``.  A memory handle holds several such bytes, so CuPy could not open the handles
its own ``ipcGetMemHandle`` returns.  With two or more rank processes on one card, every rank but the first stopped
where it maps TEMPO's lookup tables (:mod:`woof.hex.device_share`), and the card-to-card halo exchange
(:mod:`woof.hex.partition_p2p_ipc_v841`) fell back to copies through host memory on every link.

The CUDA driver takes the handle as a 64-byte structure, so the handle is given to the driver itself.  The runtime
API is a layer over the same driver: the pointer and the event it returns are the ones CuPy uses and closes.  Where
no CUDA driver library loads (a ROCm build of CuPy), CuPy's own call is used.
"""
from __future__ import annotations

import ctypes
import sys

HANDLE_BYTES = 64
#: CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS, the only flag cuIpcOpenMemHandle takes.
LAZY_PEER_ACCESS = 0x1


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * HANDLE_BYTES)]


_DRIVER = None


def _driver():
    """The CUDA driver library, or None where there is none."""
    global _DRIVER
    if _DRIVER is None:
        try:
            library = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
            memory, event = library.cuIpcOpenMemHandle_v2, library.cuIpcOpenEventHandle
        except (OSError, AttributeError):
            _DRIVER = False
            return None
        memory.argtypes = [ctypes.POINTER(ctypes.c_uint64), _Handle, ctypes.c_uint]
        event.argtypes = [ctypes.POINTER(ctypes.c_void_p), _Handle]
        memory.restype = event.restype = ctypes.c_int
        _DRIVER = library
    return _DRIVER or None


def _handle(handle: bytes) -> _Handle:
    handle = bytes(handle)
    if len(handle) != HANDLE_BYTES:
        raise ValueError(f"a CUDA IPC handle has {HANDLE_BYTES} bytes, this one {len(handle)}")
    return _Handle((ctypes.c_ubyte * HANDLE_BYTES).from_buffer_copy(handle))


def _on_cuda(cp) -> bool:
    return not bool(getattr(cp.cuda.runtime, "is_hip", False))


def _check(library, status: int, call: str) -> None:
    if status:
        name = ctypes.c_char_p()
        library.cuGetErrorName(status, ctypes.byref(name))
        raise RuntimeError(f"{call} returned {(name.value or b'an unknown error').decode()} ({status})")


def open_memory(cp, handle: bytes, flags: int = LAZY_PEER_ACCESS) -> int:
    """The address, on the current card, of the memory another process exported as ``handle``."""
    library = _driver() if _on_cuda(cp) else None
    if library is None:
        return int(cp.cuda.runtime.ipcOpenMemHandle(bytes(handle), int(flags)))
    # A runtime call first: it makes the card's context current on this thread, which the driver call needs.
    cp.cuda.runtime.memGetInfo()
    pointer = ctypes.c_uint64()
    _check(library, library.cuIpcOpenMemHandle_v2(ctypes.byref(pointer), _handle(handle), int(flags)),
           "cuIpcOpenMemHandle")
    return int(pointer.value)


def open_event(cp, handle: bytes) -> int:
    """The event another process exported as ``handle``, opened on the current card."""
    library = _driver() if _on_cuda(cp) else None
    if library is None:
        return int(cp.cuda.runtime.ipcOpenEventHandle(bytes(handle)))
    cp.cuda.runtime.memGetInfo()
    event = ctypes.c_void_p()
    _check(library, library.cuIpcOpenEventHandle(ctypes.byref(event), _handle(handle)), "cuIpcOpenEventHandle")
    return int(event.value)
