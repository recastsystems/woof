"""CUDA wrapper for the Noah-MP ENERGY assembly.

One thread per column.  The device layout is the flat slot layout declared in
``kernels/noahmp_energy.cu``; the host packs it straight out of
``woof/data/noahmp/oracle/noahmp-energy.csv``, so the fixture is replayed slot
for slot with no repacking on either side.

Scope, stated once so it is not overclaimed elsewhere: this kernel is
**ENERGY's own arithmetic**, not the whole column.  The six subsystems ENERGY
composes each have a device port in a sibling ``.cu`` already, and running them
inside this kernel is blocked by three things in other lanes' files -- three
copies of the device glibc libm with the same symbol names, ``TSNOSOI``/
``PHASECHANGE`` exposed only as ``__global__`` entry points, and per-lane flat
fixture packings in place of physical argument lists.  Their results are
therefore fed in from the same pinned fixture.  See the kernel's header comment.

``noahmp_energy.cu`` is compiled **after** ``noahmp_leaves.cu``: ENERGY needs
glibc 2.39's ``powf`` and ``expf`` on the device, and there must be exactly one
transcription of those in the tree.  ``expm1f``/``tanhf`` are new here because
ENERGY's ``FSNO`` is the only ``TANH`` in Noah-MP.

The stand-alone ENERGY assembly is also a validation surface; ENERGY's helpers
are reachable in the runtime libm-slab composition. Both translation units are
included conservatively in scheme-4 pricing. Admission requires target-bound
frame evidence, independently of these kernels' numerical parity gates.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from woof.core.noahmp_kernel_sources import (
    DEFAULT_OPTIONS, compile_runtime_unit, runtime_unit)

NSOIL = 4
N_IN = 67
N_INT = 2
N_OUT = 27
_THREADS = 64

#: Input slot names, in device order.  Mirrors the ``E_*`` defines in the .cu.
IN_SLOTS = (
    "UU", "VV", "ELAI", "ESAI", "SNOWH", "SNEQV", "TG", "TV", "SFCPRS",
    "LWDN", "FVEG", "ZREF", "DT", "ACC_SSOIL",
    "MFSNO", "SCFFAC", "Z0SNO", "Z0MVT", "HVT", "EG", "SNOW_EMIS",
) + tuple(f"SH2O_{k}" for k in range(1, NSOIL + 1)) \
  + tuple(f"SMCWLT_{k}" for k in range(1, NSOIL + 1)) \
  + tuple(f"SMCREF_{k}" for k in range(1, NSOIL + 1)) \
  + tuple(f"DZSNSO_{k}" for k in range(1, NSOIL + 1)) \
  + tuple(f"ZSOIL_{k}" for k in range(1, NSOIL + 1)) \
  + ("IRC", "IRG", "IRB", "SHC", "SHG", "SHB", "EVC", "EVG", "EVB", "TR",
     "GHV", "GHB", "TGV", "TGB", "T2MV", "T2MB", "CHV", "CHB", "EAH",
     "QSFC", "Q2V", "Q2B", "PAHV", "PAHG", "PAHB", "TV_POST")

#: Output slot names, in device order.  Mirrors the ``O_*`` defines.
OUT_SLOTS = (
    ("FSNO", "Z0WRF", "BTRAN")
    + tuple(f"BTRANI_{k}" for k in range(1, NSOIL + 1))
    + ("LATHEAV", "LATHEAG", "FROZEN_CANOPY", "FROZEN_GROUND",
       "FIRA", "FSH", "FGEV", "SSOIL", "FCEV", "FCTR", "PAH", "TG", "T2M",
       "TS", "CH", "Q1", "Q2E", "EMISSI", "TRAD", "ACC_SSOIL")
)

assert len(IN_SLOTS) == N_IN, (len(IN_SLOTS), N_IN)
assert len(OUT_SLOTS) == N_OUT, (len(OUT_SLOTS), N_OUT)


def energy_source() -> str:
    """The exact translation unit the ENERGY kernels are compiled from."""
    return runtime_unit("noahmp_energy").source


def _current_device() -> int:
    """The card a compiled module must be loaded on: the current one.

    ``compile_runtime_unit`` loads its image with ``cupy.cuda.function.Module``
    into the CURRENT context only, so a module cached per process and reused
    on a second card hands that card the first card's function handles
    (CUDA_ERROR_INVALID_HANDLE at the first launch; the two-card HRRR start,
    2026-10-16).  The device is therefore part of every module cache key.
    """
    import cupy as cp

    return cp.cuda.runtime.getDevice()


@lru_cache(maxsize=None)
def _module(device: int, options: tuple[str, ...], fast_libm: bool = False):
    return compile_runtime_unit(
        "noahmp_energy", module_key="woof.core.noahmp_energy_gpu:energy",
        options=options, fast_libm=fast_libm)


def energy_module(options: tuple[str, ...] = DEFAULT_OPTIONS):
    """Compile (once per option set) the composed ENERGY translation unit."""
    from woof.core import regional_speed
    return _module(_current_device(), tuple(options), regional_speed.fast_libm_enabled())


def evaluate_energy(x, ix):
    """Run the ENERGY assembly kernel over a batch of columns.

    ``x`` is ``(ncolumn, N_IN)`` FP32, ``ix`` is ``(ncolumn, N_INT)`` int32.
    Returns a host array of shape ``(ncolumn, N_OUT)``, FP32.
    """
    import cupy as cp

    host_x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    host_ix = np.ascontiguousarray(np.asarray(ix, dtype=np.int32))
    if host_x.ndim != 2 or host_x.shape[1] != N_IN:
        raise ValueError(f"expected x with shape (n, {N_IN}), got {host_x.shape}")
    ncolumn = host_x.shape[0]
    if host_ix.shape != (ncolumn, N_INT):
        raise ValueError(
            f"expected ix with shape ({ncolumn}, {N_INT}), got {host_ix.shape}")

    device_y = cp.zeros((ncolumn, N_OUT), dtype=cp.float32)
    kernel = energy_module().get_function("noahmp_energy_assembly")
    blocks = (ncolumn + _THREADS - 1) // _THREADS
    kernel((blocks,), (_THREADS,),
           (cp.asarray(host_x), cp.asarray(host_ix), device_y,
            np.int32(ncolumn)))
    return cp.asnumpy(device_y)


def evaluate_tanhf(x):
    """Device ``tanhf``/``expm1f`` over a batch, for the libm parity probe."""
    import cupy as cp

    host_x = np.ascontiguousarray(np.asarray(x, dtype=np.float32).ravel())
    n = host_x.size
    tanh_out = cp.zeros(n, dtype=cp.float32)
    expm1_out = cp.zeros(n, dtype=cp.float32)
    kernel = energy_module().get_function("noahmp_energy_tanhf_probe")
    blocks = (n + _THREADS - 1) // _THREADS
    kernel((blocks,), (_THREADS,),
           (cp.asarray(host_x), tanh_out, expm1_out, np.int32(n)))
    return cp.asnumpy(tanh_out), cp.asnumpy(expm1_out)
