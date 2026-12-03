"""CUDA wrappers for the Noah-MP driver cold start.

One thread per column.  The device layout is the flat slot layout documented
at the top of ``woof/core/kernels/noahmp_driver.cu``; :data:`SI_IN`,
:data:`SI_OUT`, :data:`NI_IX`, :data:`NI_IN` and :data:`NI_OUT` are the only
statement of it, so a caller and the acceptance gate cannot disagree about
where a field lives.

These wrappers are the runtime path.  ``sf_surface_physics=4`` dispatches
(``woof/core/physics.py``'s scheme table) and
:func:`woof.core.noahmp_runtime.cold_start_on_device` drives
``noahmp_driver_noahmp_init`` over the whole grid once, before the first
step, on every default Noah-MP run; ``woof/core/preflight.py`` prices this
translation unit into the scheme-4 compile inventory.  Until 2026-08-18 that
last sentence was the only true one -- the kernel was compiled on every run
and launched by nothing but ``tests/test_noahmp_driver_cuda.py``, while the
cold start took the CPython transcription column by column.

``noahmp_driver.cu`` is compiled **after** ``noahmp_leaves.cu``.  The
supercooled-liquid guess at 2095-2096 needs glibc 2.39's ``powf`` on the
device, and there must be exactly one transcription of it: two copies could
drift and only one of them would be audited against ``glibc-libm-fp32.csv``.
Composing the two sources rather than duplicating the tables keeps that single
copy.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from woof.core.noahmp_kernel_sources import (
    DEFAULT_OPTIONS, compile_runtime_unit, runtime_unit)

__all__ = [
    "NSNOW",
    "NSOIL_MAX",
    "NLAY_MAX",
    "SI_IX_STRIDE",
    "SI_IN_STRIDE",
    "SI_OUT_STRIDE",
    "NI_IX_STRIDE",
    "NI_IN_STRIDE",
    "NI_OUT_STRIDE",
    "SI_IN",
    "SI_OUT",
    "NI_IX",
    "NI_IN",
    "NI_OUT",
    "driver_source",
    "driver_module",
    "run_snow_init",
    "run_noahmp_init",
]

NSNOW = 3
NSOIL_MAX = 9
NLAY_MAX = NSNOW + NSOIL_MAX

_THREADS = 64

# --- SNOW_INIT slots -------------------------------------------------------
SI_IX_STRIDE = 2
SI_IX = {"nsnow": 0, "nsoil": 1}

SI_IN = {
    "swe": 0,
    "tgxy": 1,
    "snodep": 2,
    "zsoil": 3,
    "zsnsoxy": 3 + NSOIL_MAX,
    "tsnoxy": 3 + NSOIL_MAX + NLAY_MAX,
    "snicexy": 3 + NSOIL_MAX + NLAY_MAX + NSNOW,
    "snliqxy": 3 + NSOIL_MAX + NLAY_MAX + 2 * NSNOW,
}
SI_IN_STRIDE = 3 + NSOIL_MAX + NLAY_MAX + 3 * NSNOW

SI_OUT = {
    "isnowxy": 0,
    "zsnsoxy": 1,
    "tsnoxy": 1 + NLAY_MAX,
    "snicexy": 1 + NLAY_MAX + NSNOW,
    "snliqxy": 1 + NLAY_MAX + 2 * NSNOW,
}
SI_OUT_STRIDE = 1 + NLAY_MAX + 3 * NSNOW

# --- NOAHMP_INIT slots -----------------------------------------------------
NI_IX = {
    "nsoil": 0, "nsnow": 1, "fndsnowh": 2, "vegtyp": 3, "cropcat": 4,
    "sf_urban_physics": 5, "isice": 6, "isurban": 7, "iswater": 8,
    "isbarren": 9, "lcz": 10,
}
NI_IX_STRIDE = 10 + 11

NI_IN = {
    "xice": 0, "tsk": 1, "lai": 2, "bexp": 3, "smcmax": 4, "psisat": 5,
    "sla": 6, "sla_natural": 7, "snow": 8, "snowh": 9,
    "dzs": 10,
    "tslb": 10 + NSOIL_MAX,
    "smois": 10 + 2 * NSOIL_MAX,
    "zsnsoxy": 10 + 3 * NSOIL_MAX,
    "tsnoxy": 10 + 3 * NSOIL_MAX + NLAY_MAX,
    "snicexy": 10 + 3 * NSOIL_MAX + NLAY_MAX + NSNOW,
    "snliqxy": 10 + 3 * NSOIL_MAX + NLAY_MAX + 2 * NSNOW,
}
NI_IN_STRIDE = 10 + 3 * NSOIL_MAX + NLAY_MAX + 3 * NSNOW

_NI_SCALAR_OUT = (
    "snow", "snowh", "canwat", "tv", "tg", "canice", "canliq", "eah", "tah",
    "cm", "ch", "fwet", "sneqvo", "albold", "qsnow", "qrain", "wslake",
    "zwt", "wa", "wt", "lai", "xsai", "lfmass", "rtmass", "stmass", "wood",
    "stblcp", "fastcp", "grain", "gdd", "t2mv", "t2mb", "chstar", "qtdrain",
    "isnow", "cropcat",
)
NI_OUT = {name: i for i, name in enumerate(_NI_SCALAR_OUT)}
_base = len(_NI_SCALAR_OUT)
NI_OUT.update({
    "tslb": _base,
    "smois": _base + NSOIL_MAX,
    "sh2o": _base + 2 * NSOIL_MAX,
    "zsoil": _base + 3 * NSOIL_MAX,
    "zsnso": _base + 4 * NSOIL_MAX,
    "tsno": _base + 4 * NSOIL_MAX + NLAY_MAX,
    "snice": _base + 4 * NSOIL_MAX + NLAY_MAX + NSNOW,
    "snliq": _base + 4 * NSOIL_MAX + NLAY_MAX + 2 * NSNOW,
})
NI_OUT_STRIDE = _base + 4 * NSOIL_MAX + NLAY_MAX + 3 * NSNOW


def driver_source() -> str:
    """The exact translation unit the driver kernels are compiled from."""
    return runtime_unit("noahmp_driver").source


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
def _module(device: int, options: tuple[str, ...], source: str | None, fast_libm: bool = False):
    return compile_runtime_unit(
        "noahmp_driver",
        module_key="woof.core.noahmp_driver_gpu:driver"
        + ("" if source is None else "(substituted-source)"),
        options=options, source=source, fast_libm=fast_libm)


def driver_module(options: tuple[str, ...] = DEFAULT_OPTIONS,
                  source: str | None = None):
    """Compile (once per option set) the composed driver translation unit.

    ``source`` exists so a negative control can compile a perturbed copy and
    show the gate can fail; leave it ``None`` for the real thing.
    """
    from woof.core import regional_speed
    fast_libm = (False if source is not None else regional_speed.fast_libm_enabled())
    return _module(_current_device(), tuple(options), source, fast_libm)


def _launch(name, host_x, host_ix, out_stride, module):
    import cupy as cp

    ncase = host_x.shape[0]
    device_x = cp.asarray(np.ascontiguousarray(host_x, dtype=np.float32))
    device_ix = cp.asarray(np.ascontiguousarray(host_ix, dtype=np.int32))
    device_y = cp.zeros((ncase, out_stride), dtype=cp.float32)
    kernel = (module or driver_module()).get_function(name)
    blocks = (ncase + _THREADS - 1) // _THREADS
    kernel((blocks,), (_THREADS,),
           (device_x, device_ix, device_y, np.int32(ncase)))
    return device_y


def run_snow_init(x, ix, module=None):
    """Run ``SNOW_INIT`` over a batch of columns.

    ``x`` is ``(ncase, SI_IN_STRIDE)`` FP32 and ``ix`` is
    ``(ncase, SI_IX_STRIDE)`` int32.  Returns ``(ncase, SI_OUT_STRIDE)`` FP32.
    """
    host_x = np.asarray(x, dtype=np.float32)
    host_ix = np.asarray(ix, dtype=np.int32)
    if host_x.ndim != 2 or host_x.shape[1] != SI_IN_STRIDE:
        raise ValueError(f"x must be (ncase, {SI_IN_STRIDE}), got "
                         f"{host_x.shape}")
    if host_ix.shape != (host_x.shape[0], SI_IX_STRIDE):
        raise ValueError(f"ix must be ({host_x.shape[0]}, {SI_IX_STRIDE}), "
                         f"got {host_ix.shape}")
    return _launch("noahmp_driver_snow_init", host_x, host_ix, SI_OUT_STRIDE,
                   module)


def run_noahmp_init(x, ix, module=None):
    """Run ``NOAHMP_INIT`` over a batch of columns.

    ``x`` is ``(ncase, NI_IN_STRIDE)`` FP32 and ``ix`` is
    ``(ncase, NI_IX_STRIDE)`` int32.  Returns ``(ncase, NI_OUT_STRIDE)`` FP32.
    """
    host_x = np.asarray(x, dtype=np.float32)
    host_ix = np.asarray(ix, dtype=np.int32)
    if host_x.ndim != 2 or host_x.shape[1] != NI_IN_STRIDE:
        raise ValueError(f"x must be (ncase, {NI_IN_STRIDE}), got "
                         f"{host_x.shape}")
    if host_ix.shape != (host_x.shape[0], NI_IX_STRIDE):
        raise ValueError(f"ix must be ({host_x.shape[0]}, {NI_IX_STRIDE}), "
                         f"got {host_ix.shape}")
    return _launch("noahmp_driver_noahmp_init", host_x, host_ix,
                   NI_OUT_STRIDE, module)
