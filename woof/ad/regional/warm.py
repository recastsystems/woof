# SPDX-License-Identifier: Apache-2.0
"""Compile the derivative kernels a regional window launches before it runs, side by side, and say how long it took.

THE BREAKAGE THIS PREVENTS: ``woof sensitivity`` printed a price fitted to warm kernel caches (15 s for six steps of
storm192 in single precision) and then compiled every derivative unit one after another inside the window's first
step, on a host whose processors were shared: the runs took 1,658 s and 856 s with nothing said about where the time
went.  On the four-card machine the units of a storm32 window took 280 s to compile one after another and 98 s side
by side on 16 processors (the Noah unit alone takes 97 s); read back from the kernel cache they take about a second.

Each unit is the family's own getter, so the module compiled here is the one the window then takes from the family's
cache: nothing here changes a derivative, and a unit this list does not name compiles at its first launch, as
before.  NVRTC runs outside Python's lock, so the units compile side by side on the host's processors.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

__all__ = ["units", "compile_derivatives", "host_load", "card_wait", "processors"]


def units(cfg, held=()) -> list[tuple[str, object]]:
    """(name, getter) of each derivative unit a window of ``cfg`` launches, as the families name them."""
    nz = int(cfg.nz)
    from woof.ad.regional.families.acoustic_adv import (acoustic_col_ad, acoustic_simple_ad, acoustic_uv_ad,
                                                          advection_ad, pd_advection_ad)
    from woof.ad.regional.families.diff_lbc import handlers as diff_lbc
    from woof.ad.regional.families.dycore_core import handlers as dycore
    from woof.ad.regional.families.elementwise_glue import handlers as glue
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as pbl
    from woof.ad.regional.families.rrtmgp_rad import handlers as rad
    from woof.ad.regional.families.thompson_mp import handlers as thompson
    from woof.ad.regional import precision, recorder, smag_branches
    out = [
        ("dycore", lambda: dycore._get_bwd_kernel(_first_kernel(dycore._HERE / "kernels_bwd.cu"))),
        ("advection", advection_ad._get_mod),
        ("positive-definite advection", pd_advection_ad._get_mod),
        ("acoustic", acoustic_simple_ad._get_mod),
        ("acoustic columns", lambda: acoustic_col_ad._get_mod(nz)),
        ("acoustic winds", acoustic_uv_ad._get_mod),
        ("6th-order filter and boundaries", lambda: diff_lbc._load_mod("diff6_lbc_ad.cu")),
        ("Smagorinsky", lambda: diff_lbc._load_mod("smag2d_ad.cu")),
        ("Smagorinsky branches", smag_branches._function),
        ("elementwise", glue._get_fused_ew_mod),
        ("radiation", lambda: rad._get_mod("rrtmgp_ad_kernels.cu")),
        ("radiative transfer", lambda: rad._get_mod("rrtmgp_rte_ad.cu",
                                                     (("RRTMGP_MAX_LAYERS", rad._rte_max_layers(nz + 1)),))),
        ("Thompson", thompson._get_module),
        ("surface layer", lambda: pbl._get_generated_kernel("sfclay", "sfclay_column", "ad")),
        ("Noah", lambda: pbl._get_generated_kernel("noah_column", "noah_column", "ad")),
        ("Noah diagnostics", lambda: pbl._sfcdiags_fn("noah_sfcdiags_ad")),
        ("sums", lambda: recorder._det_sum_kernel(precision.W.name == "f32")),
    ]
    ysu = tuple(h for h in ("pbl_top", "cloud_top_mixing") if h in held)
    if len(ysu) == 2:
        out.append(("YSU (held)", pbl._get_ysu_held_ad_kernel))
    else:
        out.append(("YSU", lambda: pbl._get_generated_kernel("ysu_480", "ysu_column", "ad", ysu)))
    if "limiters" in held:
        out.append(("positive-definite advection (held)", pd_advection_ad._get_held_mod))
    return out


def _double_units(precision: str) -> list[tuple[str, object]]:
    """The units a single-precision window also loads in double, for the kernels ``precision.DOUBLE_ONLY`` names."""
    from woof.ad.regional import precision as _precision
    from woof.ad.regional.families.thompson_mp import handlers as thompson
    if precision != "f32":
        return []
    getters = {"thompson_": ("Thompson (double)", thompson._get_module)}
    out = {}
    for kernel in _precision.DOUBLE_ONLY:
        prefix = next((p for p in getters if kernel.startswith(p)), None)
        if prefix is not None:
            out[prefix] = getters[prefix]
    return list(out.values())


def _first_kernel(path) -> str:
    import re
    return re.search(r'extern\s+"C"\s+__global__\s+void\s+(\w+)', path.read_text(encoding="utf-8")).group(1)


def _cache_entries() -> int:
    """How many compiled images CuPy's kernel cache holds (a compile adds one, a cache read none)."""
    folder = os.environ.get("CUPY_CACHE_DIR") or os.path.expanduser("~/.cupy/kernel_cache")   # CuPy's own rule
    try:
        return sum(1 for _ in os.scandir(folder))
    except OSError:
        return 0


def processors() -> int:
    """The processors this process may use."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def compile_derivatives(cfg, precision: str, held=(), workers: int | None = None) -> dict:
    """Compile (or read from the kernel cache) every unit of :func:`units` in ``precision``.

    Returns the wall seconds, the seconds the units took one after another, how many there are, how many were
    compiled (new images in the kernel cache) and how many ran at a time (``workers``: by default the processors
    this process may use, at most one per unit).
    """
    from woof.ad.regional import precision as _precision
    import cupy as cp
    # The arithmetic in force is one word for the whole process (precision._FORCE), read by every unit as it loads:
    # the units of one arithmetic load together, and those a single window keeps in double after them.
    phases = [(precision, units(cfg, held)), ("f64", _double_units(precision))]
    count = sum(len(todo) for _, todo in phases)
    workers = max(1, min(count, workers or processors()))
    took: dict[str, float] = {}
    device = cp.cuda.Device().id

    def one(item):
        name, getter = item
        cp.cuda.Device(device).use()            # a new thread starts on device 0, not on this process's card
        t = time.perf_counter()
        getter()
        took[name] = time.perf_counter() - t

    before = _cache_entries()
    t0 = time.perf_counter()
    for prec, todo in phases:
        if todo:
            with _precision.use(prec), ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(one, todo):
                    pass
    wall = time.perf_counter() - t0
    return {"seconds": wall, "serial_seconds": sum(took.values()), "units": count,
            "compiled": max(0, _cache_entries() - before), "workers": workers, "unit_seconds": took}


def cpu_share(seconds: float = 0.25) -> float:
    """The part of one processor this process gets: processor seconds over wall seconds of a short busy loop."""
    t0, c0 = time.perf_counter(), time.process_time()
    while time.perf_counter() - t0 < seconds:
        pass
    return min(1.0, (time.process_time() - c0) / (time.perf_counter() - t0))


def card_wait(launches: int = 200) -> float:
    """Seconds one small launch takes to come back, on average: 1e-5 on a free card, milliseconds beside other work."""
    import cupy as cp
    one = cp.zeros(1, dtype=cp.float32)
    stream = cp.cuda.get_current_stream()
    for _ in range(20):                      # the first launches compile and warm the queue
        one += 1
    stream.synchronize()
    t0 = time.perf_counter()
    for _ in range(int(launches)):
        one += 1
        stream.synchronize()
    return (time.perf_counter() - t0) / int(launches)


def host_load() -> tuple[float, int, float]:
    """(the host's 1-minute load, the host's processors, :func:`cpu_share`).

    The processors are the host's own count: ``os.cpu_count()`` follows ``PYTHON_CPU_COUNT``, which a job runner may
    set to the job's share (the four-card machine's runner sets it, so a load of 224 of 96 read as 224 of 16).
    """
    try:
        load = os.getloadavg()[0]
    except OSError:  # pragma: no cover - not on Linux
        load = 0.0
    try:
        n = int(os.sysconf("SC_NPROCESSORS_ONLN"))
    except (AttributeError, ValueError, OSError):  # pragma: no cover - not POSIX
        n = int(os.cpu_count() or 1)
    return float(load), n, cpu_share()
