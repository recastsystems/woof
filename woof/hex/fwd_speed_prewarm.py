"""Background parallel NVRTC pre-compilation for WOOF_FWD_SPEED=1 cold starts.

Overlaps CPU-only NVRTC compilation of MYNN-EDMF v6.1.1 and TEMPO v3.2.5
phase/tail modules with startup I/O (dycore-inputs, dycore-build,
physics-session, physics-initialize, F000 publish). On warm runs every disk
cubin/image already exists so each task returns in <2 ms off the main thread.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

_EXECUTOR: ThreadPoolExecutor | None = None
_FUTURES: dict[str, list[Future[Any]]] = {}


def _compile_mynn_cubin_if_missing(cc: str) -> None:
    from cupy_backends.cuda.libs import nvrtc
    from .mpasphys.rrfs import mynn_fast_v611 as mf

    source = mf._build_fast_source(hrrrv5_only=True)
    maxrreg = os.environ.get("WOOF_HEX_MYNN_FAST_MAXRREG", "128").strip()
    opts_list = [
        "--std=c++17",
        "--fmad=true",
        "--ftz=true",
        "--prec-div=false",
        "--prec-sqrt=false",
        "-DMPAS_FTZ_FALLBACK_ENABLED=0",
        "-DHEX_NUMERICS_FAST=1",
        "--ptxas-options=--split-compile=0",
        f"--gpu-architecture=sm_{cc}",
    ]
    if maxrreg and int(maxrreg) > 0:
        opts_list.append(f"--maxrregcount={int(maxrreg)}")
    options = tuple(opts_list)

    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "woof hex" / "mynn-fast"
    cache_key = hashlib.sha256((source + "|" + "|".join(options)).encode("utf-8")).hexdigest()[:24]
    cache_file = cache_dir / f"mynn_v611_hrrrv5_r_sm{cc}_{cache_key}.cubin"
    if cache_file.exists():
        return
    program = nvrtc.createProgram(source, "rrfs_mynnedmf_v611_hrrrv5_r.cu", (), ())
    try:
        nvrtc.compileProgram(program, options)
        cubin = nvrtc.getCUBIN(program)
    finally:
        nvrtc.destroyProgram(program)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_bytes(cubin)
        tmp.replace(cache_file)
    except OSError:
        pass


def _prewarm_direct_image(src: str, opts: tuple[str, ...], arch: str) -> None:
    from .cuda_backend.aot import direct_image
    direct_image(src, opts, arch)


def _find_tempo_device_math_source() -> str | None:
    xdg = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    base = xdg / "woof hex" / "physics-resources" / "releases"
    if not base.exists():
        return None
    matches = sorted(base.glob("*/v8.4.2/maths/*/mp-tempo-rrfs-maths.cuh"))
    if not matches:
        return None
    return matches[-1].read_text()


def start_background_prewarm(config: Any, layout: Any) -> None:
    """Kick off pure-CPU NVRTC precompilation in background threads under WOOF_FWD_SPEED=1."""
    global _EXECUTOR, _FUTURES
    from .turbo_controls import fwd_speed_enabled
    if not fwd_speed_enabled():
        return
    try:
        import cupy as cp
        from cupy.cuda import compiler
        cc = cp.cuda.Device().compute_capability
        arch = compiler._get_arch()
    except Exception:
        return

    tasks: list[tuple[str, Any, tuple[Any, ...]]] = []
    selectors = getattr(config, "selectors", {}) or {}
    if selectors.get("pbl") == "bl_mynnedmf":
        tasks.append(("mynn", _compile_mynn_cubin_if_missing, (cc,)))

    if selectors.get("microphysics") == "mp_tempo":
        try:
            from . import numerics as _hex_num
            if _hex_num.mode() == "fast":
                dm = _find_tempo_device_math_source()
                if dm:
                    from .mpasphys.rrfs import tempo_phase_v325 as tp325
                    from .mpasphys.rrfs import tempo_v325 as t325
                    nz = int(getattr(layout, "dimensions", {}).get("nVertLevels", 59))
                    inline = tp325.inline_mode()
                    # Correct mode applies TP4..TP7 for tempo_v325 (exact mode applies none)
                    corr_mode = os.environ.get("WOOF_HEX_FORK_CORRECTIONS", "correct").strip().lower()
                    corr = tuple(t325.CORRECTIONS) if corr_mode not in ("exact", "off", "0", "false", "none") else ()
                    opts = tp325._options()
                    s_phase = tp325.phase_source(dm, nz, inline, corr)
                    s_tail = tp325.tail_source(dm, nz, inline, corr)
                    tasks.append(("tempo", _prewarm_direct_image, (s_phase, opts, arch)))
                    tasks.append(("tempo", _prewarm_direct_image, (s_tail, opts, arch)))
        except Exception:
            pass

    if not tasks:
        return
    _EXECUTOR = ThreadPoolExecutor(max_workers=min(4, len(tasks)), thread_name_prefix="hex-fwd-prewarm")
    _FUTURES = {}
    for tag, fn, args in tasks:
        _FUTURES.setdefault(tag, []).append(_EXECUTOR.submit(fn, *args))


def wait_for(tag: str) -> None:
    """Join any in-flight background prewarm tasks for ``tag`` so we never double-compile."""
    futs = _FUTURES.pop(tag, None)
    if not futs:
        return
    for f in futs:
        try:
            f.result()
        except Exception:
            pass
