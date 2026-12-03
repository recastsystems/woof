"""Background parallel NVRTC pre-compilation for GPUWM_FWD_SPEED=1 cold starts.

Overlaps CPU-only NVRTC compilation of MYNN-EDMF v6.1.1 and TEMPO v3.2.5
phase/tail modules with startup I/O (dycore-inputs, dycore-build,
physics-session, physics-initialize, F000 publish). On warm runs every disk
cubin/image already exists so startup skips main-thread source construction and
returns in <1 ms with zero GIL contention on dycore-inputs.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

_EXECUTOR: ThreadPoolExecutor | None = None
_FUTURES: dict[str, list[Future[Any]]] = {}


def _mynn_cache_file(cc: str) -> tuple[str, tuple[str, ...], Path]:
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
    return source, options, cache_dir / f"mynn_v611_hrrrv5_r_sm{cc}_{cache_key}.cubin"


def _compile_mynn_cubin_if_missing(cc: str) -> None:
    from cupy_backends.cuda.libs import nvrtc

    source, options, cache_file = _mynn_cache_file(cc)
    if cache_file.exists():
        return
    program = nvrtc.createProgram(source, "rrfs_mynnedmf_v611_hrrrv5_r.cu", (), ())
    try:
        nvrtc.compileProgram(program, options)
        cubin = nvrtc.getCUBIN(program)
    finally:
        nvrtc.destroyProgram(program)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_bytes(cubin)
        tmp.replace(cache_file)
    except OSError:
        pass


def _find_tempo_device_math_source() -> str | None:
    xdg = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    base = xdg / "woof hex" / "physics-resources" / "releases"
    if not base.exists():
        return None
    matches = sorted(base.glob("*/v8.4.2/maths/*/mp-tempo-rrfs-maths.cuh"))
    if not matches:
        return None
    return matches[-1].read_text()


def _prewarm_tempo_kind(kind: str, nz: int, arch: str) -> None:
    """Build and compile one TEMPO v3.2.5 image (phase or tail) off the main thread."""
    from .cuda_backend.aot import direct_image
    from .mpasphys.rrfs import tempo_phase_v325 as tp325
    from .mpasphys.rrfs import tempo_v325 as t325

    dm = _find_tempo_device_math_source()
    if not dm:
        return
    inline = tp325.inline_mode()
    corr_mode = os.environ.get("WOOF_HEX_FORK_CORRECTIONS", "correct").strip().lower()
    corr = tuple(t325.CORRECTIONS) if corr_mode not in ("exact", "off", "0", "false", "none") else ()
    opts = tp325._options()
    src = tp325.phase_source(dm, nz, inline, corr) if kind == "phase" else tp325.tail_source(dm, nz, inline, corr)
    direct_image(src, opts, arch)


def _engine_direct_nvrtc_dir() -> Path:
    """Resolve the active engine direct-NVRTC cache directory (``gpuwm-direct-nvrtc``)."""
    try:
        from woof.kernel_compile_notice import cupy_kernel_cache_dir
        return Path(cupy_kernel_cache_dir()) / "gpuwm-direct-nvrtc"
    except Exception:
        base = os.environ.get("CUPY_CACHE_DIR", str(Path.home() / ".cupy" / "kernel_cache"))
        return Path(base) / "gpuwm-direct-nvrtc"


def _has_at_least(cache_dir: Path, pattern: str, minimum: int = 1) -> bool:
    if not cache_dir.is_dir():
        return False
    count = 0
    try:
        for _ in cache_dir.glob(pattern):
            count += 1
            if count >= minimum:
                return True
    except OSError:
        return False
    return False


def start_background_prewarm(config: Any, layout: Any) -> None:
    """Kick off pure-CPU NVRTC precompilation in background threads under GPUWM_FWD_SPEED=1."""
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

    xdg = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    mynn_cache_dir = xdg / "woof hex" / "mynn-fast"
    direct_cache_dir = _engine_direct_nvrtc_dir()
    force_warm = os.environ.get("WOOF_HEX_PREWARM_ALWAYS", "0") == "1"

    tasks: list[tuple[str, Any, tuple[Any, ...]]] = []
    selectors = getattr(config, "selectors", {}) or {}
    if selectors.get("pbl") == "bl_mynnedmf":
        # Cold-start prewarm; warm cache hits exact key on first use inside mynn_fast_v611._compile_entry.
        if force_warm or not _has_at_least(mynn_cache_dir, f"mynn_v611_hrrrv5_r_sm{cc}_*.cubin", 1):
            tasks.append(("mynn", _compile_mynn_cubin_if_missing, (cc,)))

    if selectors.get("microphysics") == "mp_tempo":
        try:
            from . import numerics as _hex_num
            if _hex_num.mode() == "fast":
                # Cold-start prewarm; warm cache has phase + tail *.image files in gpuwm-direct-nvrtc/.
                if force_warm or not _has_at_least(direct_cache_dir, "*.image", 2):
                    nz = int(getattr(layout, "dimensions", {}).get("nVertLevels", 59))
                    tasks.append(("tempo", _prewarm_tempo_kind, ("phase", nz, arch)))
                    tasks.append(("tempo", _prewarm_tempo_kind, ("tail", nz, arch)))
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
