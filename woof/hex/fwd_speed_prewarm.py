"""Background parallel NVRTC pre-compilation for GPUWM_FWD_SPEED=1 cold starts.

Overlaps CPU-only NVRTC compilation of MYNN-EDMF v6.1.1 and TEMPO v3.2.5
phase/tail modules with startup I/O (dycore-inputs, dycore-build,
physics-session, physics-initialize, F000 publish). On warm runs every disk
cubin/image already exists so startup skips main-thread source construction and
returns in <1 ms with zero GIL contention on dycore-inputs.
"""
from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

_EXECUTOR: ThreadPoolExecutor | None = None
_FUTURES: dict[str, list[Future[Any]]] = {}


def _prewarm_mynn(cc: str, corrections: tuple[str, ...] = ()) -> None:
    """Resolve the fast MYNN-EDMF image off the main thread: from the prebuilt pack or the run's kernel store, else NVRTC."""
    from .mpasphys.rrfs.bl_mynnedmf_v611 import CORRECTIONS, TRIALS
    from .mpasphys.rrfs.mynn_fast_v611 import fast_image

    fast_image(cc, corrections=tuple(sorted(set(corrections) & {*CORRECTIONS, *TRIALS})))


def _find_tempo_device_math_source() -> str | None:
    from .assets import user_cache_home
    base = user_cache_home() / "physics-resources" / "releases"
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

    direct_cache_dir = _engine_direct_nvrtc_dir()
    force_warm = os.environ.get("WOOF_HEX_PREWARM_ALWAYS", "0") == "1"

    tasks: list[tuple[str, Any, tuple[Any, ...]]] = []
    selectors = getattr(config, "selectors", {}) or {}
    if selectors.get("pbl") == "bl_mynnedmf":
        # The kernel store or the pack serves it in a warm process; mynn_fast_v611._compile_entry waits for this task.
        tasks.append(("mynn", _prewarm_mynn, (cc, tuple(getattr(config, "corrections", None) or ()))))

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
