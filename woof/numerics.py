"""Kernel numerics: ``fast`` (the default) or ``strict`` (the opt-in for word-for-word WRF identity).

Owner ruling 2026-10-16: strict numerics is opt-in, never the default.

Many units pin ``--fmad=false`` (and some ``--ftz=false``) in their literal compile tuples because their
column oracles grade them word for word against WRF.  Those tuples stay as written (the oracles, the kernel
manifest audit and ``GPUWM_WRF_EXACT=1`` read them); in ``fast`` mode the compile boundary drops the
no-contraction request, so NVRTC contracts multiply-adds (its own default).  Subnormal requests
(``--ftz=false``) are kept as each unit asks: the land and urban units name a physics breakage without them
(woof/core/ieee_module.py: drainage, snow branches, QSFC; urban rain clamps).  ``--use_fast_math`` is never
added, and IEEE division and square root stay NVRTC's default.

Dedicated prepared-input modules marked ``-DGPUWM_PREPARATION_IDENTITY=1`` keep
their no-contraction request in either mode: changing the preparation backend
must not change the child's SINT terrain capture. MSKF modules separately preserve
FP32 operation order for aerosol coupling because contraction changes aerosol
numbers by up to 5.7%. The aerosol-off specialization permits contraction in
fast mode. The adjoints' derivative modules, marked ``-DGPUWM_AD_NO_CONTRACTION=1``
(woof/ad/regional/families), keep it too, so a tangent-linear and its adjoint
evaluate the same primal; the forecast never loads them. Default FP64 operations use CUDA libm; strict uses software libm.

Both backends retain each unit's strict compiler options. HIP mirrors CuPy's
implicit FTZ option only at the RawModule boundary, not for direct compilation.
``GPUWM_WRF_EXACT=1`` implies strict (its own installer
then pins every unit to WRF's arithmetic). The mode is read once per process from ``GPUWM_NUMERICS``.

The boundary is applied before every compiled-image cache key is formed (CuPy's disk cache and the direct
NVRTC cache, woof/nvrtc_ptx_cache.py), so fast and strict images never share a cache entry.
"""
from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys

ENV = "GPUWM_NUMERICS"
MODES = ("fast", "strict")
DEFAULT = "fast"

STRICT_CONTROLS = ("--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")

_NO_CONTRACTION = ("--fmad=false", "-fmad=false", "--fmad=False", "-fmad=False")


def _resolve() -> str:
    if os.environ.get("GPUWM_WRF_EXACT", "0") == "1":
        return "strict"
    value = (os.environ.get(ENV) or DEFAULT).strip().lower()
    if value not in MODES:
        raise ValueError(f"{ENV} must be fast or strict, not {value!r}")
    return value


_mode: str | None = None
_final_options = ContextVar("gpuwm_final_compiler_options", default=False)


@contextmanager
def preserve_final_options():
    """Replay already-bound options without changing strict or fast policy."""
    token = _final_options.set(True)
    try:
        yield
    finally:
        _final_options.reset(token)


def mode() -> str:
    """The process's mode, read from the environment at the first compile and fixed from then on (one
    process runs one mode: a caller such as woof hex's --numerics sets ``GPUWM_NUMERICS`` before it)."""
    global _mode
    if _mode is None:
        _mode = _resolve()
    return _mode


def peek() -> str:
    """The mode this process has, or would take at its first compile, without fixing it.

    For import-time identity tables (woof.checkpoint_identity): reading mode() there fixed the
    process to the environment's mode while the root CLI built its parser, so a launch that selects
    its mode afterwards (``woof hydro run`` with ``numerics = "strict"`` in its table) was refused
    with "needs a fresh process" in a fresh process."""
    return _mode if _mode is not None else _resolve()


def select(requested: str) -> str:
    """Select at launch, or verify a mode already fixed by kernel compilation."""
    if requested not in MODES:
        raise ValueError(f"numerics must be fast or strict, not {requested!r}")
    if _mode is None:
        if os.environ.get("GPUWM_WRF_EXACT", "0") == "1" and requested != "strict":
            raise ValueError("GPUWM_WRF_EXACT=1 requires strict numerics")
        os.environ[ENV] = requested
    actual = mode()
    if actual != requested:
        raise ValueError(f"process numerics is already {actual}; requested {requested} needs a fresh process")
    return actual


def is_strict() -> bool:
    return mode() == "strict"


def strict_promised() -> bool:
    """Whether this process runs strict numerics (``GPUWM_WRF_EXACT=1`` included), asked without fixing the mode.

    For defaults settled while a configuration is read, before any kernel compiles.  Strict promises what WRF
    computes under the same namelist, so a default that departs from WRF takes WRF's value here.  An invalid
    ``GPUWM_NUMERICS`` reads as not strict: the first compile refuses it by name."""
    try:
        return peek() == "strict"
    except ValueError:
        return False


def effective_options(options) -> tuple[str, ...]:
    """Final arithmetic options, including opt-in WRF controls, before cache lookup."""
    options = tuple(options)
    if _final_options.get():
        return options
    # Prepared inputs have one arithmetic contract across CPU and CUDA.
    # A dedicated preparation module may pin that contract without changing
    # the forecast's fast mode. Keep the marker in both compiler cache keys.
    preparation_identity = "-DGPUWM_PREPARATION_IDENTITY=1" in options
    # MSKF aerosol numbers amplify contraction changes beyond the column
    # regression's 0.1% field-peak tolerance (ni_cu: 5.7%, nc_cu: 1.9%).
    # Preserve the native operation order while its default CUDA libm stays
    # fast. This marker is requested by the two MSKF modules only.
    mskf_operation_order = "-DGPUWM_MSKF_OPERATION_ORDER=1" in options
    # The large-eddy adjoint's derivative modules (woof/ad/regional/families/les) keep no contraction in fast mode:
    # with multiply-adds contracted, wrf_tke_km's tangent-linear and adjoint were 28 to 55 float64 roundings of the
    # summed terms apart on an RTX 4090 (sm_89; the model top's log-pressure extrapolation amplifies the rounding),
    # and 0.5 to 0.9 without. They run only with the adjoint attached: the forecast's own kernels are not touched.
    ad_no_contraction = "-DGPUWM_AD_NO_CONTRACTION=1" in options
    # A kernel that forms a cell's terms in the block that owns it and again in the next block over (ArWen+'s slow
    # step) keeps no contraction in fast mode: contracted, the two came out a last bit apart, so the forecast depended
    # on where its blocks began, and one 3 km domain on two cards parted from one card at the first step.
    block_edges = "-DGPUWM_BLOCK_EDGES_NO_CONTRACTION=1" in options
    # UDM (mp_physics 27) keeps no contraction in fast mode: contracted, 478 of 153,600 cells of test columns held rain
    # after an 18 s call where strict has none and 48 the other way, and the echo stood 0.15 dBZ higher on average.  A last-bit
    # nudge of the start moves 187 and 171.  Uncontracted: 58 and 75, no shift, and 3.00 ms a call for 2.93 (RTX 4090).
    # It is the drop count of warm levels (WRF's line 2371): used up whole, fused it keeps a remainder, and what rain is left
    # falls at another speed.  Rounding that product alone takes the 469 cells of a processor run to 56.
    # Deng's shallow clouds (shcu_physics 5) the same: contracted, their liquid stood 2.4 % higher on average, up in 306 of
    # the 495 cells that moved by 1e-6 kg/kg; uncontracted 141 of 311, as a nudge does (153 of 310).
    rounds_each_product = "-DGPUWM_ROUNDS_EACH_PRODUCT=1" in options
    if mode() != "strict" and not (preparation_identity or mskf_operation_order or ad_no_contraction or block_edges
                                       or rounds_each_product):
        options = tuple(option for option in options if option not in _NO_CONTRACTION)
    if os.environ.get("GPUWM_WRF_EXACT", "0") == "1":
        # The program hook applies these even to direct NVRTC. Its image
        # caches and warm-plan/pack identities must see the same controls.
        from woof.wrf_exact import effective_options as wrf_options
        options = wrf_options(options)
    return options


def receipt() -> dict:
    return {"mode": mode(), "env": ENV,
            "fast_drops": list(_NO_CONTRACTION) if mode() == "fast" else [],
            "compiler_hook_installed": bool(_STATE.get("installed"))}


_STATE: dict = {}


def _refuse_mismatched_nvrtc() -> None:
    """With PyTorch loaded, refuse by name an NVRTC of another CUDA major before CuPy's first compile.

    The first kernel a process compiles can be one of CuPy's own (a reduction while a domain's state is
    built), ahead of woof's compiler identity; this hook sees every one.  woof.nvrtc_pairing runs the
    check once and only while PyTorch is loaded.
    """
    from woof.nvrtc_pairing import refuse_mismatched_nvrtc
    refuse_mismatched_nvrtc(where="woof kernel compiler")


def install(compiler=None) -> None:
    """Apply :func:`effective_options` at CuPy's cached compile and at NVRTC's program compile.

    Idempotent. ``compiler`` is ``cupy.cuda.compiler``."""
    if compiler is None:
        from cupy.cuda import compiler
    from woof.hip_backend import install as install_hip
    install_hip(compiler)
    from woof.hip_backend import active
    if os.environ.get("GPUWM_WRF_EXACT", "0") == "1" and not active(): return
    if not (hasattr(compiler, "_compile_with_cache_cuda") and hasattr(compiler, "_NVRTCProgram")):
        return
    if getattr(compiler, "_gpuwm_numerics_fast", False):
        _STATE["installed"] = True
        return
    original_cache = compiler._compile_with_cache_cuda
    original_program = compiler._NVRTCProgram.compile
    from woof.fp32 import as_written, source_for

    @functools.wraps(original_cache)
    def cached(source, options, *args, **kwargs):
        if "torch" in sys.modules:
            _refuse_mismatched_nvrtc()
        if not _STATE.get("images_installed") and "woof.core.state" in sys.modules:
            # An engine process installs the prebuilt-image bridge at its first engine
            # kernel (woof.core.device_cache); CuPy's own kernels that building a
            # domain's state compiles before that (fill, not_equal, CUB any) bypassed it
            # and compiled at every first run (3.0.8, row 1).  Install it at the first
            # CuPy compile instead, once, and send this request through it.
            _STATE["images_installed"] = True
            from woof.core.device_cache import _install_prebuilt_images
            _install_prebuilt_images()
            outer = compiler._compile_with_cache_cuda
            if outer is not cached:
                return outer(source, options, *args, **kwargs)
        text = source_for(source, options)
        try:
            return original_cache(text, effective_options(options), *args, **kwargs)
        except Exception as error:
            text = as_written(text, error)
            if text is None:
                raise
        return original_cache(text, effective_options(options), *args, **kwargs)

    @functools.wraps(original_program)
    def program(self, options=(), log_stream=None):
        if "torch" in sys.modules:
            _refuse_mismatched_nvrtc()
        return original_program(self, effective_options(options), log_stream)

    compiler._compile_with_cache_cuda = cached
    compiler._NVRTCProgram.compile = program
    from woof.fp32 import install as install_binary32
    install_binary32(compiler)
    compiler._gpuwm_numerics_fast = True
    _STATE["installed"] = True


class _CompilerImportHook:
    """Install the fast boundary the moment ``cupy.cuda.compiler`` is imported, so a default process that
    never imports CuPy does not import it here (``import woof`` stays light)."""

    def find_spec(self, fullname, path, target=None):
        if fullname != "cupy.cuda.compiler":
            return None
        import importlib.machinery
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        loader = spec.loader

        class _Loader:
            def create_module(self, spec):
                return loader.create_module(spec)

            def exec_module(self, module):
                loader.exec_module(module)
                try:
                    install(module)
                except Exception as error:  # the strict route still runs; say so loudly
                    print(f"woof: fast numerics could not be installed ({type(error).__name__}: {error}); "
                          "this process compiles strict", file=sys.stderr, flush=True)

        spec.loader = _Loader()
        return spec


def arm() -> None:
    """Called by ``import woof``: install now if CuPy's compiler is loaded, else when it is.  Nothing is
    armed under ``GPUWM_WRF_EXACT=1`` (its own installer owns the compile boundary)."""
    if (os.environ.get("GPUWM_WRF_EXACT", "0") == "1"
            and os.environ.get('WOOF_BACKEND', 'cuda') not in ('amd', 'hip', 'rocm', 'hip-nvidia')):
        return
    module = sys.modules.get("cupy.cuda.compiler")
    if module is not None:
        install(module)
        return
    if not any(isinstance(finder, _CompilerImportHook) for finder in sys.meta_path):
        sys.meta_path.insert(0, _CompilerImportHook())
