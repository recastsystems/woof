"""Direct NVRTC route with fast defaults and strict proof options."""
from __future__ import annotations
from types import SimpleNamespace
import re
from woof.core.device_cache import cuda_cache

def module_recipe_no_ftz(name, defines=()):
    """The identical source/options request for runtime and CPU-only AOT builds."""
    from woof.core.kernels import module_source
    from woof.wrf_exact import ENABLED, effective_options
    for key, value in defines:
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is None or type(value) is not int or value < 1:
            raise ValueError("kernel defines must be uppercase names and positive integers")
    from woof.core.kernels import lift_in_file_limits
    source = ("".join(f"#define {key} {value}\n" for key,value in defines)
              + lift_in_file_limits(module_source(name), defines))
    if name in {"mskf", "mskf_aerosol_replay"}:
        from woof.core.kernels import module_options
        options = module_options(name)
        from woof.numerics import is_strict
        if (name == "mskf" and ("GPUWM_MSKF_NO_AEROSOL", 1) in defines
                and not is_strict()):
            # The contraction restriction protects aerosol number moments.
            # The aerosol-off specialization uses normal fast arithmetic.
            options = tuple(option for option in options if option not in
                            ("--fmad=false", "-DGPUWM_MSKF_OPERATION_ORDER=1"))
    else:
        options = ("-std=c++17", "--fmad=true", "--ftz=true")
    if ENABLED:
        options = effective_options(options)
    return source, options


# The arithmetic mode (WOOF_REGIONAL_FAST_LIBM) is resolved ONCE per call and
# is part of both cache keys, and the compile runs with that mode bound.  The
# breakage this prevents (Track 6 audit R3, P1-1/P1-2): the module and function
# caches here were keyed on (name, defines) only, so morrison_aero /
# morrison_aero_refl handed out whichever arithmetic was compiled first, and an
# environment flip between the cache lookup and module_source() sent the other
# mode's source to the compiler.  With the switch off the source, options and
# manifest key are byte-identical to before.
def _fast_libm_mode(name):
    from woof.core.kernels import _resolve_fast_libm
    return _resolve_fast_libm(name)


def _bound_fast_libm(use_fast):
    from contextlib import contextmanager
    from woof.core.kernels import _CAPTURED_FAST_LIBM

    @contextmanager
    def _cm():
        token = _CAPTURED_FAST_LIBM.set(bool(use_fast))
        try:
            yield
        finally:
            _CAPTURED_FAST_LIBM.reset(token)
    return _cm()


@cuda_cache(maxsize=None)
def _load_module_no_ftz_mode(name, defines, fast_libm):
    with _bound_fast_libm(fast_libm):
        return _compile_module_no_ftz(name, defines, fast_libm)


def load_module_no_ftz(name, defines=()):
    return _load_module_no_ftz_mode(name, defines, _fast_libm_mode(name))


def _compile_module_no_ftz(name, defines, fast_libm):
    import cupy as cp
    from woof.core.kernels import MODULE_KEY_ROOT, _manifest_module_key
    from woof.nvrtc_ptx_cache import compile_using_nvrtc
    from woof.certify.kernel_manifest import record_module
    source, options = module_recipe_no_ftz(name, defines)
    image, _ = compile_using_nvrtc(source, options, None, name + ".cu")
    module = cp.cuda.function.Module()
    module.load(image.encode() if isinstance(image,str) else image)
    tier = ",".join(f"{key}={value}" for key,value in defines)
    key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}[{tier}]", name, fast_libm=fast_libm)
    # This is the image passed to Module.load, including cached images.
    record_module(key, source=source, options=options,
                  module=SimpleNamespace(**{"cubin" if isinstance(image,bytes) and image.startswith(b"\x7fELF") else "ptx":image}))
    return module

@cuda_cache(maxsize=None)
def _get_kernel_no_ftz_mode(name, symbol, defines, fast_libm):
    return _load_module_no_ftz_mode(name, defines, fast_libm).get_function(symbol)


def get_kernel_no_ftz(name, symbol, defines=()):
    return _get_kernel_no_ftz_mode(name, symbol, defines, _fast_libm_mode(name))


def _load_module_no_ftz_uncached(name, defines=()):
    """The uncached factory (prewarm compiles through it): one mode, bound for the compile."""
    use_fast = _fast_libm_mode(name)
    with _bound_fast_libm(use_fast):
        return _compile_module_no_ftz(name, defines, use_fast)


def _get_kernel_no_ftz_uncached(name, symbol, defines=()):
    return _load_module_no_ftz_uncached(name, defines).get_function(symbol)


def _clear_both():
    _get_kernel_no_ftz_mode.cache_clear()
    _load_module_no_ftz_mode.cache_clear()


for _public, _cached, _raw in ((load_module_no_ftz, _load_module_no_ftz_mode, _load_module_no_ftz_uncached),
                               (get_kernel_no_ftz, _get_kernel_no_ftz_mode, _get_kernel_no_ftz_uncached)):
    _public.__wrapped__ = _raw
    _public.cache_clear = _clear_both
    _public.cache_info = _cached.cache_info
    _public.cuda_cache_parameters = dict(_cached.cuda_cache_parameters)
del _public, _cached, _raw
