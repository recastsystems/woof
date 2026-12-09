"""Fast physics units composed and compiled outside the shared kernel loader (3.0.12).

The fast forms of Grell-Freitas, Tiedtke (``cu_physics = 6``) and WSM6
(WOOF_REGIONAL_FAST_LIBM) and of RRTMGP's solver and McICA units (GPUWM_RRTMG_FAST) are
the loader's own composition of the unit -- with fast libm where the unit takes it --
with the unit's fast form laid over it from kernels/fast/<file>.diff
(:func:`woof.core.regional_speed.apply_fast_diff`).  They are composed and compiled
here, not in woof.core.kernels, whose bytes the strict word proofs' receipts pin; the
ordinary units, their cache entries and their manifest rows are untouched.  MYNN's fast
form needs no unit of its own: the loader's fast-libm hook for MYNN
(regional_speed.rewrite_mynn_pbl_fast_libm) lays it over the ordinary unit.

Each unit compiles once per card, define tier and switch, under a manifest key of its own
(``...:physics_fast``), through the loader's route for the ordinary unit's options, except
that WSM6's no-FMA request (which serves its WRF column oracle, graded on the ordinary build
only) is dropped.
"""
from __future__ import annotations

import threading

#: Unit -> the files whose fast forms are laid over its composed source, and the switch.
FAST_UNITS = {
    "gf": (("gf.cu",), "fast_libm"),
    "tiedtke": (("tiedtke.cu", "tiedtke_support.cuh"), "fast_libm"),
    "wsm6": (("wsm6.cu",), "fast_libm"),
    "rrtmgp_rte": (("rrtmgp_rte_default.cu",), "rrtmg_fast"),
    "rrtmgp_mcica": (("rrtmgp_mcica.cu",), "rrtmg_fast"),
}

#: Units whose fast build may contract multiply-adds although the ordinary build may not.
CONTRACTING = frozenset({"wsm6"})

_MODULES: dict = {}
_LOCK = threading.Lock()


def unit_source(name: str, defines: tuple[tuple[str, int], ...] = ()) -> str:
    """The exact source the fast ``name`` compiles from, for ``defines``."""
    from woof.core import kernels, regional_speed
    files, switch = FAST_UNITS[name]
    fast_libm = switch == "fast_libm"
    if defines:
        source = kernels.module_source_int_defines(name, tuple(defines), fast_libm=fast_libm)
    else:
        source = kernels.module_source(name, fast_libm=fast_libm)
    for file_name in files:
        source = regional_speed.apply_fast_diff(file_name, source)
    if defines:
        # Prepend defines ahead of inlined support headers (e.g. tiedtke_support.cuh),
        # because module_source_int_defines inserts them only before the main .cu body.
        prefix = "".join(
            f"#ifndef {k}\n#define {k} {int(v)}\n#endif\n" for k, v in defines
        )
        source = prefix + source
    return source


def _options(name: str) -> tuple[str, ...]:
    from woof.core import kernels
    options = tuple(kernels.module_options(name))
    if name in CONTRACTING:
        options = tuple(option for option in options if option != "--fmad=false")
    return options


def load_module(name: str, defines: tuple[tuple[str, int], ...] = ()):
    """The fast ``name`` module for ``defines`` on the current card (compiled once)."""
    import cupy as cp
    from woof.core import kernels
    defines = tuple((str(k), int(v)) for k, v in defines)
    key = (name, defines, int(cp.cuda.Device().id))
    module = _MODULES.get(key)
    if module is not None:
        return module
    with _LOCK:
        module = _MODULES.get(key)
        if module is None:
            source = unit_source(name, defines)
            options = _options(name)
            tier = ",".join(f"{k}={v}" for k, v in defines)
            manifest_key = (f"{kernels.MODULE_KEY_ROOT}:{name}"
                            + (f"[{tier}]" if tier else "") + ":physics_fast")
            from woof.kernel_compile_notice import observe_module_compile
            with observe_module_compile(manifest_key):
                module = cp.RawModule(code=source, options=options)
                module.compile()
            from woof.certify.kernel_manifest import record_module
            record_module(manifest_key, source=source, options=options, module=module)
            _MODULES[key] = module
    return module


def get_kernel(name: str, func: str, defines: tuple[tuple[str, int], ...] = ()):
    """``func`` of the fast ``name`` module for ``defines``."""
    return load_module(name, defines).get_function(func)
