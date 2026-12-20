"""Thompson fallout deeper than 256 levels (refusal audit row 26, 3.0.18).

The classic unit (``kernels/thompson.cu``, mp_physics 8) and the
aerosol-aware unit (``kernels/thompson_aerosol_sed.cu``, mp_physics 28 and
38) instantiate their column fallout at two capacities, 64 and 256 levels:
``THOMPSON_KMAX_GENERIC`` / ``THOMPSON_AA_KMAX_GENERIC`` size every
per-thread fallout array (density, mass, number, velocities, fluxes,
tendencies) and nothing else.  The 256 limit was that array size, not a
property of the scheme.

A deeper column compiles the same ``*_256`` instantiation with the
capacity define raised to the smallest of :data:`DEEP_CAPACITIES` that
holds it.  Only the one in-file ``#define`` line changes; the statements,
their order and the compile options are the unit's own, so a column the
256 capacity holds gives the same bits through either
(tests/test_thompson_deep_columns.py).  At 256 levels or fewer nothing here
runs: every unit compiles exactly the string it compiled before.

Every route the shipped capacity has is served at the deeper one: the
ordinary units, the algebraic-power unit (``WOOF_THOMPSON_FAST_POW``, a
fast-numerics default), the binary32 units (``WOOF_THOMPSON_F32``), the
WRF 3.9 fork's defines and the hail-aware image.  Each deep module is the
route's own source with the capacity line raised, compiled with that
route's own options.
"""
from __future__ import annotations

import re
import threading

#: The capacity every unit compiles with no define (the in-file literal).
SHIPPED_CAPACITY = 256

#: Deeper capacities, ascending.  Coarse on purpose: a sweep over nz does
#: not compile a module per nz.  The local frame grows by about 44 B a
#: thread per level (eleven FP32 columns in the widest fallout), so the
#: 1024 capacity costs about 45 KiB a thread; ``woof.core.preflight``
#: prices the capacity a configuration compiles.
DEEP_CAPACITIES = (384, 512, 768, 1024)

#: Deepest column either unit's fallout admits.
MAX_LEVELS = DEEP_CAPACITIES[-1]

CLASSIC_DEFINE = "THOMPSON_KMAX_GENERIC"
AEROSOL_DEFINE = "THOMPSON_AA_KMAX_GENERIC"


def capacity(nz: int) -> int:
    """The fallout capacity a column of ``nz`` levels compiles at."""
    nz = int(nz)
    if nz <= SHIPPED_CAPACITY:
        return SHIPPED_CAPACITY
    for tier in DEEP_CAPACITIES:
        if nz <= tier:
            return tier
    raise ValueError(
        f"Thompson fallout holds at most {MAX_LEVELS} levels, got nz={nz}: "
        "each fallout thread keeps its column in per-thread arrays of the "
        "compiled capacity, and a deeper column would write past them")


def capacity_defines(define: str, nz: int) -> tuple[tuple[str, int], ...]:
    """``((define, capacity),)`` above 256 levels, else ``()``."""
    tier = capacity(nz)
    return () if tier == SHIPPED_CAPACITY else ((define, tier),)


def deepen(source: str, define: str, tier: int) -> str:
    """``source`` with its one ``#define <define> 256`` line raised to ``tier``."""
    if tier not in DEEP_CAPACITIES:
        raise ValueError(f"{define}={tier} is not a deep capacity {DEEP_CAPACITIES}")
    out, count = re.subn(rf"(?m)^#define {define} {SHIPPED_CAPACITY}[ \t]*$",
                         f"#define {define} {tier}", source)
    if count != 1:
        raise ValueError(f"expected one '#define {define} {SHIPPED_CAPACITY}' "
                         f"line in the unit, found {count}")
    return out


_LOCK = threading.Lock()
_MODULES: dict = {}


def _cached(key, build):
    import cupy as cp
    key = key + (int(cp.cuda.Device().id),)
    module = _MODULES.get(key)
    if module is None:
        with _LOCK:
            module = _MODULES.get(key)
            if module is None:
                module = _MODULES[key] = build()
    return module


def classic_fallout_kernel(func: str, nz: int):
    """The classic unit's column fallout ``func`` (a ``*_256`` symbol) for a
    column deeper than 256 levels, on the route the launch router would take.

    Mirrors ``woof.core.thompson_f32.install_launch_router``: the binary32
    switch, the algebraic-power switch, both, or neither.
    """
    tier = capacity(nz)
    if tier == SHIPPED_CAPACITY:
        raise ValueError("classic_fallout_kernel is for columns deeper than "
                         f"{SHIPPED_CAPACITY} levels")
    from woof.core import thompson_f32, thompson_fast_pow
    binary32 = thompson_f32.enabled()
    fast_pow = thompson_fast_pow.enabled()
    if not binary32 and not fast_pow:
        from woof.core.kernels import get_kernel_int_defines
        return get_kernel_int_defines("thompson", func, ((CLASSIC_DEFINE, tier),))
    if fast_pow:
        unit = thompson_fast_pow.F32_UNIT if binary32 else thompson_fast_pow.UNIT
        kernel = _cached((unit, tier), lambda: _fast_pow_module(unit, tier)).get_function(func)
    else:
        unit = thompson_f32.F32_UNIT
        kernel = _cached((unit, tier), lambda: _raw_module(
            f"{unit}[{CLASSIC_DEFINE}={tier}]",
            _classic_source(unit, tier), unit)).get_function(func)
    return thompson_f32._Binary32Launch(kernel) if binary32 else kernel


def _classic_source(unit: str, tier: int) -> str:
    from woof.core.kernels import module_source
    return deepen(module_source(unit), CLASSIC_DEFINE, tier)


def _fast_pow_module(unit: str, tier: int):
    """The algebraic-power unit at a deep capacity, through the loader's
    direct route with that unit's own options."""
    from woof.core import thompson_fast_pow
    from woof.core.kernels import _load_module_preserving_subnormals
    source = deepen(thompson_fast_pow.unit_source(unit), CLASSIC_DEFINE, tier)
    return _load_module_preserving_subnormals(
        f"{unit}[{CLASSIC_DEFINE}={tier}]", source, thompson_fast_pow.OPTIONS)


def _raw_module(manifest_key: str, source: str, unit: str):
    """Compile ``source`` as the shared loader compiles ``unit`` (its own
    options), and record it in the kernel manifest."""
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    from woof.core.kernels import MODULE_KEY_ROOT, module_options
    from woof.kernel_compile_notice import observe_module_compile
    options = tuple(module_options(unit))
    manifest_key = f"{MODULE_KEY_ROOT}:{manifest_key}"
    with observe_module_compile(manifest_key):
        compiled = cp.RawModule(code=source, options=options)
        compiled.compile()
    record_module(manifest_key, source=source, options=options, module=compiled)
    return compiled


def aerosol_binary32_module(module: str, tier: int):
    """The binary32 aerosol-aware unit ``module`` at a deep fallout capacity.

    A named import, as in ``thompson_aerosol_launch``: the preparation wheel
    stages this function (the aerosol launcher reaches it), and importing
    ``thompson_f32`` whole would draw its classic launch router, the Thompson
    executor and the forecast's microphysics into that wheel, which
    ``tools/build_rw_wps_release.py`` refuses.
    """
    from woof.core.kernels import _KDIR
    from woof.core.thompson_f32 import rewrite_aerosol_source

    return _cached((module + "_f32", tier), lambda: _raw_module(
        f"{module}_f32[{AEROSOL_DEFINE}={tier}]",
        deepen(rewrite_aerosol_source(module, _KDIR), AEROSOL_DEFINE, tier),
        module))


__all__ = [
    "AEROSOL_DEFINE", "CLASSIC_DEFINE", "DEEP_CAPACITIES", "MAX_LEVELS",
    "SHIPPED_CAPACITY", "aerosol_binary32_module", "capacity",
    "capacity_defines", "classic_fallout_kernel", "deepen",
]
