"""Algebraic powers in classic Thompson (mp_physics=8, WRF 4.6.1 generation):
``WOOF_THOMPSON_FAST_POW``.

On by default in fast numerics since 3.0.13 (woof.core.regional_speed.FAST_DEFAULT_ENVS);
``WOOF_THOMPSON_FAST_POW=0`` or ``WOOF_FAST_DEFAULTS=0`` turns it off.  It changes forecast
values at the rounding level.  Strict numerics, ``GPUWM_WRF_EXACT=1`` and the regional adjoint keep
the ordinary unit; asked for by name it is refused there.  ``GPUWM_FWD_SPEED=1`` does not turn it
on (that switch's regional fast libm leaves Thompson out, docs/regional-fast.md).

The classic unit (kernels/thompson.cu) forms its size-distribution slopes and fall speeds with
software ``pow``/``powf`` calls whose exponents are small constants.  With the switch on the unit
is compiled as a separate unit, ``thompson_fast_pow`` (``thompson_f32_fast_pow`` when
``WOOF_THOMPSON_F32=1`` is on as well), whose source is the ordinary unit with:

* ``powf(lambda_arg, 1.0f / 3.0f)`` -> ``cbrtf(lambda_arg)`` (14 sites);
* binary64 ``pow(x, 3.0)``, ``pow(x, 4.0)``, ``pow(x, -5.0)``, ``pow(x, 2.5)`` and
  ``pow(x, -3.5)`` -> products of ``x`` (with ``sqrt(x)`` for the half powers and one IEEE
  division for the negative ones), still in binary64 (19 sites);
* ``powf(ils1, 3.0f)`` -> ``ils1 * ils1 * ils1`` (2 sites).

The results are not the ``pow`` results bit for bit: ``cbrtf`` is the cube root where
``powf(x, 1.0f / 3.0f)`` raises to the binary32 value of one third, and the products round once
per multiply.  The ordinary unit, its cache entries and its manifest rows are untouched; with the
switch off nothing here runs.

The two units are composed and compiled HERE (:func:`unit_source`, :func:`get_kernel`), not in
the shared kernel loader: the loader's bytes are pinned and sealed by receipts of the strict word
proofs (tests/test_gbmpbl_loader_identity.py and the smallstep, diff_opt=1 and diffusion-driver
receipts), which an opt-in that changes values has no business moving.  They compile through the
loader's direct NVRTC helper with the ordinary unit's effective options: the RawModule route the
ordinary unit takes appends ``-ftz=true`` after its ``-std=c++17`` (and NVRTC's compile call adds
``--device-as-default-execution-space`` on both routes), so this unit flushes subnormals exactly
as the ordinary one does.

The WRF 4.4 generated column route (thompson_column), the
aerosol-aware scheme (mp_physics=28) and the moist-theta adapter tiers
(``thompson_adapter_prepare``/``finish`` under use_theta_m) keep the ordinary unit.
"""
from __future__ import annotations

import threading

ENV = "WOOF_THOMPSON_FAST_POW"
UNIT = "thompson_fast_pow"
F32_UNIT = "thompson_f32_fast_pow"


#: The helpers the rewritten calls use, prepended to the unit (binary64 here; the binary32
#: unit's rewrite turns them into binary32 with the rest of the unit).
HELPERS = (
    "// GPUWM_THOMPSON_FAST_POW=1: constant-exponent powers as products\n"
    "__device__ __forceinline__ double _th_pow3(double x) { return x * x * x; }\n"
    "__device__ __forceinline__ double _th_pow4(double x) { double x2 = x * x; return x2 * x2; }\n"
    "__device__ __forceinline__ double _th_pow_m5(double x) { double x2 = x * x; return 1.0 / (x2 * x2 * x); }\n"
    "__device__ __forceinline__ double _th_pow2p5(double x) { return (x * x) * sqrt(x); }\n"
    "__device__ __forceinline__ double _th_pow_m3p5(double x) { return 1.0 / ((x * x * x) * sqrt(x)); }\n"
)

#: (ordinary text, replacement, sites in the ordinary unit).  Longer patterns first: the
#: product forms contain ``pow(lambda, ...)`` calls the shorter rows would otherwise take.
REWRITES = (
    ("(double)powf(lambda_arg, 1.0f / 3.0f)", "(double)cbrtf(lambda_arg)", 14),
    ("pow(lambda, 4.0) * pow(lambda + 195.0, -5.0)",
     "_th_pow4(lambda) * _th_pow_m5(lambda + 195.0)", 2),
    ("pow(lambda, 2.5) * pow(lambda + 195.0, -3.5)",
     "_th_pow2p5(lambda) * _th_pow_m3p5(lambda + 195.0)", 2),
    ("pow(lambda, 3.0)", "_th_pow3(lambda)", 11),
    ("pow(rain_lambda, 4.0)", "_th_pow4(rain_lambda)", 2),
    ("pow(rain_lambda + 195.0, -5.0)", "_th_pow_m5(rain_lambda + 195.0)", 2),
    ("powf(ils1, 3.0f)", "(ils1 * ils1 * ils1)", 2),
)


def enabled() -> bool:
    """True when ``WOOF_THOMPSON_FAST_POW=1``; refused under strict numerics or WRF-exact."""
    from woof.core import regional_speed
    by = regional_speed.requested_by(ENV)
    if by is None:
        return False
    if by == regional_speed.BY_DEFAULT:
        return regional_speed.fast_default_holds(ENV)
    regional_speed.refuse_under_wrf_exact(f"{by}=1")
    from woof import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    from woof.core import launch_observer
    if launch_observer.OBSERVER is not None:
        # A launch observer is the regional adjoint's tape (and its checks): its Thompson rules
        # are the ordinary unit's, and the rewritten unit has none.
        raise ValueError(f"{by}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


def reads(cfg) -> bool:
    """Whether a run configured by ``cfg`` takes the rewritten unit: classic Thompson
    (``mp_physics = 8``) on its WRF 4.6.1 adapter route.  The WRF 4.4 column route,
    ``mp_physics = 28`` and every other scheme keep their own units."""
    if int(getattr(cfg, "mp_physics", 0) or 0) != 8:
        return False
    from woof.thompson_generations import CLASSIC_GENERATIONS
    generation = CLASSIC_GENERATIONS[getattr(cfg, "thompson_version", "wrf_461")]
    return generation.backend != "column"


def check_suite(cfg) -> None:
    """The switch asked for by name on a suite that does not read it (each forecast runner asks once per
    domain, before the first step).

    Refused under strict numerics (and with the regional adjoint attached) by name, as
    docs/regional-fast.md says of every switch on it; otherwise said once and recorded in the
    run's report.  It used to be ignored without a word: a user who set it on the default 3 km
    suite (``mp_physics = 28``) believed it acted.  Under ``WOOF_FWD_SPEED_ALL`` alone nothing is
    said: the umbrella turns each switch on where its scheme runs.
    """
    from woof.core import regional_speed
    by = regional_speed.requested_by(ENV)
    if by == regional_speed.BY_DEFAULT and not reads(cfg):
        # On only by default: recorded in the report's fast_numerics_defaults, not said.
        mp = int(getattr(cfg, "mp_physics", 0) or 0)
        regional_speed.note_default_not_read(
            ENV, "mp_physics = 8 on the WRF 4.4 column route keeps its own kernels" if mp == 8 else
            f"mp_physics = {mp} does not run the classic Thompson unit it rewrites")
        return
    if by != ENV or reads(cfg):
        return
    enabled()  # the strict and adjoint refusals, by name
    mp = int(getattr(cfg, "mp_physics", 0) or 0)
    why = ("mp_physics = 8 on the WRF 4.4 column route keeps its own kernels" if mp == 8 else
           f"mp_physics = {mp} does not run the classic Thompson unit it rewrites")
    regional_speed.note_not_read(ENV, why)


def rewrite_source(source: str) -> str:
    """The classic Thompson unit's source with its constant-exponent powers made algebraic."""
    out = source
    for old, new, sites in REWRITES:
        found = out.count(old)
        if found != sites:
            # The ordinary unit moved: a partial rewrite would compile a unit nobody read.
            raise RuntimeError(f"{ENV}: {old!r} found {found} times in the classic Thompson unit, expected {sites}")
        out = out.replace(old, new)
    return HELPERS + out


#: The ordinary unit's effective compile options: its loader route (cupy.RawModule) passes
#: ``-std=c++17`` and appends ``-ftz=true``.
OPTIONS = ("-std=c++17", "-ftz=true")

_MODULES = {}
_MODULES_LOCK = threading.Lock()


def unit_source(unit: str = UNIT) -> str:
    """The exact source the switch compiles for ``unit``: the ordinary Thompson unit as the
    shared loader assembles it, rewritten here; for :data:`F32_UNIT` the binary32 rewrite of
    WOOF_THOMPSON_F32 is applied on top."""
    from woof.core.kernels import module_source
    source = rewrite_source(module_source("thompson"))
    if unit == F32_UNIT:
        from woof.core.thompson_f32 import rewrite_source as binary32
        return binary32(source)
    if unit != UNIT:
        raise ValueError(f"{ENV}: no unit {unit!r}; the units are {UNIT!r} and {F32_UNIT!r}")
    return source


def _module(unit: str):
    import cupy as cp
    key = (unit, int(cp.cuda.Device().id))
    module = _MODULES.get(key)
    if module is None:
        with _MODULES_LOCK:
            module = _MODULES.get(key)
            if module is None:
                from woof.core.kernels import _load_module_preserving_subnormals
                module = _load_module_preserving_subnormals(unit, unit_source(unit), OPTIONS)
                _MODULES[key] = module
    return module


def get_kernel(func: str, unit: str = UNIT):
    """``func`` from the switch's unit (compiled once per card)."""
    return _module(unit).get_function(func)
