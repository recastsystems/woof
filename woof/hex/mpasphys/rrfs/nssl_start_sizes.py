"""NSSL's particle sizes of the start state, for the first radiation call (finding RC3; TEMPO's are tempo_start_sizes).

Radiation comes before microphysics in a step, and NOAA's code allocates the radii as zero.  THE BREAKAGE THIS ENDS (to
0.7.15): a run on NSSL microphysics had no sizes of its own for the first radiation call, so for the first 15 minutes its
droplets, ice and snow were taken at RRTMG's stand-in sizes.

One closed form a cell: the numbers NSSL gives a mass that comes without one in its first step (module_mp_nssl_2mom.F,
calcnfromq) and the radii it forms at the end of every step (calc_eff_radius, with the driver's limits).  Exact mode keeps
NOAA's first call.  tests/test_start_nssl_sizes.py holds it to the scheme's own routines.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from woof.hex import numerics as _hex_numerics

FINDING = "RC3"
KERNEL = "nssl_start_sizes"
RADII = ("re_cloud", "re_ice", "re_snow")
MASSES = ("qc", "qi", "qs")
NUMBERS = ("nc", "ni", "ns")
OPTIONS = ("-std=c++17", "--ftz=false", "--fmad=false", "--prec-div=true", "--prec-sqrt=true")
FILENAME = "nssl_start_sizes.cu"


def _radius(nu: float, density: float) -> float:
    """r = this * cbrt(mass / number): half of M3/M2 of spheres whose volumes follow a gamma spectrum of shape nu."""
    gamma = math.gamma
    factor = (1.0 + nu) * gamma(1.0 + nu) / gamma(5.0 / 3.0 + nu)
    second = 1.0 if nu == 0.0 else gamma(1.0 + nu)                            # NSSL writes 1 for droplets and ice
    return 0.5 * factor * (second / (gamma(2.0 + nu) * math.pi / 6.0 * density)) ** (1.0 / 3.0)


#: NSSL's constants as MPAS runs it: droplets and ice of shape 0 (1000 and 900 kg m-3), snow of -0.8 (100 kg m-3).
CONSTANTS = {
    "RADIUS_C": _radius(0.0, 1000.0), "RADIUS_I": _radius(0.0, 900.0), "RADIUS_S": _radius(-0.8, 100.0),
    # A mass without a number: 0.6e9 m-3 at 1.225 kg m-3 or droplets of 9 um, crystals of 4.71e-10 kg, 3e6 m-4 of snow.
    "CLOUD_NUMBER": 0.6e9 / 1.225, "CLOUD_MASS": 4.0 / 3.0 * math.pi * 1000.0 * 9.0e-6 ** 3,
    "ICE_MASS": float.fromhex("0x1.031102p-31"), "SNOW_NUMBER": 3.0e6 * (2.0 - 0.8) / (1.0 - 0.8) / 20.0,
    "SNOW_SLOPE": 1.0 / (math.pi * 100.0 * 3.0e6),
}
SOURCE = r"""
extern "C" __global__ void nssl_start_sizes(const float* rho, const float* qc, const float* qi, const float* qs,
    const float* nc, const float* ni, const float* ns, float* re_cloud, float* re_ice, float* re_snow,
    int nz, int cells, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;                 // one cell of one level
  if (i >= nz * cells) return;
  const int x = (i / cells) * width + i % cells;
  const float none = 1.0e-8f, little = 1.0e-8f, least = 1.0e-13f;      // a number per m3, a mass that is given one, a mass
  float cloud = 2.51e-6f, ice = 10.01e-6f, snow = 25.0e-6f;
  float q = qc[x], n = nc[x];
  if (n * rho[x] <= none) n = q > little ? fminf(CLOUD_NUMBER, q / CLOUD_MASS) : 0.0f;
  if (q > least && n * rho[x] > none) cloud = RADIUS_C * cbrtf(q / n);
  q = qi[x]; n = ni[x];
  if (n * rho[x] <= none) n = q > little ? q / ICE_MASS : 0.0f;
  if (q > least && n * rho[x] > none) ice = RADIUS_I * cbrtf(q / n);
  q = qs[x]; n = ns[x];
  if (n * rho[x] <= 0.1f * none) n = q > little ? SNOW_NUMBER * sqrtf(sqrtf(rho[x] * q * SNOW_SLOPE)) / rho[x] : 0.0f;
  if (q > least && n * rho[x] > none) snow = RADIUS_S * cbrtf(q / n);
  re_cloud[x] = fmaxf(2.51e-6f, fminf(cloud, 50.0e-6f));
  re_ice[x] = fmaxf(10.01e-6f, fminf(ice, 130.0e-6f));
  re_snow[x] = fmaxf(25.0e-6f, fminf(snow, 999.0e-6f));
}
"""

_MODULES: dict = {}


def cuda_source() -> str:
    """The kernel's translation unit."""
    return "".join(f"#define {name} {float(np.float32(value))!r}f\n" for name, value in CONSTANTS.items()) + SOURCE


def _kernel():
    import cupy as cp
    from woof import nvrtc_ptx_cache
    key = int(cp.cuda.Device().id), _hex_numerics.mode()
    if key not in _MODULES:
        ptx, _ = nvrtc_ptx_cache.compile_using_nvrtc(cuda_source(), _hex_numerics.options(OPTIONS), None, FILENAME)
        module = cp.cuda.function.Module()
        module.load(ptx.encode() if isinstance(ptx, str) else ptx)
        _MODULES[key] = module
    return _MODULES[key].get_function(KERNEL)


def launch(state: Mapping[str, Any], radii: Mapping[str, Any], *, cells: int) -> None:
    """Write ``re_cloud``, ``re_ice`` and ``re_snow`` (m) of the first ``cells`` columns of a level-first state."""
    import cupy as cp
    nz, width = state["rho"].shape
    arrays = [state[name] for name in ("rho", *MASSES, *NUMBERS)] + [radii[name][:nz] for name in RADII]
    for a in arrays:
        if a.shape != (nz, width) or a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError("the start-state sizes need level-first float32 arrays of one shape")
    if not 0 < cells <= width:
        raise ValueError("the start-state sizes need at least one solve column inside the arrays")
    _kernel()(((nz * cells + 127) // 128,), (128,), (*arrays, np.int32(nz), np.int32(cells), np.int32(width)))


def bind(provider: Any, call: Any) -> dict[str, Any] | None:
    """The first radiation call's state, or None: exact mode, a later step, or a run without NSSL's radii."""
    options = call.options
    if (FINDING not in (getattr(call, "corrections", None) or ()) or call.itimestep != 1
            or str(options.get("config_microp_scheme", "")).strip() != "mp_nssl2m" or not options.get("config_microp_re")):
        return None
    index = provider.session.layout.indices
    scalars, diag = provider["state"]["scalars"], provider["diag_physics"]
    return dict(numbers={name: scalars[index["state", "index_" + name] - 1] for name in NUMBERS},
                radii={name: diag[name] for name in RADII})


def fill(bound: Mapping[str, Any] | None, prepared: Mapping[str, Any], cells: int) -> bool:
    """Form the sizes before the first radiation call, unless the run brought its own (a restart, a moved region)."""
    if bound is None or any(bool(bound["radii"][name][:, :cells].any()) for name in RADII):
        return False
    nz = prepared["rho"].shape[0]
    launch({**{name: prepared[name] for name in ("rho", *MASSES)},
            **{name: words[:nz] for name, words in bound["numbers"].items()}}, bound["radii"], cells=cells)
    return True
