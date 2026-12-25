"""TEMPO's particle sizes of the start state, for the first radiation call (finding RC3).

Radiation reads the effective radii ``re_cloud``, ``re_ice`` and ``re_snow`` that the microphysics leaves behind, and the
first radiation call comes before the first microphysics call.  The fork allocates the radii as zero, and its RRTMG
drivers then take the floor of 10 microns for snow (module_ra_rrtmg_lw.F, _sw.F: ``resnow1D = max(10., re_snow*1.e6)``).

THE BREAKAGE THIS ENDS (0.7.15): in the hrrrv5 start of 15 March 2025 half of the snow mass is in flakes many times that
size, so snow was 22 to 32 times too opaque until the second radiation call, 15 minutes into the forecast.  RP16 is the
same finding for Thompson on the MPAS-A v8.4.2 suites.

This runs TEMPO's own entry checks and ``effective_radius`` (module_mp_tempo_diags.F90:13-56) on the start state, as a
step runs them, and writes the diagnostic pool the radiation slots read.  Cloud water or ice whose number the start does
not give stays unsized (zero), which RRTMG fills from its own tables.  Exact mode keeps the fork's first call.  gfs_v17
is not concerned: its radiation forms its radii itself on every call.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from woof.hex import numerics as _hex_numerics

FINDING = "RC3"
KERNEL = "tempo_start_sizes"
RADII = ("re_cloud", "re_ice", "re_snow")
FIELDS = ("t", "p", "qv", "qc", "qi", "qs", "ni")
#: One thread a cell: every function called here works level by level, so a column of one level is the whole column.
SOURCE = r"""
extern "C" __global__ void tempo_start_sizes(const float* t, const float* p, const float* qv, const float* qc,
    const float* qi, const float* qs, const float* ni, const float* nc, const TempoBlob* blob,
    float* re_cloud, float* re_ice, float* re_snow, int nz, int cells, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nz * cells) return;
  const int x = (i / cells) * width + i % cells;
  TempoParams P = {blob};
  TempoCtx C{};
  C.global_dt = 1.0f; C.global_inverse_dt = 1.0f;
  float temp[2], rho[2], qc1[2], qi1[2], qs1[2], ni1[2], nc1[2], rc[2], ri[2], rs[2], n_c[2], n_i[2], mvd[2];
  float ten[5][2], out[3][2];
  SLOPE ilamc[2], ilami[2];
  bool l_qc[2], l_qi[2], l_qs[2];
  for (int n = 0; n < 5; ++n) ten[n][1] = 0.0f;
  temp[1] = t[x];
  const float eps = PS(rdry) / PS(rv), vapour = tmax(1.0e-10f, qv[x]);
  rho[1] = eps * p[x] / (PS(rdry) * temp[1] * (vapour + eps));
  qc1[1] = qc[x]; qi1[1] = qi[x]; qs1[1] = qs[x]; ni1[1] = ni[x]; nc1[1] = nc ? nc[x] : 0.0f;
  cloud_check_and_update(P, C, 1, rho, l_qc, qc1, nc ? nc1 : nullptr, nullptr, rc, n_c, ten[0], ten[1], ilamc, mvd);
  ice_check_and_update(P, C, 1, rho, l_qi, qi1, ni1, ri, n_i, ten[2], ten[3], ilami);
  snow_check_and_update(P, C, 1, rho, l_qs, qs1, rs, ten[4]);
  effective_radius(P, C, 1, temp, l_qc, n_c, ilamc, l_qi, ilami, l_qs, rs, out[0], out[1], out[2]);
  re_cloud[x] = (nc && !(nc[x] > 0.0f)) ? 0.0f : out[0][1];
  re_ice[x] = ni[x] > 0.0f ? out[1][1] : 0.0f;
  re_snow[x] = out[2][1];
}
"""


def _tempo(version: str):
    from . import tempo_v303, tempo_v325
    return {"v3.0.3": tempo_v303, "v3.2.5": tempo_v325}[version]


def cuda_source(device_math_source: str, *, version: str, corrections=(), numerics: str | None = None) -> str:
    """The run's TEMPO column with this kernel in the drivers' place."""
    from . import tempo_v303 as base
    if not device_math_source.strip():
        raise ValueError("TEMPO requires the shared device mathematics header")
    column = _tempo(version)._column_source(numerics, corrections)
    slope = "double" if "const double* ilamc" in column else "float"             # the default's column holds no binary64
    return ("#define TEMPO_NZ_MAX 1\n" + base._shared_pow_define(device_math_source) + device_math_source
            + column + SOURCE.replace("SLOPE", slope))


@lru_cache(maxsize=None)
def _module(device: int, device_math_source: str, version: str, corrections: tuple, form: str):
    import cupy as cp
    from cupy.cuda import compiler, function
    from woof.hex.cuda_backend.aot import direct_image
    with cp.cuda.Device(device):
        image = direct_image(cuda_source(device_math_source, version=version, corrections=corrections),
                             _hex_numerics.options(_tempo(version).COMPILE_OPTIONS), compiler._get_arch())
        module = function.Module()
        module.load(image)
        return module


def launch(state: Mapping[str, Any], radii: Mapping[str, Any], tables, *, nc: Any = None, cells: int, version: str,
           device_math_source: str, corrections=()) -> None:
    """Write ``re_cloud``, ``re_ice`` and ``re_snow`` (m) of the first ``cells`` columns of a level-first state."""
    import cupy as cp
    from . import tempo_v303 as base
    nz, width = state["qv"].shape
    arrays = [(name, state[name]) for name in FIELDS] + [(name, radii[name][:nz]) for name in RADII]
    if nc is not None:
        arrays.append(("nc", nc))
    for name, a in arrays:
        if a.shape != (nz, width) or a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError(f"{name}: the start-state sizes need level-first float32 arrays of one shape")
    if not 0 < cells <= width:
        raise ValueError("the start-state sizes need at least one solve column inside the arrays")
    tempo = _tempo(version)
    module = _module(state["qv"].device.id, device_math_source, version, tempo._corrections_key(corrections),
                     _hex_numerics.mode())
    tables = base._device_tables(module, tables, (base.fast_tables(tables) if base._fast() else tables).nbytes)
    module.get_function(KERNEL)(((nz * cells + 127) // 128,), (128,),
                                (*(state[name] for name in FIELDS), np.uint64(0) if nc is None else nc, tables,
                                 *(radii[name][:nz] for name in RADII), np.int32(nz), np.int32(cells), np.int32(width)))


def bind(provider: Any, call: Any) -> dict[str, Any] | None:
    """The first radiation call's state, or None: exact mode, a later step, or a run without TEMPO's radii."""
    options = call.options
    if (FINDING not in (getattr(call, "corrections", None) or ()) or call.itimestep != 1
            or str(options.get("config_microp_scheme", "")).strip() != "mp_tempo" or not options.get("config_microp_re")):
        return None
    from . import tempo_v303 as base
    resource = provider.tempo_v303_resources
    base.session_tables(provider, resource, tuple(bool(options[n]) for n in base.CONFIG_ARGUMENTS), call.corrections)
    index = provider.session.layout.indices
    scalars, diag = provider["state"]["scalars"], provider["diag_physics"]
    number = lambda name: scalars[index["state", "index_" + name] - 1]
    return dict(ni=number("ni"), nc=number("nc") if options["config_tempo_aerosolaware"] else None,
                radii={name: diag[name] for name in RADII}, tables=resource["tables"],
                device_math_source=resource["device_math_source"], version=base.tempo_version(options),
                corrections=base.live_corrections(call.corrections))


def fill(bound: Mapping[str, Any] | None, prepared: Mapping[str, Any], cells: int) -> bool:
    """Form the sizes before the first radiation call, unless the run brought its own (a restart, a moved region)."""
    if bound is None or any(bool(bound["radii"][name][:, :cells].any()) for name in RADII):
        return False
    state = {name: prepared[{"p": "pres"}.get(name, name)] for name in ("qv", "qc", "qi", "qs", "t", "p")}
    nz = state["qv"].shape[0]
    launch({**state, "ni": bound["ni"][:nz]}, bound["radii"], bound["tables"],
           nc=None if bound["nc"] is None else bound["nc"][:nz], cells=cells, version=bound["version"],
           device_math_source=bound["device_math_source"], corrections=bound["corrections"])
    return True
