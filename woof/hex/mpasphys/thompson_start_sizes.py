"""Thompson's particle sizes of the start state, for the first radiation call (finding RP16).

Radiation reads the effective radii ``re_cloud``, ``re_ice`` and ``re_snow`` that the microphysics leaves behind, and
the first radiation call comes before the first microphysics call.  MPAS-A v8.4.2 allocates the radii as zero, and its
RRTMG drivers then take fallbacks: 7.5 or 10.5 microns for cloud water and a size from the temperature for ice, which
are fair, and the floor of 10 microns for snow (module_ra_rrtmg_lw.F, _sw.F: ``resnow1D = max(10., re_snow*1.e6)``),
while half of the snow mass of three real starts is in flakes of an effective radius over 290 to 690 microns.  Snow's
optical depth goes as mass over size, so it is 22 to 51 times too large.

THE BREAKAGE THIS ENDS (Dec 2026, 0.7.15): a region started from a running globe over a New Zealand storm had the
globe's cloud water, ice and snow to four digits and 23 W m-2 less longwave leaving to space over its first radiation
interval; an hour later the two agreed to 1 W m-2.

This runs the scheme's own ``calc_effectrad`` (module_mp_thompson.F:4809-4913) on the start state, with the limits the
driver puts on it, and writes the diagnostic pool the radiation slots read.  Exact mode keeps native's first call.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np

FINDING = "RP16"
#: The same finding by its name on the RRFS route (rrfs.fork_corrections).
FINDINGS = (FINDING, "RC3")
KERNEL = "mpas_thompson_start_sizes"
SCHEMES = {"mp_thompson": False, "mp_thompson_aerosols": True}   # whether the droplet number is the state's own
FIELDS = ("qv", "qc", "qi", "qs", "ni", "t", "p")
RADII = ("re_cloud", "re_ice", "re_snow")
_END = "// End of the start-state size kernel.\n"
SOURCE = r'''
// MPAS module_mp_thompson.F:1336-1368: calc_effectrad and the limits its driver puts on the radii.
extern "C" __global__ void mpas_thompson_start_sizes(
    const float* qv,const float* qc,const float* qi,const float* qs,const float* ni,const float* t,const float* p,
    const float* nc,const float* ntc,float* re_cloud,float* re_ice,float* re_snow,int nz,int columns,int width)
{
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=columns)return;
    ThompsonColumn m;
    m.nt_c=ntc[col];
    float qv1[THOMPSON_COLUMN_KMAX],qc1[THOMPSON_COLUMN_KMAX],qi1[THOMPSON_COLUMN_KMAX],qs1[THOMPSON_COLUMN_KMAX];
    float ni1[THOMPSON_COLUMN_KMAX],nc1[THOMPSON_COLUMN_KMAX],t1[THOMPSON_COLUMN_KMAX],p1[THOMPSON_COLUMN_KMAX];
    float rc[THOMPSON_COLUMN_KMAX],ri[THOMPSON_COLUMN_KMAX],rs[THOMPSON_COLUMN_KMAX];
    for(int k=0;k<nz;k++) {
        int idx=k*width+col;
        qv1[k]=qv[idx];qc1[k]=qc[idx];qi1[k]=qi[idx];qs1[k]=qs[idx];ni1[k]=ni[idx];t1[k]=t[idx];p1[k]=p[idx];
        nc1[k]=nc?nc[idx]:0.0f;
        rc[k]=2.49e-6f;ri[k]=4.99e-6f;rs[k]=9.99e-6f;
    }
    m.calc_effectrad(t1,p1,qv1,qc1,nc1,qi1,ni1,qs1,rc,ri,rs,1,nz);
    for(int k=0;k<nz;k++) {
        int idx=k*width+col;
        re_cloud[idx]=tc_max(2.49e-6f,tc_min(rc[k],50.0e-6f));
        re_ice[idx]=tc_max(4.99e-6f,tc_min(ri[k],125.0e-6f));
        re_snow[idx]=tc_max(9.99e-6f,tc_min(rs[k],999.0e-6f));
    }
}
''' + _END


def cuda_source(device_math_source: str, levels: int, *, aerosol: bool = False, numerics: str | None = None) -> str:
    """The kernel's translation unit: thompson_v842's text up to this kernel, which stands in the step driver's place."""
    from . import thompson_v842 as thompson
    text = thompson.cuda_source(device_math_source=device_math_source, max_levels=levels, driver=SOURCE, numerics=numerics)
    marker = "static constexpr bool is_aerosol_aware = false;"
    if text.count(_END) != 1 or text.count(marker) != 1:
        raise ValueError("the start-state size kernel is not in the composed Thompson text as expected")
    text = text[:text.index(_END) + len(_END)]
    return text.replace(marker, "static constexpr bool is_aerosol_aware = true;") if aerosol else text


@lru_cache(maxsize=None)
def _module(device: int, device_math_source: str, levels: int, aerosol: bool, form: str):
    import cupy as cp
    from . import thompson_v842 as thompson
    with cp.cuda.Device(device):
        return thompson.compile_module(cuda_source(device_math_source, levels, aerosol=aerosol))


def launch(state: Mapping[str, Any], radii: Mapping[str, Any], *, ntc: Any, nc: Any = None, columns: int,
           device_math_source: str) -> None:
    """Write ``re_cloud``, ``re_ice`` and ``re_snow`` (m) of the first ``columns`` columns of a level-first state."""
    import cupy as cp
    from . import thompson_v842 as thompson
    nz, width = state["qv"].shape
    arrays = [(name, state[name]) for name in FIELDS] + [(name, radii[name][:nz]) for name in RADII]
    if nc is not None:
        arrays.append(("nc", nc))
    for name, a in arrays:
        if a.shape != (nz, width) or a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError(f"{name}: the start-state sizes need level-first float32 arrays of one shape")
    if not 0 < columns <= min(width, ntc.size):
        raise ValueError("the start-state sizes need at least one solve column inside the arrays")
    null = np.uintp(0)
    kernel = _module(state["qv"].device.id, device_math_source, nz, nc is not None, thompson.form()).get_function(KERNEL)
    kernel(((columns + 127) // 128,), (128,),
           (*(state[name] for name in FIELDS), null if nc is None else nc, ntc, *(radii[name][:nz] for name in RADII),
            np.int32(nz), np.int32(columns), np.int32(width)))


def bind(provider: Any, call: Any) -> dict[str, Any] | None:
    """The first radiation call's state, or None: exact mode, a later step, or a scheme without these radii."""
    scheme = str(call.options.get("config_microp_scheme", "")).strip()
    if (not set(FINDINGS) & set(getattr(call, "corrections", None) or ()) or call.itimestep != 1 or scheme not in SCHEMES
            or not call.options.get("config_microp_re")):
        return None
    index = provider.session.layout.indices
    scalars = provider["state"]["scalars"]
    diag = provider["diag_physics"]
    number = lambda name: scalars[index["state", "index_" + name] - 1]
    return dict(ni=number("ni"), nc=number("nc") if SCHEMES[scheme] else None, ntc=diag["nt_c"],
                radii={name: diag[name] for name in RADII},
                device_math_source=provider.thompson_v842_resources["device_math_source"])


def fill(bound: Mapping[str, Any] | None, prepared: Mapping[str, Any], columns: int) -> bool:
    """Form the sizes before the first radiation call, unless the run brought its own (a restart, a moved region)."""
    if bound is None or any(bool(bound["radii"][name][:, :columns].any()) for name in RADII):
        return False
    state = {name: prepared[{"p": "pres"}.get(name, name)] for name in ("qv", "qc", "qi", "qs", "t", "p")}
    nz = state["qv"].shape[0]
    launch({**state, "ni": bound["ni"][:nz]}, bound["radii"], ntc=bound["ntc"],
           nc=None if bound["nc"] is None else bound["nc"][:nz], columns=columns,
           device_math_source=bound["device_math_source"])
    return True
