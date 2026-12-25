"""Copy WRF's module_advect_em.F and store the face fluxes of the two WENO scalar routines.

The copy adds only assignments to ``weno_taps:tap``: 1 to 3 the x, y and eta fluxes of
advect_scalar_weno, or the low-order fluxes of advect_scalar_wenopd; 4 to 6 wenopd's
high-minus-low corrections before the limiter; 7 to 9 the same after it.  No statement
of WRF is changed.  usage: tap_fluxes.py WRF_module_advect_em.F COPY.F
"""
import re
import sys
from pathlib import Path


def once(text, anchor, new):
    if text.count(anchor) != 1:
        raise SystemExit(f"{text.count(anchor)} places for {anchor!r}")
    return text.replace(anchor, new, 1)


def routine(source, name, edit):
    start = source.index(f"SUBROUTINE {name} ")
    end = source.index(f"END SUBROUTINE {name}", start)
    body = source[start:end]
    body = re.sub(r"(?m)^( *)IMPLICIT NONE", r"\1USE weno_taps\n\1IMPLICIT NONE", body, count=1)
    if "USE weno_taps" not in body:
        raise SystemExit(name)
    return source[:start] + edit(body) + source[end:]


def weno(body):
    body = once(body, "!  y flux-divergence into tendency",
                "      tap(i_start:i_end,kts:ktf,j,2)=fqy(i_start:i_end,kts:ktf,jp1)\n"
                "!  y flux-divergence into tendency")
    body = once(body, "!  x flux-divergence into tendency",
                "      tap(i_start:i_end+1,kts:ktf,j,1)=fqx(i_start:i_end+1,kts:ktf)\n"
                "!  x flux-divergence into tendency")
    tail = "            tendency(i,k,j)=tendency(i,k,j)-rdzw(k)*(vflux(i,k+1)-vflux(i,k))"
    return once(body, tail, "            tap(i,k,j,3)=vflux(i,k); tap(i,k+1,j,3)=vflux(i,k+1)\n" + tail)


def wenopd(body):
    def store(first):
        return "".join(
            f"   tap(MAX(ims,its-1):MIN(ime,ite+1),kts:kte,MAX(jms,jts-1):MIN(jme,jte+1),{first + n})="
            f"{name}(MAX(ims,its-1):MIN(ime,ite+1),kts:kte,MAX(jms,jts-1):MIN(jme,jte+1))\n"
            for n, name in enumerate(("fqx", "fqy", "fqz")))
    low = store(1).replace("=fqx(", "=fqxl(").replace("=fqy(", "=fqyl(").replace("=fqz(", "=fqzl(")
    body = once(body, "! positive definite filter", low + store(4) + "! positive definite filter")
    return once(body, "! add in the pd-limited flux divergence", store(7) + "! add in the pd-limited flux divergence")


source = Path(sys.argv[1]).read_text()
source = routine(source, "advect_scalar_weno", weno)
source = routine(source, "advect_scalar_wenopd", wenopd)
module = ("module weno_taps\n  implicit none\n  real, allocatable, save :: tap(:,:,:,:)\n"
          "end module weno_taps\n")
Path(sys.argv[2]).write_text(module + source)
