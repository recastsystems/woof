"""GFS funcphys saturation vapour pressure table (gpvs / fpvsx), host side.

ccpp-physics 8b1a00854f physics/tools/funcphys.f90 builds a 7501-word binary64
table of fpvsx over 180-330 K (gpvs) and every GFS scheme reads it through
fpvs (linear interpolation).  This module builds the same words on the host
in fpvsx's operation order with the C library pow/exp gfortran calls, so the
GPU lookups see the table GFS runs with.  One copy for every GFS v17 scheme
(SAMF deep and shallow, and any other fpvs caller).  woof, Apache-2.0; the
constants are ccpp-physics physcons.F90 (Apache-2.0).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# physcons.F90 (kind_phys = binary64; con_fvirt/eps/epsm1 derived as there)
CON_G = 9.80665e+0
CON_RD = 2.8705e+2
CON_RV = 4.6150e+2
CON_CP = 1.0046e+3
CON_CVAP = 1.8460e+3
CON_CLIQ = 4.1855e+3
CON_CSOL = 2.1060e+3
CON_HVAP = 2.5000e+6
CON_HFUS = 3.3358e+5
CON_PSAT = 6.1078e+2
CON_T0C = 2.7315e+2
CON_TTP = 2.7316e+2
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_EPS = CON_RD / CON_RV
CON_EPSM1 = CON_RD / CON_RV - 1.0

NXPVS = 7501


def fpvsx(t: float) -> float:
    """funcphys fpvsx: mixed-phase saturation vapour pressure (Pa)."""
    tliq = CON_TTP
    tice = CON_TTP - 20.0
    dldtl = CON_CVAP - CON_CLIQ
    heatl = CON_HVAP
    xponal = -dldtl / CON_RV
    xponbl = -dldtl / CON_RV + heatl / (CON_RV * CON_TTP)
    dldti = CON_CVAP - CON_CSOL
    heati = CON_HVAP + CON_HFUS
    xponai = -dldti / CON_RV
    xponbi = -dldti / CON_RV + heati / (CON_RV * CON_TTP)
    tr = CON_TTP / t
    if t >= tliq:
        return CON_PSAT * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
    if t < tice:
        return CON_PSAT * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
    w = (t - tice) / (tliq - tice)
    pvl = CON_PSAT * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
    pvi = CON_PSAT * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
    return w * pvl + (1.0 - w) * pvi


@lru_cache(maxsize=1)
def gpvs() -> tuple[float, float, np.ndarray]:
    """funcphys gpvs: (c1xpvs, c2xpvs, tbpvs[7501]) as binary64."""
    xmin = 180.0
    xmax = 330.0
    xinc = (xmax - xmin) / (NXPVS - 1)
    c2xpvs = 1.0 / xinc
    c1xpvs = 1.0 - xmin * c2xpvs
    tb = np.empty(NXPVS, dtype=np.float64)
    for jx in range(1, NXPVS + 1):
        x = xmin + (jx - 1) * xinc
        tb[jx - 1] = fpvsx(x)
    tb.setflags(write=False)
    return c1xpvs, c2xpvs, tb


def fpvs(t: np.ndarray) -> np.ndarray:
    """funcphys fpvs on the host (reference use only)."""
    c1, c2, tb = gpvs()
    xj = np.minimum(np.maximum(c1 + c2 * np.asarray(t, dtype=np.float64), 1.0), float(NXPVS))
    jx = np.minimum(xj, NXPVS - 1.0).astype(np.int64)
    return tb[jx - 1] + (xj - jx) * (tb[jx] - tb[jx - 1])
