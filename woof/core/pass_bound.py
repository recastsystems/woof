"""A loop whose count the state sets has an end.

WRF's schemes take ``int(dt / (layer depth / fall speed) + 1)`` sedimentation passes over a column, as many mixing passes as an eddy
viscosity asks for, and count droplet sizes up to the droplets' own mean size. THE BREAKAGE THIS PREVENTS: in a step gone unstable
the fall speed or the size is infinite, or the layer has no depth. A CPU's conversion of that number gives a negative count and no
pass; the card's gives 2^31 - 1, so the card stayed in one kernel of one step for more than 17 minutes. Nothing failed, so the run
neither stopped nor went back to a shorter step. (Seen at 3 km with a 45 s step, in the ice network of aerosol-aware Thompson.)

With the bound the loop ends, the step's numbers are as bad as they were, and the health check after the step finds them. 20000 is
far past any count of a real column: a 12 m/s fall through a 1 m layer in a 60 s step takes 721 passes, and a droplet has at most
100 size bins.

A table row's power of ten is such a count too: ``n = NINT(ALOG10(x))``, then a search from n - 1 to n + 1. For an infinite x the
card gives n = 2^31 - 1, and NVRTC writes the end of that search, ``nn <= n + 1``, as "the last nn was not past n". No integer is
past 2^31 - 1, so the search never ended: at 3 km with a 45 s step Thompson's first call held the card until it was stopped. x can
be infinite in a cell whose own state is not (the rain and graupel intercepts, in binary32), so no test of the state finds it.

The kernel files hold WRF's text. Strict numerics and ``GPUWM_WRF_EXACT=1`` compile it as it is (:func:`applies`); any other
run compiles it with the counts in :data:`COUNTS` and the loops in :data:`LOOPS` bounded, each on its own line. That holds with
the regional adjoint attached too: the bound changes no number of a step that ends, and the forward the adjoint records is
the text a plain forecast and the adjoint's reference process compile.
"""
from __future__ import annotations

import re

MOST = 20000

#: (a count as a unit writes it, the unit's integer minimum)
COUNTS = (
    # Thompson: the plain units, the aerosol-aware units, the generated columns (also RCON), TEMPO.
    ("(int)(dt / delta_tp + 1.0f)", "min"),
    ("(int)(DT / delta_tp + 1.f)", "min"),
    (re.compile(r"\(int\)thompson_aa_add\(\s*thompson_aa_div\(dt, delta_tp\), 1\.0f\)"), "min"),
    ("((int)((tc_div(dt,delta_tp)+1.f)))", "tc_min"),
    (re.compile(r"\(int\)\(C\.global_dt / dz_by_vt \+ 1\.0f?\)"), "imin"),
    # The wave-30 forms of the same counts (woof.core.micro_w30).
    ("1+(int)(dt*mass_velocity[k]/dz[IDX3(k,j,i)])", "min"),
    ("1+(int)(dt*mass_velocity/dz[IDX3(k,j,i)])", "min"),
    (re.compile(r"1\+\(int\)\(C\.global_dt\*tmax\(W\.vtrc\[k\],W\.vtnc\[k\]\)/dz1d\[k\]\)"), "imin"),
    # Thompson's droplet size bin, counted up to the mean droplet size.
    ("(int)(cloud_mvd * 1.0e6f)", "min"),
    ("(int)(out->mvd_c * 1.0e6f)", "min"),
    # NSSL two-moment and one-moment, NTU, UDM, ISHMAEL, Morrison with aerosols, CAM MG and its droplet mixing, fast spectral bin.
    ("(int)(dt * maximum_courant_rate + 0.301f)", "min"),
    ("(int)(__fdiv_rn(dt * maximum_courant_rate, 0.7f))", "min"),
    ("((int)(((dtp*vtmax)+0.301f)))", "lake_min"),
    ("((int)(lake_div((dtp*vtmax),0.7f)))", "lake_min"),
    ("(int)((((VT1D[(K) - (1)] * DT) / DZ[(K) - (1)]) + 1.0f))", "ntu_imin"),
    ("udm_ceiling(tc_div(nstep,sedi_semi_cfl))", "tc_min"),
    ("(int)(maxfall * dt / F[IF_DZ][o] + 1.f)", "min"),
    ("(int)(DIV(f * DT, dzq[cell]) + 1.0f)", "min"),
    ("uw_int(rgvm * deltat / pdel(k) + ONE)", "min"),
    ("uw_int(dtmicro / dtmix + R8(1.0))", "min"),
    ("(int)(RL(2.0) * dt / tfall)", "min"),
    # Morrison; Deng's and Kain-Fritsch's cloud fall-out and updraft passes; ACM2 mixing; dust settling.
    ("(int)(FDIV(rgvm * dt, dz[AT(k)]) + 1.0f)", "min"),
    ("ifix((lake_div((rgvc(k)*dt),dsigma(k))+1.f))", "lake_min"),
    ("((int)round((lake_div(timec,dtt)+1)))", "lake_min"),
    ("kf_nint(timec / dtt + 1.0f)", "min"),
    ("kc_nint(TIMEC / DTT + 1)", "min"),
    ("ms_nint(TIMEC / DTT + 1.0f)", "min"),
    ("ko_nint(FADD(FDIV(TIMEC, DTT), 1.f))", "min"),
    ("(int)FADD(FDIV(dtpbl, dtlim), 1.0f)", "min"),
    ("(int)DDIV((double)nt, DDIV(dzmin,vs))", "min"),
    # The power of ten of a table row: Thompson's units and its NOAA column, TEMPO, the generated columns (also RCON).
    (re.compile(r"(?:\(int\)roundf?|tc_nint(?:_d)?|tf_nintd?)\((?:thompson_aa_|gfk_|tf_)?log10f?\(\w+\)\)"), "min"),
    (re.compile(r"tnint\(tempo_log10\(\w+\)\)"), "imin"),
    (re.compile(r"\(int\)round\((?:tc|rcon)_log10\(.*\)\)(?=\);)"), "tc_min"),
)
#: (a loop or an assignment as its unit writes it, the same with the bound): WSM6R's two, Kessler's one.
LOOPS = (
    ("if (numdt >= mstep) mstep = numdt;", f"if (numdt >= mstep) mstep = min({MOST}, numdt);"),
    ("if (numdt >= mstepc) mstepc = numdt;", f"if (numdt >= mstepc) mstepc = min({MOST}, numdt);"),
    ("while (nfall > 0) {", f"for (int passes = 0; nfall > 0 && passes < {MOST}; ++passes) {{"),
)


def applies() -> bool:
    """Whether this process compiles the bounds: any run but strict numerics and ``GPUWM_WRF_EXACT=1``."""
    from woof import numerics
    from woof.wrf_exact import ENABLED
    return not (ENABLED or numerics.peek() == "strict")


def bounded(source: str) -> str:
    """``source`` with every pass count at most :data:`MOST`, where the ordinary fast text is compiled; no line is added."""
    if not applies():
        return source
    return _bounded(source)


def _bounded(source: str) -> str:
    for count, minimum in COUNTS:
        if isinstance(count, str):
            source = source.replace(count, f"{minimum}({MOST}, {count})")
        else:
            source = count.sub(lambda found: f"{minimum}({MOST}, {found.group(0)})", source)
    for loop, counted in LOOPS:
        source = source.replace(loop, counted)
    return source
