"""NOAA's limit on the stability of the lowest layer over calm, cold ground, by name, for the MYNN surface layers.

In calm air over snow the surface layer's exchange of heat can fall to almost nothing. The ground then cools without the
air above it, and the colder it gets the less it exchanges. MYNN's surface layer lets z/L, the stability of its lowest
layer, go to 20. NOAA's GFS holds it at

    0.3 / sqrt(k),   k = the grid spacing over 3 km, at most 1, times f, at least 0.05
    f = sqrt(r * g), r = (roughness length - 0.1 m) / 0.9 m, from 0 to 1, g = green cover, at least 0.1

so at 1.34 over open snow at 3 km and nearer 0.3 over forest, and the air and the ground stay coupled. The limit is that
of ``sfc_diff.f`` in NOAA's GFS physics (US government code), as woof's GFS surface layer has it; the need for one over
land is described by Zheng et al. (2017), Mon. Wea. Rev. 145, 3969-3987, doi 10.1175/MWR-D-16-0438.1. MYNN's own stability
functions stay, over every surface.

MPAS-A's MYNN surface layer has it in correct mode, as finding ``RP11`` (driver_v842.CORRECTIONS_V842): the suites with
that surface layer and Noah. RRFS's MYNN-SFC, whose suites have the RUC land surface, keeps the scheme's own limit unless
``WOOF_HEX_STABLE_SURFACE=gfs`` asks for it; ``mynn`` there gives any suite the scheme's own.
"""
from __future__ import annotations

import os
import re

ENV = "WOOF_HEX_STABLE_SURFACE"
FORMS = ("mynn", "gfs")
#: The finding of correct mode that gives MPAS-A's MYNN surface layer the limit.
FINDING = "RP11"

_LIMIT = """// The GFS limit on z/L in stable air (hexcore.mpasphys.stable_surface); green: cover, 0 to 1.
// A literal divisor becomes a multiply by its reciprocal on the newer cards, one bit off the quotient of the older ones.
__device__ __constant__ float hex_gfs_zol_spacing = 3000.f;
__device__ __constant__ float hex_gfs_zol_roughness = 0.9f;
__device__ __forceinline__ float hex_gfs_zol_limit(float dx, float z0, float green) {
    float k = fminf(dx / hex_gfs_zol_spacing, 1.f);
    float rough = fminf(fmaxf((z0 - 0.1f) / hex_gfs_zol_roughness, 0.f), 1.f);
    k = fminf(fmaxf(k * sqrtf(rough * fmaxf(green, 0.1f)), 0.05f), k);
    return 0.3f / sqrtf(k);
}
"""
#: Where each routine has its final z/L in stable air, after the solver.
_FINAL = "zol = fmaxf(zol,0x0.0p+0f);\nzol = fminf(zol,0x1.4000000000000p+4f);\nzolzt = "


def form(named=None, corrections=()) -> str:
    """mynn or gfs: the caller's, else the environment's, else gfs where correct mode applies RP11 and mynn elsewhere."""
    chosen = (named if named is not None else os.environ.get(ENV, "")).strip().lower()
    chosen = chosen or ("gfs" if FINDING in corrections else "mynn")
    if chosen not in FORMS:
        raise ValueError(f"{ENV}={chosen!r} is not one of {', '.join(FORMS)}")
    return chosen


def refuse(scheme: str) -> None:
    """A surface layer without this form says so, and does not run as if the name had been obeyed."""
    if form() != "mynn":
        raise ValueError(f"{ENV}={form()} is for the MYNN surface layers; {scheme} has no such form. Unset it, or choose a "
                         "suite with MYNN")


def _limit(source: str, greens) -> str:
    parts = source.split(_FINAL)
    if len(parts) != len(greens) + 1:
        raise ValueError(f"stable surface: {len(parts) - 1} places for the limit in the source, {len(greens)} expected")
    out = parts[0]
    for green, part in zip(greens, parts[1:]):
        out += _FINAL.replace("zolzt = ", f"zol = fminf(zol,hex_gfs_zol_limit(dx,zntstoch,{green}));\nzolzt = ") + part
    first = re.search(r"^__device__ __noinline__ ", out, re.M)
    if first is None:
        raise ValueError("stable surface: the source has no device function")
    return out[:first.start()] + _LIMIT + out[first.start():]


def noaa_source(source: str) -> str:
    """The limit in MYNN-SFC's land, water and ice routines. Its ``sigmaf`` carries the green cover in per cent."""
    absent = "sigmaf_1 = 0x0.0p+0f;"
    if source.count(absent) != 1:
        raise ValueError("stable surface: the source has no one place for the green cover")
    return _limit(source.replace(absent, "sigmaf_1 = 0.01f * sigmaf;"), ("sigmaf", "0.f", "0.f"))


def mmm_source(source: str) -> str:
    """The limit in MPAS-A's MYNN surface layer, whose columns get the green cover in per cent as one more argument."""
    name = "m_sf_mynn_run"
    lines = source.splitlines(keepends=True)
    seen = {"declared": 0, "called": 0}
    for i, line in enumerate(lines):
        if line.startswith("__device__") and f" {name}(" in line:
            value, what = "float green_percent", "declared"
        elif line.startswith(name + "("):
            value, what = "green_percent[i]", "called"
        else:
            continue
        end = line.rfind(")")
        lines[i] = line[:end] + ", " + value + line[end:]
        seen[what] += 1
    source, kernels = re.subn(r'(extern "C" __global__ void sf_mynn_columns\([^)]*)(\)\s*\{)', r"\1, const float *green_percent\2",
                              "".join(lines))
    if (seen["declared"], seen["called"], kernels) != (2, 1, 1):
        raise ValueError(f"stable surface: the column routine is not where it was ({seen}, {kernels})")
    return _limit(source, ("0.01f * green_percent",))


def noaa_fields(surface: dict) -> dict:
    """MYNN-SFC's fields from MPAS's surface pool, with the green cover where the limit needs it."""
    return {**surface, "sigmaf": "vegfra"} if form() == "gfs" else surface
