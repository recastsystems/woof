#!/usr/bin/env python3
"""Write the GFS v17 127-layer vertical coordinate as a hex vertical declaration (packaged as ``gfs-v17-l127``).

GFS v17 runs FV3 on 127 hybrid sigma-pressure layers whose interfaces are p_k = ak_k + bk_k * ps, read from NOAA's
global_hyblev.l128.txt (128 interfaces; the top one at ak = 0.999 Pa, bk = 0; bk reaches 0 at 70 hPa). MPAS is a
height coordinate, so each interface is placed at the height of its pressure in one reference column: ps = 101325 Pa
in the US Standard Atmosphere 1976 (a US government publication), in geopotential metres, which is the height MPAS's
constant-gravity coordinate measures. The lowest layer is then about 21 m deep and the lid about 79 km.

Over terrain the layers keep their thickness, as GFS's do. GFS's terrain term is bk * ps, so near the ground its
layers over a 500 hPa surface are as deep in metres as at sea level. MPAS's terrain term decays as
ah(z) = cos^6(pi z / 2 zh), whose steepest slope is 2.44 / zh per metre, and its coordinate-surface smoothing takes
nsm + k + 1 passes at level k, so at 127 levels it smooths several times more at a given height than MPAS's 55-level
designs. With zh at GFS's bk = 0 height (18,441.6 m, 70 hPa) and that smoothing, the layers 1-2 km over the 60 km
mesh's Karakoram (5,375 m) were held at the 0.3 floor (45-57 m against GFS's 150-190 m) and the 360 s step went to
negative density there at +5.4 h (2024-05-21 00Z, cell 7119, levels 37-44). So zh is MPAS's own 30 km and the
coordinate surfaces are not smoothed: no layer of the 60 km mesh is under 0.55 of its GFS depth (0.30 before; 1,464
columns under 0.5 before, none now). Above 30 km the surfaces are flat.

The upper absorbing layer is MPAS's w-damping as the UFS MPAS configuration sets it (config_zd 22000 m,
config_xnutr 0.2, public namelist.atmosphere of the 60 km x1.163842 case). ``--sponge`` (the packaged declaration)
adds MPAS's CAM top diffusion on the top 8 levels and Rayleigh damping of u on the top 6 at 5 days, the sponge the
packaged l127-v3 carries: the 60 km 24 h run from GFS 2024-05-21 00Z ran with it (zonal-mean u within 2.1 m/s and T
within 1.1 K of the GFS analysis up to 0.1 hPa at +24 h, global means). The form without it has not run past step 0.

The level file is NOAA fix data (US government work): https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/
global_hyblev.l128.txt, sha256 abdcdfc7e8e8e322def5e56d51bbea661451c7335fa8bde147eebda9f7cd9ec2.

Usage: python tools/gfs_l127_vertical_spec.py --hyblev global_hyblev.l128.txt --out gfs-v17-l127.json [--sponge]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HYBLEV_SHA256 = "abdcdfc7e8e8e322def5e56d51bbea661451c7335fa8bde147eebda9f7cd9ec2"
REFERENCE_PS_PA = 101325.0

# US Standard Atmosphere 1976 to 84.852 km geopotential: (base height m, lapse rate K/m).
_USSA_LAYERS = ((0.0, -0.0065), (11000.0, 0.0), (20000.0, 0.001), (32000.0, 0.0028), (47000.0, 0.0),
                (51000.0, -0.0028), (71000.0, -0.002), (84852.0, None))
_G0 = 9.80665
_R_AIR = 8314.32 / 28.9644  # USSA 1976: R* / M0


def _ussa_bases() -> list[tuple[float, float, float, float]]:
    t, p, out = 288.15, 101325.0, []
    for (h0, lapse), (h1, _) in zip(_USSA_LAYERS[:-1], _USSA_LAYERS[1:]):
        out.append((h0, lapse, t, p))
        dz = h1 - h0
        if lapse == 0.0:
            p = p * math.exp(-_G0 * dz / (_R_AIR * t))
        else:
            t1 = t + lapse * dz
            p = p * (t1 / t) ** (-_G0 / (_R_AIR * lapse))
            t = t1
    return out


def ussa_height_m(p_pa: float) -> float:
    """Geopotential height (m) of pressure ``p_pa`` (Pa) in the US Standard Atmosphere 1976, 0 to 84.852 km."""
    bases = _ussa_bases()
    for i, (h0, lapse, t0, p0) in enumerate(bases):
        last = i + 1 == len(bases)
        if last or p_pa > bases[i + 1][3]:
            if lapse == 0.0:
                return h0 + _R_AIR * t0 / _G0 * math.log(p0 / p_pa)
            return h0 + t0 / lapse * ((p_pa / p0) ** (-_R_AIR * lapse / _G0) - 1.0)
    raise ValueError(p_pa)


def read_hyblev(text: str) -> list[tuple[float, float]]:
    """(ak Pa, bk) per interface, surface first, as many as the header's count."""
    rows = text.splitlines()
    count = int(rows[0].split()[1])
    return [(float(r.split()[0]), float(r.split()[1])) for r in rows[1:1 + count]]


#: MPAS-A's own hybrid transition height (its default config_hybrid_top_z), not GFS's bk = 0 height: see the module note.
HYBRID_TRANSITION_M = 30000.0


def build(pairs: list[tuple[float, float]], sponge: bool = False) -> dict:
    pressures = [ak + bk * REFERENCE_PS_PA for ak, bk in pairs]
    z = [0.0] + [round(ussa_height_m(p), 3) for p in pressures[1:]]
    spec = {
        "schema": "gpuwm-hex.vertical-spec/v1",
        "n_vert_levels": len(z) - 1,
        "ztop_m": z[-1],
        "scheme": "specified",
        "specified_interfaces_m": z,
        "interface_projection": "linear_interpolation",
        "terrain_smoothing_passes": 1,
        "smooth_surfaces": False,
        "surface_smoothing_passes": 30,
        "minimum_layer_fraction": 0.3,
        "hybrid_coordinate": True,
        "hybrid_transition_height_m": HYBRID_TRANSITION_M,
        "rayleigh_xnutr": 0.2,
        "rayleigh_damping_start_m": 22000.0,
        "theta_adv_order": 3,
        "coef_3rd_order": 0.25,
    }
    if sponge:
        spec["schema"] = "gpuwm-hex.vertical-spec/v3"
        spec["sponge"] = {"cam_coefficient": 0.2, "cam_damping_levels": 8, "rayleigh_u": True,
                          "rayleigh_u_levels": 6, "rayleigh_u_timescale_days": 5.0}
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hyblev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sponge", action="store_true")
    args = parser.parse_args(argv)
    raw = args.hyblev.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HYBLEV_SHA256:
        raise SystemExit(f"{args.hyblev}: sha256 {digest} is not NOAA's published global_hyblev.l128.txt")
    spec = build(read_hyblev(raw.decode("ascii")), sponge=args.sponge)
    args.out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    z = spec["specified_interfaces_m"]
    print(f"{spec['n_vert_levels']} layers, lid {z[-1]:.1f} m, lowest layer {z[1]:.1f} m, "
          f"hybrid transition {spec['hybrid_transition_height_m']:.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
