# SPDX-License-Identifier: Apache-2.0
"""Fields for the hillclimb scorer: one common form for every forecast and analysis, and the observation operator.

Every source (a hex forecast frame, a GFS forecast or analysis, ERA5) is brought to the same *stack*: temperature,
winds and height on the scorer's 21 pressure levels plus the surface fields, on the 0.5 degree work grid (latitudes
ascending from -90). The scored 1.5 degree fields and the model equivalents of the observations are then taken from
that stack by one piece of code, so no source is scored by a different rule from another.

Hex frames are remapped from the mesh onto the work grid by the Rust converter (``rw_mpas_convert``, through
``woof hex export``); GRIB is decoded by the Rust bridges ``grib2_inventory`` and ``grib2_dump``. The scorer's
arithmetic on the gridded arrays (pressure interpolation, sea-level reduction, the operator) is numpy on the CPU,
in float64, and runs off any forecast path.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from ..netcdf_lock import NETCDF

G = 9.80665
RD = 287.04
KAPPA = 2.0 / 7.0   # the WRF-shaped frame's R_d / c_p (rd = 287, cp = 7 rd / 2)
LAPSE = 0.0065

LAT05 = np.linspace(-90.0, 90.0, 361)
LON05 = np.arange(720) * 0.5
LAT15 = LAT05[::3]
LON15 = LON05[::3]
LAT10 = np.arange(-89.5, 90.0, 1.0)
LON10 = np.arange(0.5, 360.0, 1.0)

FIELD_VARS = ("z500", "t850", "t500", "mslp", "u850", "v850", "u250", "v250", "t2m")


def levels_pa(scorer: dict) -> np.ndarray:
    return np.asarray(scorer["pressure_levels_hpa"], dtype=np.float64) * 100.0


def to15(field05: np.ndarray) -> np.ndarray:
    """The 1.5 degree field: every third point of the 0.5 degree grid (both start at -90 and 0)."""

    assert field05.shape[-2:] == (361, 720), field05.shape
    return np.ascontiguousarray(field05[..., ::3, ::3])


# ------------------------------------------------------------------------------------------------ pressure interpolation

def interp_log_p(logp: np.ndarray, values: np.ndarray, target_pa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values at target pressures by linear interpolation in ln p; ``logp`` decreasing along axis 0.

    Returns (values[T, ...], below[T, ...]) where ``below`` marks targets below the lowest level (filled from the
    lowest level, the caller extrapolates) and targets above the top are NaN.
    """

    k = logp.shape[0]
    out = np.empty((len(target_pa),) + logp.shape[1:], dtype=np.float64)
    below = np.zeros(out.shape, dtype=bool)
    for t, p in enumerate(np.asarray(target_pa, dtype=np.float64)):
        lp = math.log(p)
        k0 = (logp > lp).sum(axis=0) - 1          # last level with pressure above the target
        under = k0 < 0
        top = k0 >= k - 1
        kk = np.clip(k0, 0, k - 2)
        l0 = np.take_along_axis(logp, kk[None], 0)[0]
        l1 = np.take_along_axis(logp, kk[None] + 1, 0)[0]
        v0 = np.take_along_axis(values, kk[None], 0)[0]
        v1 = np.take_along_axis(values, kk[None] + 1, 0)[0]
        w = (lp - l0) / (l1 - l0)
        res = v0 + w * (v1 - v0)
        res = np.where(under, values[0], res)
        res = np.where(top, np.nan, res)
        out[t] = res
        below[t] = under
    return out, below


def mslp_reduce(psfc: np.ndarray, zsfc: np.ndarray, tv_low: np.ndarray, z_low: np.ndarray) -> np.ndarray:
    """Mean sea-level pressure from the surface: the lowest level's virtual temperature carried to the ground and
    to sea level at 6.5 K/km, with Shuell's warm cap (290.66 K), hypsometric over the mean of the two."""

    t_s = tv_low + LAPSE * (z_low - zsfc)
    t_0 = t_s + LAPSE * zsfc
    cap = 290.66
    warm = (t_0 > cap) & (t_s <= cap)
    hot = (t_0 > cap) & (t_s > cap)
    t_0 = np.where(warm, cap, t_0)
    t_0 = np.where(hot, cap - 0.005 * (t_s - cap) ** 2, t_0)
    return psfc * np.exp(G * zsfc / (RD * 0.5 * (t_s + t_0)))


# ------------------------------------------------------------------------------------------------------- hex frames

def _sorted_axes(lat: np.ndarray, lon: np.ndarray, want_lat: np.ndarray, want_lon: np.ndarray):
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.mod(np.asarray(lon, dtype=np.float64), 360.0)
    jo = np.argsort(lat)
    io = np.argsort(lon)
    if not (np.allclose(lat[jo], want_lat, atol=1e-6) and np.allclose(lon[io], want_lon, atol=1e-6)):
        raise ValueError(f"grid {lat.min()}..{lat.max()} x {lon.min()}..{lon.max()} ({len(lat)} x {len(lon)}) "
                         "is not the scorer's grid")
    return jo, io


def stack_from_wrfout(path: Path, scorer: dict) -> dict[str, np.ndarray]:
    """The scorer stack of one exported hex frame on the 0.5 degree work grid."""

    import netCDF4  # local: the scorer is opt-in

    with NETCDF, netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        jo, io = _sorted_axes(d["lat"][:], d["lon"][:], LAT05, LON05)

        def grab(name):
            a = np.asarray(d[name][0], dtype=np.float64)
            return a[..., jo, :][..., io]

        p = grab("P") + grab("PB")
        theta = grab("T") + 300.0
        tk = theta * (p / 1.0e5) ** KAPPA
        qv = np.maximum(grab("QVAPOR"), 0.0)
        tv = tk * (1.0 + 0.608 * qv)
        zw = (grab("PH") + grab("PHB")) / G
        z = 0.5 * (zw[:-1] + zw[1:])
        if "RADAR_U_EARTH" in d.variables:
            u = grab("RADAR_U_EARTH")
            v = grab("RADAR_V_EARTH")
        else:   # staggered, grid-relative = earth-relative on a lat-lon grid
            U = grab("U")
            V = grab("V")
            u = 0.5 * (U[..., :-1] + U[..., 1:])
            v = 0.5 * (V[:, :-1, :] + V[:, 1:, :])
        psfc = grab("PSFC")
        zsfc = grab("HGT")
        t2 = grab("T2")
        u10 = grab("U10")
        v10 = grab("V10")
        rain = grab("RAINC") + grab("RAINNC")
    targets = levels_pa(scorer)
    logp = np.log(p)
    T, below = interp_log_p(logp, tk, targets)
    U_, _ = interp_log_p(logp, u, targets)
    V_, _ = interp_log_p(logp, v, targets)
    Z, _ = interp_log_p(logp, z, targets)
    # below the lowest level: the standard lapse rate from the lowest level (only masked or rare points use it)
    t_low, z_low, p_low = tk[0], z[0], p[0]
    for i, pt in enumerate(targets):
        t_ext = t_low * (pt / p_low) ** (RD * LAPSE / G)
        z_ext = z_low + (t_low - t_ext) / LAPSE
        T[i] = np.where(below[i], t_ext, T[i])
        Z[i] = np.where(below[i], z_ext, Z[i])
    mslp = mslp_reduce(psfc, zsfc, tv[0], z[0])
    return {"T": T, "U": U_, "V": V_, "Z": Z, "psfc": psfc, "zsfc": zsfc, "t2m": t2, "u10": u10, "v10": v10,
            "mslp": mslp, "rain": rain}


def rain_from_wrfout(path: Path) -> np.ndarray:
    """Accumulated rain (mm) of an exported frame on the 1 degree rain grid."""

    import netCDF4

    with NETCDF, netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        jo, io = _sorted_axes(d["lat"][:], d["lon"][:], LAT10, LON10)
        r = np.asarray(d["RAINC"][0], np.float64) + np.asarray(d["RAINNC"][0], np.float64)
    return r[jo][:, io]


# ------------------------------------------------------------------------------------------------------------- GRIB

def grib_inventory(exe: Path, path: Path) -> list[dict]:
    import subprocess

    out = subprocess.run([str(exe), str(path)], check=True, capture_output=True, text=True).stdout
    rows = [ln for ln in out.splitlines() if ln and not ln.startswith("#")]
    head = rows[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in rows[1:]]


def grib_decode(dump_exe: Path, inv_exe: Path, path: Path, scratch: Path) -> list[tuple[dict, np.ndarray]]:
    """Every field of a GRIB2 file as (inventory row, array[lat ascending, lon from 0]) through the Rust bridges."""

    import shutil
    import subprocess

    inv = grib_inventory(inv_exe, path)
    if scratch.exists():
        shutil.rmtree(scratch)
    subprocess.run([str(dump_exe), str(path), str(scratch)] + [r["index"] for r in inv], check=True,
                   capture_output=True)
    out = []
    for r in inv:
        nx, ny = int(r["nx"]), int(r["ny"])
        a = np.fromfile(scratch / f"field-{int(r['index']):04d}.f64le", dtype="<f8").reshape(ny, nx)
        lat1 = float(r["lat1"])
        scan = int(str(r.get("scan_mode") or "0"), 0)
        if not (scan & 0x40):      # rows run north to south: turn them to the scorer's ascending latitudes
            a = a[::-1]
        elif lat1 > 0:
            raise ValueError(f"GRIB field {r.get('name')}: scan mode {scan:#x} with first latitude {lat1}")
        a = np.where(np.abs(a) > 1e20, np.nan, a)
        out.append((r, a))
    shutil.rmtree(scratch, ignore_errors=True)
    return out


def stack_from_grib_fields(fields: list[tuple[dict, np.ndarray]], scorer: dict) -> dict[str, np.ndarray]:
    """The scorer stack from decoded GFS 0.5 degree messages (pressure levels, surface, 2 m, 10 m, mean sea level)."""

    targets = levels_pa(scorer)
    want = {float(p): i for i, p in enumerate(targets)}
    T = np.full((len(targets), 361, 720), np.nan)
    U, V, Z = T.copy(), T.copy(), T.copy()
    st: dict[str, np.ndarray] = {}
    for r, a in fields:
        if a.shape != (361, 720):
            continue
        key = (int(r["discipline"]), int(r["category"]), int(r["parameter"]))
        lt = int(r["level_type"])
        lv = float(r["level_value"])
        if lt == 100 and lv in want:
            i = want[lv]
            if key == (0, 0, 0):
                T[i] = a
            elif key == (0, 2, 2):
                U[i] = a
            elif key == (0, 2, 3):
                V[i] = a
            elif key == (0, 3, 5):
                Z[i] = a
        elif lt == 101 and key == (0, 3, 1):
            st["mslp"] = a
        elif lt == 1 and key == (0, 3, 0):
            st["psfc"] = a
        elif lt == 1 and key == (0, 3, 5):
            st["zsfc"] = a
        elif lt == 103 and key == (0, 0, 0) and lv == 2:
            st["t2m"] = a
        elif lt == 103 and key == (0, 2, 2) and lv == 10:
            st["u10"] = a
        elif lt == 103 and key == (0, 2, 3) and lv == 10:
            st["v10"] = a
        elif lt == 1 and key == (0, 1, 8):
            st.setdefault("apcp", {})[r.get("forecast_time", "")] = a
    st.update({"T": T, "U": U, "V": V, "Z": Z})
    return st


# ------------------------------------------------------------------------------------------------------ scored fields

def fields15(stack: dict[str, np.ndarray], scorer: dict) -> dict[str, np.ndarray]:
    targets = list(np.asarray(scorer["pressure_levels_hpa"], dtype=float))

    def lev(name, hpa):
        return to15(stack[name][targets.index(float(hpa))])

    out = {"z500": lev("Z", 500), "t850": lev("T", 850), "t500": lev("T", 500), "u850": lev("U", 850),
           "v850": lev("V", 850), "u250": lev("U", 250), "v250": lev("V", 250)}
    for name in ("mslp", "t2m"):
        if name in stack:
            out[name] = to15(stack[name])
    return out


# ----------------------------------------------------------------------------------------------- observation operator

def _bilinear(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bilinear interpolation on the 0.5 degree work grid, periodic in longitude; field[..., 361, 720]."""

    y = (np.clip(lat, -90.0, 90.0) + 90.0) / 0.5
    x = np.mod(lon, 360.0) / 0.5
    j0 = np.clip(np.floor(y).astype(int), 0, 359)
    i0 = np.floor(x).astype(int) % 720
    i1 = (i0 + 1) % 720
    wy = y - j0
    wx = x - np.floor(x)
    f00 = field[..., j0, i0]
    f01 = field[..., j0, i1]
    f10 = field[..., j0 + 1, i0]
    f11 = field[..., j0 + 1, i1]
    return (1 - wy) * ((1 - wx) * f00 + wx * f01) + wy * ((1 - wx) * f10 + wx * f11)


def obs_equivalents(stack: dict[str, np.ndarray], obs: dict[str, dict[str, np.ndarray]], scorer: dict
                    ) -> dict[str, dict[str, np.ndarray]]:
    """Model equivalents of one valid time's observations, aligned with the observation arrays (NaN = no value)."""

    cfg = scorer["obs"]
    targets = levels_pa(scorer)
    logp_lev = np.log(targets)
    pmin, pmax = (float(x) * 100.0 for x in cfg["upper_air_hpa"])
    out: dict[str, dict[str, np.ndarray]] = {}
    for fam in ("raob", "aircraft"):
        o = obs.get(fam)
        if o is None or len(o["lat"]) == 0:
            continue
        lat, lon, p = o["lat"], o["lon"], o["p_pa"]
        colT = _bilinear(stack["T"], lat, lon)          # [levels, n]
        colU = _bilinear(stack["U"], lat, lon)
        colV = _bilinear(stack["V"], lat, lon)
        ps = _bilinear(stack["psfc"], lat, lon)
        lp = np.log(np.clip(p, 1.0, None))
        k0 = (logp_lev[:, None] > lp[None, :]).sum(axis=0) - 1
        ok = (k0 >= 0) & (k0 < len(targets) - 1) & (p >= pmin) & (p <= pmax) & (p <= ps)
        kk = np.clip(k0, 0, len(targets) - 2)
        n = np.arange(len(p))
        w = (lp - logp_lev[kk]) / (logp_lev[kk + 1] - logp_lev[kk])

        def at(col):
            v = col[kk, n] + w * (col[kk + 1, n] - col[kk, n])
            return np.where(ok, v, np.nan)

        out[fam] = {"t": at(colT), "u": at(colU), "v": at(colV)}
    o = obs.get("surface")
    if o is not None and len(o["lat"]):
        lat, lon = o["lat"], o["lon"]
        zm = _bilinear(stack["zsfc"], lat, lon)
        elev = o["elev_m"]
        dz = zm - elev
        ok = np.isfinite(elev) & (np.abs(dz) <= float(cfg["surface_height_tolerance_m"]))
        t2 = _bilinear(stack["t2m"], lat, lon) + float(cfg["surface_lapse_rate_k_per_m"]) * dz
        out["surface"] = {"t": np.where(ok, t2, np.nan),
                          "u": np.where(ok, _bilinear(stack["u10"], lat, lon), np.nan),
                          "v": np.where(ok, _bilinear(stack["v10"], lat, lon), np.nan)}
    return out


def daily_rain_from_05(acc05_a: np.ndarray, acc05_b: np.ndarray) -> np.ndarray:
    """A 0.5 degree accumulation difference averaged onto the 1 degree rain grid (weights 1/4, 1/2, 1/4 per axis)."""

    d = np.maximum(acc05_b - acc05_a, 0.0)
    w = np.array([0.25, 0.5, 0.25])
    out = np.zeros((180, 360))
    for a, wa in enumerate(w):
        for b, wb in enumerate(w):
            out += wa * wb * d[2 * np.arange(180)[:, None] + a, (2 * np.arange(360)[None, :] + b) % 720]
    return out
