# SPDX-License-Identifier: Apache-2.0
"""What ``woof sensitivity`` can be asked about: a model field, or what a forecaster looks at.

A measure J is the mean of one quantity over an area at the window's end.  The
quantity is a prognostic field (``thp``, ``qv``, ``u`` ...; also over a range of
levels) or one of :data:`QUANTITIES`:

``rain``    the rain that reached the ground during the window, mm
``t2``      the temperature at 2 m, K
``q2``      the vapour mixing ratio at 2 m, kg/kg
``u10``, ``v10``  the wind at 10 m along the grid, m/s
``wind10``  the wind speed at 10 m, m/s
``gust``    a smooth 10 m gust, m/s: the wind speed plus 7.71 friction
            velocities, more over a heated surface (the run's gust map draws the
            lower of this and the wind its turbulence can bring down)
``refl``    the largest radar reflectivity of the column, dBZ, from the
            Thompson scheme's rain, snow and graupel; clear air counts as 0

A measure gives its value for a state and the pairs (array, dJ/darray) that
``Adjoint.gradient`` starts its reverse sweep from.  For ``rain`` ... ``wind10`` the
array is the engine's own; ``gust`` and ``refl`` carry the hand-written
derivative of their formula.  ``refl`` holds the level of the largest
reflectivity, the air density, the snow's temperature and the graupel's number;
``gust`` holds the height of the boundary layer.

The area is given as index ranges, or as a place: a point and a radius, or a
latitude and longitude box, on a domain that has latitudes and longitudes.
"""
from __future__ import annotations

import dataclasses
import math
import re

import numpy as np

__all__ = ["QUANTITIES", "Area", "Measure", "parse", "area_from_place", "steps_for", "names"]

#: name -> (unit, words, fields of the engine it needs)
QUANTITIES = {
    "rain": ("mm", "rain on the ground during the window"),
    "t2": ("K", "temperature at 2 m"),
    "q2": ("kg kg-1", "vapour mixing ratio at 2 m"),
    "u10": ("m s-1", "10 m wind along the grid's rows"),
    "v10": ("m s-1", "10 m wind along the grid's columns"),
    "wind10": ("m s-1", "10 m wind speed"),
    "gust": ("m s-1", "10 m gust"),
    "refl": ("dBZ", "largest radar reflectivity of the column"),
}
#: The unit of each prognostic field a measure can name.
FIELD_UNITS = {"u": "m s-1", "v": "m s-1", "w": "m s-1", "thp": "K", "mup": "Pa", "php": "m2 s-2", "qv": "kg kg-1",
               "qc": "kg kg-1", "qr": "kg kg-1", "qi": "kg kg-1", "qs": "kg kg-1", "qg": "kg kg-1", "ni": "kg-1",
               "nr": "kg-1", "tslb": "K", "smois": "m3 m-3", "sh2o": "m3 m-3", "tsk": "K"}


def names() -> str:
    return ", ".join(QUANTITIES)


@dataclasses.dataclass(frozen=True)
class Area:
    """Where a measure is averaged: a weight per column (summing to 1) and the words that say it."""

    weight: np.ndarray        # (ny, nx), float64
    words: str
    ring: dict | None = None  # what a map draws round it: {"lat","lon","radius_km"} or {"box": (S, N, W, E)}


def _great_circle_km(lat0, lon0, lat, lon):
    r = np.pi / 180.0
    a = (np.sin(0.5 * r * (lat - lat0)) ** 2
         + np.cos(r * lat0) * np.cos(r * lat) * np.sin(0.5 * r * (lon - lon0)) ** 2)
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def area_from_place(lat, lon, *, at=None, radius_km: float = 25.0, box=None, edge: int = 5) -> Area:
    """The columns within ``radius_km`` of ``at`` (latitude, longitude), or inside ``box`` (S, N, W, E).

    Refused by name: a place outside the domain, one that reaches the outer ``edge`` columns (there the parent
    model sets the forecast, not the start), and one that holds no column.
    """
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    ny, nx = lat.shape
    if at is not None:
        la, lo = float(at[0]), float(at[1])
        inside = _great_circle_km(la, lo, lat, lon) <= float(radius_km)
        words = f"within {radius_km:g} km of {la:g}, {lo:g}"
        ring = {"lat": la, "lon": lo, "radius_km": float(radius_km)}
    else:
        s, n, w, e = (float(x) for x in box)
        if not (s < n and -90 <= s and n <= 90):
            raise ValueError(f"--box {s:g},{n:g},{w:g},{e:g}: give SOUTH,NORTH,WEST,EAST with south below north")
        inside = (lat >= s) & (lat <= n) & (((lon - w) % 360.0) <= ((e - w) % 360.0))
        words = f"in {s:g} to {n:g} N, {w:g} to {e:g} E"
        ring = {"box": (s, n, w, e)}
    if not inside.any():
        raise ValueError(f"no model column lies {words}: the domain spans {lat.min():.2f} to {lat.max():.2f} N, "
                         f"{lon.min():.2f} to {lon.max():.2f} E, {_spacing_km(lat, lon):.1f} km apart")
    core = np.zeros((ny, nx), dtype=bool)
    core[edge:ny - edge, edge:nx - edge] = True
    if (inside & ~core).any():
        raise ValueError(f"the area {words} reaches the {edge} columns along the edge of the domain, where the "
                         "forecast is set by the parent model: move it inward or make it smaller")
    return Area(inside / float(inside.sum()), f"{words} ({int(inside.sum())} columns)", ring)


def _spacing_km(lat, lon) -> float:
    return float(_great_circle_km(lat[0, 0], lon[0, 0], lat[0, 1], lon[0, 1]))


def steps_for(minutes: float, dt: float) -> int:
    """The number of ``dt``-second steps in ``minutes`` (at least 1)."""
    if not (minutes > 0.0 and math.isfinite(minutes)):
        raise ValueError(f"--minutes {minutes:g}: give more than 0 minutes")
    return max(1, int(round(60.0 * float(minutes) / float(dt))))


def _range(text: str, n: int, what: str) -> slice:
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", text.strip())
    if not m:
        raise ValueError(f"cannot read the {what} range {text!r}: it is A-B, both included, counted from 0")
    lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
    if not lo <= hi < n:
        raise ValueError(f"{what} range {text} is outside 0..{n - 1}")
    return slice(lo, hi + 1)


def parse(text: str, shapes: dict) -> tuple[str, tuple | None]:
    """``NAME`` or ``NAME:ranges`` -> (name, one slice per axis or None).

    ``shapes`` maps each name to its shape: the ranges are levels, rows and columns for a field with levels and
    rows and columns for one without.
    """
    m = re.fullmatch(r"([a-z0-9_]+)(?::(.+))?", text.strip())
    if not m:
        raise ValueError(f"cannot read the measure {text!r}: expected NAME or NAME:k0-k1,j0-j1,i0-i1")
    name, ranges = m.group(1), m.group(2)
    if name not in shapes:
        fields = ", ".join(k for k in shapes if k not in QUANTITIES)
        raise ValueError(f"{name!r} is not a measure: it is one of {names()}, or a model field ({fields})")
    shape = shapes[name]
    if ranges is None:
        return name, None
    parts = ranges.split(",")
    if len(parts) != len(shape):
        axes = "levels, rows and columns" if len(shape) == 3 else "rows and columns"
        raise ValueError(f"the box of {name} needs {len(shape)} ranges, {axes} (its shape is {tuple(shape)})")
    what = ("level", "row", "column")[3 - len(shape):]
    return name, tuple(_range(p, n, w) for p, n, w in zip(parts, shape, what))


class Measure:
    """J for one state, and where its reverse sweep starts.

    ``box`` is index ranges (:func:`parse`) or None; ``area`` an :class:`Area` or None; ``levels`` a slice of model
    levels for a field that has them.
    """

    def __init__(self, name: str, shape, *, box=None, area: Area | None = None, levels: slice | None = None):
        self.name, self.shape = name, tuple(int(n) for n in shape)
        self.unit = QUANTITIES[name][0] if name in QUANTITIES else FIELD_UNITS.get(name, "")
        self.words = QUANTITIES[name][1] if name in QUANTITIES else f"model field {name}"
        self.area = area
        self._w = None
        self._rain0 = None
        if box is not None and (area is not None or levels is not None):
            raise ValueError("give index ranges in --measure, or a place and a layer, not both")
        if levels is not None and len(self.shape) != 3:
            raise ValueError(f"{name} has no levels: leave out the layer")
        w = np.zeros(self.shape)
        if area is not None:
            ny, nx = area.weight.shape
            col = np.zeros(self.shape[-2:])           # a wind face takes its cell's weight: the last face has none
            col[:ny, :nx] = area.weight[:min(ny, col.shape[0]), :min(nx, col.shape[1])]
            w[(levels or slice(None)) if len(self.shape) == 3 else ()] = col
        elif box is not None:
            w[box] = 1.0
        else:
            w[(levels or slice(None)) if len(self.shape) == 3 else ()] = 1.0
        total = float(w.sum())
        if not total > 0.0:
            raise ValueError(f"the measure {name} averages over nothing")
        self.weight = w / total

    # -- the engine's arrays ----------------------------------------------------------------------
    def _weight(self):
        import cupy as cp
        if self._w is None:
            self._w = cp.asarray(self.weight)
        return self._w

    @staticmethod
    def _surface(state, name):
        fields = getattr(getattr(state, "physics", None), "fields", None)
        if not fields or name not in fields:
            raise ValueError(f"this run has no {name}: its physics has no surface scheme")
        return fields[name]

    def _rain(self, state):
        ny, nx = self.shape
        return state.scratch((ny, nx), "mp_rainnc")

    def start(self, state) -> None:
        """Note what the measure needs of the window's start (the rain already on the ground)."""
        if self.name == "rain":
            import cupy as cp
            self._rain0 = self._rain(state).astype(cp.float64, copy=True)

    def field(self, state):
        """The measured quantity at the state, as a float64 array of :attr:`shape`."""
        import cupy as cp
        n = self.name
        if n == "rain":
            now = self._rain(state).astype(cp.float64)
            return now if self._rain0 is None else now - self._rain0
        if n in ("t2", "q2", "u10", "v10"):
            return self._surface(state, n).astype(cp.float64)
        if n == "wind10":
            return self._wind10(state)[0]
        if n == "gust":
            return self._gust(state)[0]
        if n == "refl":
            return reflectivity(state)[0]
        from woof.ad.regional.session import get_field
        return get_field(state, n).astype(cp.float64)

    def value(self, state) -> float:
        import cupy as cp
        return float(cp.sum(self.field(state) * self._weight()))

    def seeds(self, state) -> list:
        """[(array, dJ/darray)] at the window's end."""
        n, w = self.name, self._weight()
        if n == "rain":
            return [(self._rain(state), w)]
        if n in ("t2", "q2", "u10", "v10"):
            return [(self._surface(state, n), w)]
        if n == "wind10":
            _, du, dv = self._wind10(state)
            return [(self._surface(state, "u10"), w * du), (self._surface(state, "v10"), w * dv)]
        if n == "gust":
            _, parts = self._gust(state)
            return [(self._surface(state, f), w * d) for f, d in parts.items()]
        if n == "refl":
            _, k, parts = reflectivity(state)
            import cupy as cp
            out = []
            for f, d in parts.items():
                s = cp.zeros(getattr(state, f).shape, dtype=cp.float64)
                cp.put_along_axis(s, k[None], (w * d)[None], axis=0)
                out.append((getattr(state, f), s))
            return out
        from woof.ad.regional.session import get_field
        return [(get_field(state, n), w)]

    def _wind10(self, state):
        import cupy as cp
        u, v = (self._surface(state, f).astype(cp.float64) for f in ("u10", "v10"))
        s = cp.sqrt(u * u + v * v)
        inv = cp.where(s > 1e-6, 1.0 / cp.maximum(s, 1e-6), 0.0)
        return s, u * inv, v * inv

    def _gust(self, state):
        """The surface-layer similarity gust (10 m wind + 7.71 sigma_u) and its derivatives: the map's gust picks a level of
        the column (``woof.ensemble.gust``) and has no derivative there."""
        import cupy as cp
        from woof.ensemble.gust import CP, C_UGN, GRAVITY, KARMAN, RD, RV
        f = {n: self._surface(state, n).astype(cp.float64) for n in ("ust", "hfx", "qfx", "t2", "q2", "psfc", "pblh")}
        wind, du, dv = self._wind10(state)
        eps = RD / RV
        c61 = 1.0 / eps - 1.0
        q = cp.maximum(f["q2"], 0.0)
        vf = (1.0 + q / eps) / (1.0 + q)
        theta = f["t2"] / (f["psfc"] / 1.0e5) ** (RD / CP)
        rho = f["psfc"] / (RD * f["t2"] * vf)
        d_h = (1.0 + c61 * (q / (1.0 + q))) / (rho * CP)
        d_q = c61 * theta / rho
        wthv = f["hfx"] * d_h + f["qfx"] * d_q
        us = cp.maximum(f["ust"], 0.0)
        heated = (wthv > 0.0) & (f["pblh"] > 0.0)
        b = cp.where(heated, f["pblh"] * KARMAN * GRAVITY / (24.0 * theta * vf), 0.0)
        sig = cp.cbrt(us ** 3 + b * cp.where(heated, wthv, 0.0))
        inv = cp.where(sig > 1e-6, 1.0 / cp.maximum(sig, 1e-6) ** 2, 0.0)
        return wind + C_UGN * sig, {"u10": du, "v10": dv, "ust": C_UGN * us * us * inv,
                                    "hfx": C_UGN * b * d_h * inv / 3.0, "qfx": C_UGN * b * d_q * inv / 3.0}


# -- radar -------------------------------------------------------------------------------------------
_AM_R, _AM_S, _AM_G = math.pi * 1000.0 / 6.0, 0.069, math.pi * 400.0 / 6.0
_ICE = (0.176 / 0.93) * (6.0 / math.pi) ** 2
_SA = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285, 0.31255, 0.000204, 0.003199, 0.0, -0.015952)
_SB = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141, 0.060366, 0.000079, 0.000594, 0.0, -0.003577)


def _moment(c, tc, m):
    return (c[0] + c[1] * tc + c[2] * m + c[3] * tc * m + c[4] * tc * tc + c[5] * m * m + c[6] * tc * tc * m
            + c[7] * tc * m * m + c[8] * tc ** 3 + c[9] * m ** 3)


def reflectivity_columns(rho, t, qr, nr, qs, qg, ng, xp=np):
    """(dBZ, {species: d dBZ / d species}) at every cell: Thompson's rain, snow and graupel (``kernels/refl.cu``).

    dBZ = 10 log10(1 + Z), Z in mm6 m-3, so air with nothing in it is 0.  The snow is dry at every temperature: the
    engine's own map brightens melting snow, which moves with the melting level rather than with the start's snow.
    """
    rr, wet = rho * qr, qr > 1.0e-12
    nv = xp.maximum(nr * rho, 1.0e-6)
    z_r = xp.where(wet, 20.0 * rr * rr / (_AM_R ** 2 * nv), 0.0)
    snow = qs > 1.0e-6
    tc = xp.minimum(-0.1, t - 273.15)
    m2 = xp.maximum(rho * qs, 1.0e-12) / _AM_S
    b = _moment(_SB, tc, 4.0)
    z_s = xp.where(snow, _ICE * (_AM_S / 900.0) ** 2 * 10.0 ** _moment(_SA, tc, 4.0) * m2 ** b, 0.0)
    ice = qg > 1.0e-6
    rg = rho * qg
    gv = xp.maximum(ng * rho, 1.0e-6)
    z_g = xp.where(ice, _ICE * (_AM_G / 900.0) ** 2 * 20.0 * rg * rg / (_AM_G ** 2 * gv), 0.0)
    z = 1.0e18 * (z_r + z_s + z_g)
    k = 10.0 / math.log(10.0) * 1.0e18 / (1.0 + z)
    safe = lambda q, on: xp.where(on, 1.0 / xp.maximum(q, 1.0e-30), 0.0)                    # noqa: E731
    return 10.0 * xp.log10(1.0 + z), {
        "qr": k * 2.0 * z_r * safe(qr, wet), "nr": -k * z_r * safe(nr, wet & (nr * rho > 1.0e-6)),
        "qs": k * b * z_s * safe(qs, snow), "qg": k * 2.0 * z_g * safe(qg, ice)}


def reflectivity(state):
    """(largest dBZ of each column, its level, {field: d dBZ / d field at that level})."""
    import cupy as cp
    need = ("qr", "nr", "qs", "qg")
    if any(getattr(state, n, None) is None for n in need):
        raise ValueError("the radar measure needs the Thompson microphysics (rain with its number, snow, graupel)")
    q = {n: getattr(state, n).astype(cp.float64) for n in need}
    qv = cp.maximum(state.qv.astype(cp.float64), 1.0e-10)
    p = state.p.astype(cp.float64)
    t = state.total_theta().astype(cp.float64) * (p / 1.0e5) ** (287.0 / 1004.5)
    rho = 0.622 * p / (287.04 * t * (qv + 0.622))
    ng = state.scratch(state.qg.shape, "mp_thompson_graupel_number_shadow").astype(cp.float64)
    dbz, d = reflectivity_columns(rho, t, q["qr"], q["nr"], q["qs"], q["qg"], ng, xp=cp)
    k = cp.argmax(dbz, axis=0)
    at = lambda a: cp.take_along_axis(a, k[None], axis=0)[0]                                # noqa: E731
    return at(dbz), k, {f: at(v) for f, v in d.items()}
