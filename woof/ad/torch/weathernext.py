# SPDX-License-Identifier: Apache-2.0
"""WeatherNext 2 frames to and from a WOOF-ArWen regional domain, inside the autograd graph (experimental, opt-in).

A *frame* is the WeatherNext 2 feature extractor's physical field dictionary for one valid time, the layout
Transformers' ``WeatherNext2ForWeatherForecasting`` reads and writes through ``WeatherNext2FeatureExtractor``:
long field names, ``[B, L, Y, X]`` on the pressure levels and ``[B, Y, X]`` at the surface, latitude south to
north, longitude east from 0 with no duplicate 360, SI units (temperature K, geopotential m2 s-2, specific
humidity kg kg-1, vertical velocity Pa s-1, east and north wind m s-1, sea-level pressure Pa).  It is the same
layout WOOF-RDA's ``StateSchema`` and hex's ``woof.hex.torch_bridge.weather.WeatherGrid`` describe; either object
can be handed to :meth:`FrameLayout.of`, and :meth:`FrameLayout.from_config` reads it from the model's own
configuration, so the layout is never a second copy of numbers kept here.

:class:`WeatherNextMap` maps a frame onto the prognostic fields :class:`woof.ad.torch.EngineModel` takes for an
``arwen-regional`` domain (``u``, ``v``, ``thp``, ``mup``, ``php``, ``qv``) and maps those fields back onto the
frame's grid.  Both directions are torch operations on the caller's device, so a loss on the engine's end state
back-propagates through the engine's native adjoint and then through this map to the frame, and on into the
model that made the frame.

    from woof.ad.torch import EngineModel
    from woof.ad.torch.weathernext import ArwenGeometry, FrameLayout, WeatherNextMap

    layout = FrameLayout.from_config(model.config)               # the WeatherNext 2 checkpoint's own layout
    geometry = ArwenGeometry.from_case(state, cfg, "case/wrfinput_d01")
    mapping = WeatherNextMap(layout, geometry, device="cuda")
    engine = EngineModel("arwen-regional", state, cfg, inputs=mapping.fields, steps=6)
    end = engine(mapping.to_arwen(frame))                       # the frame as the domain's start
    analysis = mapping.from_arwen(end, parent=frame)             # back on the frame's grid

What ``to_arwen`` does, as WRF's real.exe does it for a pressure-level source: the frame is interpolated
bilinearly to the domain's mass, ``u`` and ``v`` points; the surface pressure on the model terrain is read where
the frame's geopotential profile meets the terrain (log pressure linear in geopotential between the levels either
side, hypsometric below the lowest level); the dry column mass follows from it and the vapour loading (three
fixed-point passes, starting dry, so the result depends on the frame alone); temperature, humidity and wind are
interpolated linearly in log pressure to the model's half levels (temperature below the lowest frame level along a
6.5 K/km lapse rate, the others held at the lowest level); winds are turned from east and north to the grid's own
axes; the geopotential is integrated upward from the terrain with the engine's own discrete hydrostatic relation
(``hypsometric_opt`` 1 or 2, on the total dry mass, as ``woof.ingest.real`` and ``calc_p_alpha`` use it).  Land,
soil, the vertical velocity and the condensates are not touched (WeatherNext 2 has none of them): the engine takes
them from its base state.

What ``from_arwen`` does: hydrostatic total pressure from the dry mass and vapour, temperature from potential
temperature, specific humidity from the mixing ratio, geopotential on the model's full levels, winds on the mass
points turned back to east and north; log-pressure interpolation to the frame's levels (below the ground:
temperature on the 6.5 K/km lapse rate, geopotential hypsometric, the rest held); bilinear interpolation from the
domain's mass grid to every frame point inside the domain's interior (``support``, the lateral relaxation zone
excluded).  Points outside, and levels above the model top, take ``parent`` when one is given, else NaN.

Not in it: a tangent-linear of its own (PyTorch differentiates it), land or ocean surface fields, the 2 m and
10 m diagnostics (the engine's prognostic state has none), a map projection other than through the domain's own
latitude and longitude arrays (any projection the WRF-input door accepts works, since nothing here inverts one).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping

import numpy as np

from woof.core import constants as c

__all__ = ["FrameLayout", "ArwenGeometry", "WeatherNextMap", "FIELDS", "LEVELS_HPA", "LONG_NAMES"]

#: The ArWen prognostic fields the map writes (``woof.ad.regional.session.PROGNOSTIC`` names).
FIELDS = ("u", "v", "thp", "mup", "php", "qv")
#: WeatherNext 2's pressure levels (hPa).  Used only when no configuration or schema is given.
LEVELS_HPA = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
#: The long names this map reads or writes, by role.
LONG_NAMES = {
    "T": "temperature", "Z": "geopotential", "U": "u_component_of_wind", "V": "v_component_of_wind",
    "W": "vertical_velocity", "Q": "specific_humidity", "MSL": "mean_sea_level_pressure",
}
T, Z, U, V, W, Q, MSL = (LONG_NAMES[k] for k in ("T", "Z", "U", "V", "W", "Q", "MSL"))
#: Below the lowest frame level and below the ground: the standard lapse rate (WRF real's t_extrap_type=2).
LAPSE = 0.0065


def _torch():
    try:
        import torch
    except ImportError as exc:   # pragma: no cover - exercised only without the extra
        raise ImportError("woof.ad.torch.weathernext needs PyTorch: pip install \"recast-woof[weathernext2]\" (CUDA 13) "
                          "or \"recast-woof[weathernext2-cu12]\" (CUDA 12)") from exc
    return torch


# ------------------------------------------------------------------------------------------------ the frame layout
@dataclasses.dataclass(frozen=True)
class FrameLayout:
    """Keys, levels and grid of one model's frame (metadata, outside the autograd graph)."""

    level_keys: tuple
    surface_keys: tuple
    static_keys: tuple
    levels_hpa: tuple
    lat_deg: np.ndarray = dataclasses.field(compare=False, repr=False)
    lon_deg: np.ndarray = dataclasses.field(compare=False, repr=False)

    def __post_init__(self):
        lat = np.asarray(self.lat_deg, dtype=np.float64)
        lon = np.asarray(self.lon_deg, dtype=np.float64)
        if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
            raise ValueError("a frame's grid is two 1-D vectors of latitude and longitude")
        if not np.all(np.diff(lat) > 0):
            raise ValueError("a frame's latitudes run south to north")
        if not (np.all(np.diff(lon) > 0) and lon[0] >= 0.0 and lon[-1] < 360.0):
            raise ValueError("a frame's longitudes run east from 0 with no duplicate 360")
        if not np.isclose(lon[-1] - lon[0] + (lon[1] - lon[0]), 360.0, atol=1e-6):
            raise ValueError("a frame's longitudes cover the globe at one spacing")
        p = tuple(float(x) for x in self.levels_hpa)
        if len(p) < 2 or any(not 0 < a < b for a, b in zip(p, p[1:])):
            raise ValueError("a frame's pressure levels are positive and increase (hPa)")
        for key in (T, U, V, Q, Z):
            if key not in self.level_keys:
                raise ValueError(f"the frame has no {key!r} on pressure levels; the map needs it")
        object.__setattr__(self, "lat_deg", lat)
        object.__setattr__(self, "lon_deg", lon)
        object.__setattr__(self, "levels_hpa", p)

    @property
    def shape(self):
        return int(self.lat_deg.size), int(self.lon_deg.size)

    @classmethod
    def regular(cls, n_lat, n_lon, *, level_keys=(T, Z, U, V, W, Q), surface_keys=(MSL,), static_keys=(),
                levels_hpa=LEVELS_HPA):
        """Latitudes -90..90 inclusive and longitudes east from 0, as the WeatherNext 2 grids (721 x 1440, 181 x 360)."""
        return cls(tuple(level_keys), tuple(surface_keys), tuple(static_keys), tuple(levels_hpa),
                   np.linspace(-90.0, 90.0, int(n_lat)), np.arange(int(n_lon)) * (360.0 / int(n_lon)))

    @classmethod
    def from_config(cls, config):
        """The layout a WeatherNext 2 configuration (``model.config`` or the feature extractor) declares.

        The frame's keys are the inputs the model also predicts (static fields, forcings and global variables
        apart), split by ``atmospheric_variables``, the rule WOOF-RDA's schema uses.
        """
        g = lambda k, d=(): tuple(getattr(config, k, d) or d)  # noqa: E731
        skip = set(g("static_variables")) | set(g("forcing_variables")) | set(g("global_variables"))
        dyn = [v for v in g("input_variables") if v not in skip]
        targets = set(g("target_variables")) or set(dyn)
        atm = set(g("atmospheric_variables"))
        level = tuple(v for v in dyn if v in atm and v in targets)
        surface = tuple(v for v in dyn if v not in atm and v in targets)
        return cls.regular(int(config.grid_latitudes), int(config.grid_longitudes), level_keys=level,
                           surface_keys=surface, static_keys=g("static_variables"),
                           levels_hpa=g("pressure_levels", LEVELS_HPA))

    @classmethod
    def of(cls, schema):
        """A layout from another package's description of the same frame, without importing that package.

        Takes WOOF-RDA's ``woof_rda.torch_model.schema.StateSchema`` (``level_keys``, ``surface_keys``,
        ``static_keys``, ``levels_hpa``, ``lat_deg``, ``lon_deg``), hex's ``woof.hex.torch_bridge.weather
        .WeatherGrid`` (``latitude``, ``longitude``, ``levels``; WeatherNext 2's keys), a Transformers
        configuration, or a FrameLayout.
        """
        if isinstance(schema, cls):
            return schema
        if hasattr(schema, "level_keys") and hasattr(schema, "lat_deg"):
            return cls(tuple(schema.level_keys), tuple(schema.surface_keys), tuple(getattr(schema, "static_keys", ())),
                       tuple(schema.levels_hpa), np.asarray(schema.lat_deg), np.asarray(schema.lon_deg))
        if hasattr(schema, "latitude") and hasattr(schema, "longitude") and hasattr(schema, "levels"):
            if getattr(schema, "paired", False):
                raise ValueError("a paired-point grid is not a latitude-longitude frame; this map needs the rectangle")
            lat = schema.latitude.detach().cpu().numpy() if hasattr(schema.latitude, "detach") else schema.latitude
            lon = schema.longitude.detach().cpu().numpy() if hasattr(schema.longitude, "detach") else schema.longitude
            return cls((T, Z, U, V, W, Q), (MSL,), (), tuple(schema.levels), np.asarray(lat), np.asarray(lon))
        if hasattr(schema, "pressure_levels") and hasattr(schema, "grid_latitudes"):
            return cls.from_config(schema)
        raise TypeError(f"cannot read a frame layout from {type(schema).__name__}")

    def check(self, frame: Mapping[str, Any]):
        ny, nx = self.shape
        nl = len(self.levels_hpa)
        for key in (T, Z, U, V, Q):
            if key not in frame:
                raise ValueError(f"the frame has no {key!r}")
            s = tuple(frame[key].shape)
            if len(s) != 4 or s[1:] != (nl, ny, nx):
                raise ValueError(f"{key!r} has shape {s}, expected [B, {nl}, {ny}, {nx}]")


# ----------------------------------------------------------------------------------------- the domain's geometry
@dataclasses.dataclass
class ArwenGeometry:
    """The fixed arrays of one WOOF-ArWen domain the map needs (NumPy, float64; moved to the device by the map).

    ``lat``/``lon`` on the mass points ``[ny, nx]``, ``lat_u``/``lon_u`` ``[ny, nx+1]``, ``lat_v``/``lon_v``
    ``[ny+1, nx]`` (degrees); ``cosa``/``sina`` the map rotation on the mass points (WRF's COSALPHA, SINALPHA:
    east = u cos - v sin, north = v cos + u sin); ``ht`` terrain (m); the hybrid coefficients ``c1h c2h c3h c4h
    dnw`` ``[nz]`` and ``c3f c4f`` ``[nz+1]``; ``p_top`` (Pa); base state ``mub`` ``[ny, nx]``, ``phb``
    ``[nz+1, ny, nx]`` and ``thb`` (broadcast to ``[nz, ny, nx]``); ``use_theta_m``; ``hypsometric_opt``;
    ``margin``: rows of the lateral specified and relaxation zones (excluded from ``support``).
    """

    lat: np.ndarray
    lon: np.ndarray
    lat_u: np.ndarray
    lon_u: np.ndarray
    lat_v: np.ndarray
    lon_v: np.ndarray
    cosa: np.ndarray
    sina: np.ndarray
    ht: np.ndarray
    c1h: np.ndarray
    c2h: np.ndarray
    c3h: np.ndarray
    c4h: np.ndarray
    c3f: np.ndarray
    c4f: np.ndarray
    dnw: np.ndarray
    p_top: float
    mub: np.ndarray
    phb: np.ndarray
    thb: np.ndarray
    use_theta_m: int = 0
    hypsometric_opt: int = 2
    margin: int = 5

    def __post_init__(self):
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray) or hasattr(v, "get") or hasattr(v, "__array__"):
                setattr(self, f.name, np.asarray(v.get() if hasattr(v, "get") else v, dtype=np.float64))
        ny, nx = self.lat.shape
        nz = self.c3h.size
        want = {"lon": (ny, nx), "lat_u": (ny, nx + 1), "lon_u": (ny, nx + 1), "lat_v": (ny + 1, nx),
                "lon_v": (ny + 1, nx), "cosa": (ny, nx), "sina": (ny, nx), "ht": (ny, nx), "mub": (ny, nx),
                "c1h": (nz,), "c2h": (nz,), "c4h": (nz,), "dnw": (nz,), "c3f": (nz + 1,), "c4f": (nz + 1,),
                "phb": (nz + 1, ny, nx)}
        for k, s in want.items():
            if tuple(getattr(self, k).shape) != s:
                raise ValueError(f"geometry {k}: shape {tuple(getattr(self, k).shape)}, expected {s}")
        self.thb = np.broadcast_to(self.thb.reshape(self.thb.shape + (1,) * (3 - self.thb.ndim)), (nz, ny, nx)).copy()
        self.p_top = float(self.p_top)
        if int(self.hypsometric_opt) not in (1, 2):
            raise ValueError(f"hypsometric_opt is 1 or 2, not {self.hypsometric_opt}")
        if self.lon.max() - self.lon.min() > 180.0:
            raise ValueError("the domain crosses the date line; this map does not unwrap it")

    @property
    def shape(self):
        return (self.c3h.size,) + tuple(self.lat.shape)

    @staticmethod
    def read_wrfinput(path) -> dict:
        """The geometry arrays a WRF-input file (``wrfinput_d01``) carries, by this class's names."""
        from woof.netcdf_bridge import open_dataset
        with open_dataset(path) as d:
            d.set_auto_maskandscale(False)
            a = lambda k: np.asarray(d.variables[k][0], dtype=np.float64)  # noqa: E731
            out = dict(lat=a("XLAT"), lon=a("XLONG"), lat_u=a("XLAT_U"), lon_u=a("XLONG_U"), lat_v=a("XLAT_V"),
                       lon_v=a("XLONG_V"), cosa=a("COSALPHA"), sina=a("SINALPHA"), ht=a("HGT"), c1h=a("C1H"),
                       c2h=a("C2H"), c3h=a("C3H"), c4h=a("C4H"), c3f=a("C3F"), c4f=a("C4F"), dnw=a("DNW"),
                       p_top=float(np.asarray(d.variables["P_TOP"][0])), mub=a("MUB"), phb=a("PHB"), thb=np.full(1, c.T0))
            attrs = set(d.ncattrs())
            out["use_theta_m"] = int(d.getncattr("USE_THETA_M")) if "USE_THETA_M" in attrs else 0
            out["hypsometric_opt"] = int(d.getncattr("HYPSOMETRIC_OPT")) if "HYPSOMETRIC_OPT" in attrs else 2
        return out

    @classmethod
    def from_wrfinput(cls, path, *, margin: int = 5):
        """The geometry from a WRF-input file alone (base potential temperature 300 K, as the WRF-input door holds it)."""
        return cls(**cls.read_wrfinput(path), margin=margin)

    @classmethod
    def from_case(cls, state, cfg, wrfinput):
        """The geometry of an engine state (its own base state, coefficients and rotation, as the engine holds
        them), with the point latitudes and longitudes from the WRF-input file it was made from."""
        geo = cls.read_wrfinput(wrfinput)
        host = lambda x: np.asarray(x.get() if hasattr(x, "get") else x, dtype=np.float64)  # noqa: E731
        mub = getattr(state, "mub2d", None)
        if mub is None or not np.any(host(mub)):
            mub = state.mub
        geo.update(cosa=host(state.cosa), sina=host(state.sina), ht=host(state.ht), c1h=host(state.c1h),
                   c2h=host(state.c2h), c3h=host(state.c3h), c4h=host(state.c4h), c3f=host(state.c3f),
                   c4f=host(state.c4f), dnw=host(state.dnw), p_top=float(state.p_top), mub=host(mub),
                   phb=host(state.phb), thb=host(state.thb), use_theta_m=int(getattr(state, "use_theta_m", 0)),
                   hypsometric_opt=int(getattr(cfg, "hypsometric_opt", geo["hypsometric_opt"])))
        if geo["phb"].ndim == 1:
            geo["phb"] = np.broadcast_to(geo["phb"][:, None, None], (geo["phb"].size,) + geo["lat"].shape).copy()
        margin = (int(getattr(cfg, "spec_zone", 1)) + int(getattr(cfg, "relax_zone", 4))
                  if getattr(cfg, "specified", True) or getattr(cfg, "nested", False) else 0)
        return cls(**geo, margin=max(margin, 1))


# -------------------------------------------------------------------------------------------------- interpolation
def _bilinear_latlon(layout: FrameLayout, lat, lon):
    """Flat indices [n, 4] and weights [n, 4] of the frame's grid around each (lat, lon), periodic in longitude."""
    y, x = layout.lat_deg, layout.lon_deg
    ny, nx = layout.shape
    dx = x[1] - x[0]
    lon = np.mod(np.asarray(lon, dtype=np.float64) - x[0], 360.0)
    lat = np.asarray(lat, dtype=np.float64)
    fi = lon / dx
    i0 = np.floor(fi).astype(np.int64)
    a = fi - i0
    i0 = np.mod(i0, nx)
    i1 = np.mod(i0 + 1, nx)
    j1 = np.clip(np.searchsorted(y, lat, side="right"), 1, ny - 1)
    j0 = j1 - 1
    b = np.clip((lat - y[j0]) / (y[j1] - y[j0]), 0.0, 1.0)
    idx = np.stack((j0 * nx + i0, j0 * nx + i1, j1 * nx + i0, j1 * nx + i1), -1)
    w = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), -1)
    return idx, w


def _fractional_index(lat2d, lon2d, plat, plon, iters=4):
    """(i, j) fractional grid indices of points (plat, plon) on a curvilinear grid, by Newton on its bilinear
    patches (no map projection is inverted).  NaN where a point is off the grid."""
    from scipy.spatial import cKDTree
    ny, nx = lat2d.shape

    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)

    _, k = cKDTree(xyz(lat2d, lon2d).reshape(-1, 3)).query(xyz(plat, plon))
    fj, fi = np.divmod(k, nx)
    fi, fj = fi.astype(np.float64), fj.astype(np.float64)
    clat = np.cos(np.radians(plat))
    for _ in range(iters):
        i0 = np.clip(np.floor(fi).astype(np.int64), 0, nx - 2)
        j0 = np.clip(np.floor(fj).astype(np.int64), 0, ny - 2)
        a, b = fi - i0, fj - j0

        def patch(f):
            f00, f10, f01, f11 = f[j0, i0], f[j0, i0 + 1], f[j0 + 1, i0], f[j0 + 1, i0 + 1]
            val = f00 * (1 - a) * (1 - b) + f10 * a * (1 - b) + f01 * (1 - a) * b + f11 * a * b
            dfa = (f10 - f00) * (1 - b) + (f11 - f01) * b
            dfb = (f01 - f00) * (1 - a) + (f11 - f10) * a
            return val, dfa, dfb

        la, la_a, la_b = patch(lat2d)
        lo, lo_a, lo_b = patch(lon2d)
        r1 = (plon - lo) * clat
        r2 = plat - la
        j11, j12, j21, j22 = lo_a * clat, lo_b * clat, la_a, la_b
        det = j11 * j22 - j12 * j21
        fi = fi + (j22 * r1 - j12 * r2) / det
        fj = fj + (-j21 * r1 + j11 * r2) / det
    off = (fi < 0) | (fi > nx - 1) | (fj < 0) | (fj > ny - 1)
    fi[off] = np.nan
    fj[off] = np.nan
    return fi, fj


class _Gather:
    """Fixed linear stencil: out[..., n] = sum_k field[..., index[n, k]] * weight[n, k]."""

    def __init__(self, index, weight, device, dtype):
        torch = _torch()
        self.index = torch.as_tensor(np.ascontiguousarray(index), device=device, dtype=torch.int64)
        self.weight = torch.as_tensor(np.ascontiguousarray(weight), device=device, dtype=dtype)

    def __call__(self, field):
        out = 0
        for k in range(self.index.shape[1]):
            out = out + field.index_select(-1, self.index[:, k]) * self.weight[:, k].to(field.dtype)
        return out


def _vertical(field, x_src, x_tgt, *, below=None, above=None):
    """Linear interpolation in x (log pressure) along the first axis.

    ``x_src`` ``[L]`` or ``[L, n]`` ascending along the first axis, ``x_tgt`` ``[K, n]`` (or ``[K]``),
    ``field`` ``[L, n]``.  Outside the source range the nearest end level holds, unless ``below(x_tgt, end
    value, end x)`` / ``above(...)`` give the value there.
    """
    torch = _torch()
    nl = x_src.shape[0]
    n = field.shape[1]
    if x_tgt.ndim == 1:
        x_tgt = x_tgt[:, None].expand(-1, n)
    if x_src.ndim == 1:
        hi = torch.searchsorted(x_src.contiguous(), x_tgt.contiguous())
        hi = hi.clamp(1, nl - 1)
        a, b = x_src[hi - 1], x_src[hi]
    else:
        hi = torch.searchsorted(x_src.T.contiguous(), x_tgt.T.contiguous()).T.clamp(1, nl - 1)
        a, b = x_src.gather(0, hi - 1), x_src.gather(0, hi)
    w = ((x_tgt - a) / (b - a)).clamp(0.0, 1.0)
    lo = field.gather(0, hi - 1)
    out = lo + w * (field.gather(0, hi) - lo)
    if below is not None:
        x_end = x_src[-1] if x_src.ndim == 1 else x_src[-1]
        x_end = x_end.expand(n) if x_end.ndim == 0 else x_end
        out = torch.where(x_tgt > x_end, below(x_tgt, field[-1], x_end), out)
    if above is not None:
        x_end = x_src[0] if x_src.ndim == 1 else x_src[0]
        x_end = x_end.expand(n) if x_end.ndim == 0 else x_end
        out = torch.where(x_tgt < x_end, above(x_tgt, field[0], x_end), out)
    return out


def _lapse_temperature(logp, t_end, logp_end):
    """Temperature below the end level along the standard lapse rate: T (p / p_end)^(Rd lapse / g)."""
    torch = _torch()
    return t_end * torch.exp((c.RD * LAPSE / c.G) * (logp - logp_end))


# ------------------------------------------------------------------------------------------------------- the map
class WeatherNextMap:
    """One frame layout and one WOOF-ArWen domain; ``to_arwen`` and ``from_arwen`` are tensor to tensor.

    ``fields``: the prognostic fields ``to_arwen`` returns and ``from_arwen`` reads (``EngineModel`` inputs).
    ``support``: bool ``[Y, X]``, the frame points inside the domain's interior (``from_arwen`` writes these).
    ``level_support``: bool ``[L]``, the frame levels at or below the model top.
    """

    fields = FIELDS

    def __init__(self, layout, geometry: ArwenGeometry, *, device=None, dtype=None, iterations: int = 3):
        torch = _torch()
        self.layout = FrameLayout.of(layout)
        self.geometry = g = geometry
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = dtype or torch.float64
        self.iterations = int(iterations)
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=self.device, dtype=self.dtype)  # noqa: E731
        nz, ny, nx = g.shape
        self.nz, self.ny, self.nx = nz, ny, nx
        # vertical: frame levels as log pressure (Pa), ascending pressure
        p = np.asarray(self.layout.levels_hpa, dtype=np.float64) * 100.0
        self.plev = t(p)
        self.logp = torch.log(self.plev)
        # coefficients (column vectors for broadcasting over [nz, n])
        self.c1h, self.c2h, self.c3h, self.c4h = (t(x)[:, None] for x in (g.c1h, g.c2h, g.c3h, g.c4h))
        self.c3f, self.c4f = t(g.c3f)[:, None], t(g.c4f)[:, None]
        self.dnw = t(g.dnw)[:, None]
        self.p_top = float(g.p_top)
        self.mub = t(g.mub.reshape(-1))
        self.phb = t(g.phb.reshape(nz + 1, -1))
        self.thb = t(g.thb.reshape(nz, -1))
        self.zsfc = t(g.ht.reshape(-1) * c.G)
        self.ht = t(g.ht.reshape(-1))
        cosa, sina = g.cosa, g.sina
        self.cosa, self.sina = t(cosa.reshape(-1)), t(sina.reshape(-1))
        cu, su = self._to_u(cosa), self._to_u(sina)
        cv, sv = self._to_v(cosa), self._to_v(sina)
        self.cosa_u, self.sina_u = t(cu.reshape(-1)), t(su.reshape(-1))
        self.cosa_v, self.sina_v = t(cv.reshape(-1)), t(sv.reshape(-1))
        # horizontal: frame grid to the mass, u and v points
        self.to_mass = _Gather(*_bilinear_latlon(self.layout, g.lat.reshape(-1), g.lon.reshape(-1)), self.device,
                               self.dtype)
        self.to_u = _Gather(*_bilinear_latlon(self.layout, g.lat_u.reshape(-1), g.lon_u.reshape(-1)), self.device,
                            self.dtype)
        self.to_v = _Gather(*_bilinear_latlon(self.layout, g.lat_v.reshape(-1), g.lon_v.reshape(-1)), self.device,
                            self.dtype)
        # domain mass grid to the frame points inside the interior
        fy, fx = self.layout.shape
        lat, lon = self.layout.lat_deg, self.layout.lon_deg
        lon_dom = np.mod(g.lon, 360.0)
        box = ((lat >= g.lat.min() - 1.0) & (lat <= g.lat.max() + 1.0))
        jj = np.nonzero(box)[0]
        lo_min, lo_max = lon_dom.min(), lon_dom.max()
        if lo_max - lo_min > 180.0:   # the domain straddles longitude 0
            ii = np.nonzero((lon <= lon_dom[lon_dom < 180].max() + 1.0) | (lon >= lon_dom[lon_dom > 180].min() - 1.0))[0]
        else:
            ii = np.nonzero((lon >= lo_min - 1.0) & (lon <= lo_max + 1.0))[0]
        pj, pi = np.meshgrid(jj, ii, indexing="ij")
        pj, pi = pj.reshape(-1), pi.reshape(-1)
        plon = np.where(lon[pi] > 180.0, lon[pi] - 360.0, lon[pi])
        if g.lon.max() > 180.0:
            plon = lon[pi]
        fi, fj = _fractional_index(g.lat, g.lon, lat[pj], plon)
        m = int(g.margin)
        ok = np.isfinite(fi) & (fi >= m) & (fi <= nx - 1 - m) & (fj >= m) & (fj <= ny - 1 - m)
        fi, fj, pj, pi = fi[ok], fj[ok], pj[ok], pi[ok]
        i0 = np.clip(np.floor(fi).astype(np.int64), 0, nx - 2)
        j0 = np.clip(np.floor(fj).astype(np.int64), 0, ny - 2)
        a, b = fi - i0, fj - j0
        idx = np.stack((j0 * nx + i0, j0 * nx + i0 + 1, (j0 + 1) * nx + i0, (j0 + 1) * nx + i0 + 1), -1)
        w = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), -1)
        self.to_frame = _Gather(idx, w, self.device, self.dtype)
        self.frame_index = torch.as_tensor(pj * fx + pi, device=self.device, dtype=torch.int64)
        support = np.zeros(fy * fx, dtype=bool)
        support[pj * fx + pi] = True
        self.support = torch.as_tensor(support.reshape(fy, fx), device=self.device)
        self.level_support = self.plev >= self.p_top

    # -- staggering helpers (NumPy, at set-up) and on tensors --------------------------------------------------
    @staticmethod
    def _to_u(a):
        """Mass-point values to u points [.., ny, nx+1] (the edge columns take their one neighbour)."""
        return np.concatenate((a[..., :1], 0.5 * (a[..., 1:] + a[..., :-1]), a[..., -1:]), -1)

    @staticmethod
    def _to_v(a):
        return np.concatenate((a[..., :1, :], 0.5 * (a[..., 1:, :] + a[..., :-1, :]), a[..., -1:, :]), -2)

    def _stagger_u(self, x):     # [k, ny*nx] -> [k, ny*(nx+1)]
        torch = _torch()
        x = x.reshape(-1, self.ny, self.nx)
        return torch.cat((x[..., :1], 0.5 * (x[..., 1:] + x[..., :-1]), x[..., -1:]), -1).reshape(x.shape[0], -1)

    def _stagger_v(self, x):
        torch = _torch()
        x = x.reshape(-1, self.ny, self.nx)
        return torch.cat((x[..., :1, :], 0.5 * (x[..., 1:, :] + x[..., :-1, :]), x[..., -1:, :]), -2).reshape(
            x.shape[0], -1)

    # -- column thermodynamics (tensors [nz(+1), n]) ------------------------------------------------------------
    def _dpd(self, mu):
        """Dry-pressure thickness of each layer, positive: (c1h mu + c2h) (-dnw)."""
        return (self.c1h * mu + self.c2h) * (-self.dnw)

    def _pressure(self, mu, qv):
        """Hydrostatic total pressure on the half levels [nz, n] and the full levels [nz+1, n]."""
        torch = _torch()
        dp = (1.0 + qv) * self._dpd(mu)
        above = torch.flip(torch.cumsum(torch.flip(dp, (0,)), 0), (0,))           # sum_{j >= k} dp_j
        full = torch.cat((above, torch.zeros_like(above[:1])), 0) + self.p_top    # [nz+1]
        half = full[1:] + 0.5 * dp
        return half, full

    def _dry_mass(self, ps, qv):
        """Total dry mass mu from total surface pressure and vapour: ps = p_top + sum (1+qv)(c1h mu + c2h)(-dnw)."""
        a = ((1.0 + qv) * self.c1h * (-self.dnw)).sum(0)
        b = ((1.0 + qv) * self.c2h * (-self.dnw)).sum(0)
        return (ps - self.p_top - b) / a

    def _geopotential(self, mu, theta, qv, p):
        """Full-level geopotential [nz+1, n] by the engine's discrete hydrostatic relation on the total dry mass."""
        torch = _torch()
        alpha = c.RD * theta * (1.0 + c.RVOVRD * qv) * torch.pow(p / c.P0, c.RCP) / p
        if int(self.geometry.hypsometric_opt) == 2:
            pfu = self.c3f[1:] * mu + self.c4f[1:] + self.p_top
            pfd = self.c3f[:-1] * mu + self.c4f[:-1] + self.p_top
            phm = self.c3h * mu + self.c4h + self.p_top
            dphi = alpha * phm * torch.log(pfd / pfu)
        else:
            dphi = -self.dnw * (self.c1h * mu + self.c2h) * alpha
        return torch.cat((self.zsfc[None], self.zsfc[None] + torch.cumsum(dphi, 0)), 0)

    def _surface_pressure(self, z, t, q):
        """Total pressure where the frame's geopotential profile [L, n] meets the model terrain (log p linear in
        geopotential between the levels either side; hypsometric below the lowest level)."""
        torch = _torch()
        nl = z.shape[0]
        zs = self.zsfc
        # z falls with level index (pressure ascending); search on -z
        k = torch.searchsorted((-z).T.contiguous(), (-zs)[:, None].contiguous()).squeeze(1)   # levels with z > zs
        hi = k.clamp(1, nl - 1)
        za, zb = z.gather(0, (hi - 1)[None]).squeeze(0), z.gather(0, hi[None]).squeeze(0)
        la, lb = self.logp[hi - 1], self.logp[hi]
        inside = la + (zs - za) / (zb - za) * (lb - la)
        tv = t[-1] * (1.0 + (c.RV / c.RD - 1.0) * q[-1])
        tv_mid = tv + 0.5 * LAPSE * (z[-1] - zs) / c.G            # layer-mean virtual temperature below the level
        below = self.logp[-1] + (z[-1] - zs) / (c.RD * tv_mid)
        return torch.exp(torch.where(k >= nl, below, inside))

    # -- the two directions ---------------------------------------------------------------------------------
    def _sample(self, frame, key, gather, member):
        x = frame[key][member]
        x = x.to(device=self.device, dtype=self.dtype)
        return gather(x.reshape(*x.shape[:-2], -1))

    def to_arwen(self, frame: Mapping[str, Any], background: Mapping[str, Any] | None = None, *, member: int = 0,
                 fraction=1.0) -> dict:
        """The frame as the domain's start: ``{u, v, thp, mup, php, qv}`` in the engine's shapes.

        ``fraction`` (0..1, a number or a tensor broadcasting over the fields) blends toward ``background``
        (the engine's own fields, e.g. ``EngineModel.initial()``): ``background + fraction (mapped -
        background)``; ``background`` is needed only when ``fraction`` is not 1.
        """
        torch = _torch()
        self.layout.check(frame)
        nz, ny, nx = self.nz, self.ny, self.nx
        tm = self._sample(frame, T, self.to_mass, member)              # [L, n]
        zm = self._sample(frame, Z, self.to_mass, member)
        qm = self._sample(frame, Q, self.to_mass, member).clamp(0.0, 0.1)
        ps = self._surface_pressure(zm, tm, qm)                        # [n]
        lapse = lambda x, t_end, x_end: _lapse_temperature(x, t_end, x_end)  # noqa: E731
        qv = torch.zeros((nz, ny * nx), device=self.device, dtype=self.dtype)
        for _ in range(self.iterations):
            mu = self._dry_mass(ps, qv)
            p_half, p_full = self._pressure(mu, qv)
            q = _vertical(qm, self.logp, torch.log(p_half))
            qv = q / (1.0 - q)
        mu = self._dry_mass(ps, qv)
        p_half, p_full = self._pressure(mu, qv)
        logp = torch.log(p_half)
        temp = _vertical(tm, self.logp, logp, below=lapse)
        theta = temp * torch.pow(c.P0 / p_half, c.RCP)
        th_carrier = theta * (1.0 + c.RVOVRD * qv) if int(self.geometry.use_theta_m) else theta
        phi = self._geopotential(mu, theta, qv, p_half)
        # winds on the staggered points, at the pressure of their two neighbouring columns
        ue_u = self._sample(frame, U, self.to_u, member)
        ve_u = self._sample(frame, V, self.to_u, member)
        ue_v = self._sample(frame, U, self.to_v, member)
        ve_v = self._sample(frame, V, self.to_v, member)
        lu = torch.log(self._stagger_u(p_half))
        lv = torch.log(self._stagger_v(p_half))
        ue_u, ve_u = _vertical(ue_u, self.logp, lu), _vertical(ve_u, self.logp, lu)
        ue_v, ve_v = _vertical(ue_v, self.logp, lv), _vertical(ve_v, self.logp, lv)
        u = self.cosa_u * ue_u + self.sina_u * ve_u
        v = self.cosa_v * ve_v - self.sina_v * ue_v
        out = {
            "u": u.reshape(nz, ny, nx + 1),
            "v": v.reshape(nz, ny + 1, nx),
            "thp": (th_carrier - self.thb).reshape(nz, ny, nx),
            "mup": (mu - self.mub).reshape(ny, nx),
            "php": (phi - self.phb).reshape(nz + 1, ny, nx),
            "qv": qv.reshape(nz, ny, nx),
        }
        if not (isinstance(fraction, (int, float)) and float(fraction) == 1.0):
            if background is None:
                raise ValueError("a blend (fraction other than 1) needs the background fields")
            out = {k: background[k].to(x.dtype) + fraction * (x - background[k].to(x.dtype)) for k, x in out.items()}
        return out

    def columns(self, fields: Mapping[str, Any]) -> dict:
        """Column diagnostics of engine fields on the mass points: half-level total pressure, temperature,
        specific humidity, east/north wind, full-level pressure and geopotential, surface pressure ([*, n])."""
        torch = _torch()
        nz, ny, nx = self.nz, self.ny, self.nx
        dt = self.dtype
        qv = fields["qv"].to(dt).reshape(nz, -1)
        mu = self.mub + fields["mup"].to(dt).reshape(-1)
        p_half, p_full = self._pressure(mu, qv)
        carrier = fields["thp"].to(dt).reshape(nz, -1) + self.thb
        theta = carrier / (1.0 + c.RVOVRD * qv) if int(self.geometry.use_theta_m) else carrier
        temp = theta * torch.pow(p_half / c.P0, c.RCP)
        phi = fields["php"].to(dt).reshape(nz + 1, -1) + self.phb
        u = fields["u"].to(dt)
        v = fields["v"].to(dt)
        ug = 0.5 * (u[..., 1:] + u[..., :-1]).reshape(nz, -1)
        vg = 0.5 * (v[:, 1:, :] + v[:, :-1, :]).reshape(nz, -1)
        east = ug * self.cosa - vg * self.sina
        north = vg * self.cosa + ug * self.sina
        return dict(p_half=p_half, p_full=p_full, temperature=temp, q=qv / (1.0 + qv), east=east, north=north,
                    phi=phi, ps=p_full[0], qv=qv)

    def from_arwen(self, fields: Mapping[str, Any], *, parent: Mapping[str, Any] | None = None) -> dict:
        """Engine fields on the frame's grid: ``[1, L, Y, X]`` temperature, geopotential, specific humidity,
        east and north wind, and ``[1, Y, X]`` sea-level pressure.  Points outside ``support`` and levels above
        the model top take ``parent`` (a frame) when it is given, else NaN."""
        torch = _torch()
        col = self.columns(fields)
        nl = self.plev.shape[0]
        lp_half = torch.log(torch.flip(col["p_half"], (0,)))          # ascending pressure
        lp_full = torch.log(torch.flip(col["p_full"], (0,)))
        target = self.logp
        lapse = lambda x, t_end, x_end: _lapse_temperature(x, t_end, x_end)  # noqa: E731
        flip = lambda x: torch.flip(x, (0,))  # noqa: E731
        temp = _vertical(flip(col["temperature"]), lp_half, target, below=lapse)
        q = _vertical(flip(col["q"]), lp_half, target)
        east = _vertical(flip(col["east"]), lp_half, target)
        north = _vertical(flip(col["north"]), lp_half, target)
        t_sfc = col["temperature"][0] * torch.pow(col["ps"] / col["p_half"][0], c.RD * LAPSE / c.G)

        def below_ground(x, phi_end, x_end):
            # T falls on the lapse rate from the surface down to p: phi = phi_s + (g / lapse) T_s (1 - (p/ps)^(R lapse/g))
            ratio = torch.exp((c.RD * LAPSE / c.G) * (x - x_end))
            return phi_end + (c.G / LAPSE) * t_sfc * (1.0 - ratio)

        phi = _vertical(flip(col["phi"]), lp_full, target, below=below_ground)
        tv = t_sfc * (1.0 + (c.RV / c.RD - 1.0) * col["q"][0])
        mslp = col["ps"] * torch.exp(self.zsfc / (c.RD * (tv + 0.5 * LAPSE * self.ht)))
        fy, fx = self.layout.shape
        out = {}
        levels_ok = self.level_support[:, None]
        for key, x in ((T, temp), (Z, phi), (Q, q), (U, east), (V, north), (MSL, mslp)):
            vals = self.to_frame(x)                                    # [L, m] or [m]
            if parent is not None and key in parent:
                base = parent[key][:1].to(device=self.device, dtype=self.dtype)
                base = base.reshape(*base.shape[:-2], fy * fx)
            else:
                shape = (1, nl, fy * fx) if x.ndim == 2 else (1, fy * fx)
                base = torch.full(shape, float("nan"), device=self.device, dtype=self.dtype)
            if x.ndim == 2:
                cur = base[0].index_select(-1, self.frame_index)
                vals = torch.where(levels_ok, vals, cur)
            put = base[0].index_copy(-1, self.frame_index, vals)
            out[key] = put.reshape(1, *put.shape[:-1], fy, fx)
        return out
