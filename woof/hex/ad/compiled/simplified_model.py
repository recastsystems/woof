# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL: the regional moist step with simplified linearised physics after the microphysics
(``--compiled-model regional-moist --inner-physics simplified``; opt-in, off by default; nothing in the forecast imports
this module).

What it adds to :class:`woof.hex.ad.compiled.regional.RegionalMoistCompiledModel`, every step, after TEMPO and before
the boundary zone is held:

1. radiation (``simplified_physics.SimplifiedRadiationF32``): heats or cools theta and gives the surface down-welling
   short- and long-wave fluxes;
2. the surface and boundary layer (``SimplifiedSurfaceBoundaryLayerF32``): mixes theta and qv on the lowest 28 levels
   with the surface fluxes, and the edge normal wind with the surface drag;
3. the land (``ForceRestoreLandF32``): steps the skin and top-soil temperature of land cells.

The skin and top-soil temperature become part of the state (``tskin``, ``tsoil``: one value a cell), so the gradient
has two more blocks; sea and the boundary zone keep theirs. The 2 m temperature and humidity and the 10 m wind are
diagnosed from the lowest level and the skin (``diagnose_surface``) with their exact reverse, for a metric.

What it is not: the hrrrv5 physics, or a linearisation of it. See ``simplified_physics`` for each scheme. Snow, soil
moisture, sea-surface temperature and sea ice are held; the solar position follows the window's clock.

Each scheme's reverse is exact for its own forward, including the paths through the air density, pressure and Exner
function (simplified_physics). The air density is the dry density ``rho_zz * zz`` and the pressure MPAS's
``p0 (Rd zz rho_theta_m / p0)^(cp/cv)``.
"""
from __future__ import annotations

import calendar
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cupy as cp
import numpy as np

from . import simplified_physics as SP
from .regional import PROG_KEYS, RegionalMoistCompiledModel
from .simplified_door import LAND_KEYS, SURFACE_METRICS

STATE_KEYS = PROG_KEYS + LAND_KEYS

RD = 287.0
CP = 1004.5
CV = CP - RD
RVORD = 461.6 / 287.0
P0 = 1.0e5
GAMMA = CP / CV
RCP = RD / CP
G = 9.80665
#: the solar position is taken at the middle of each COSZ_SECONDS of the window (5 minutes)
COSZ_SECONDS = 300.0

_F = np.float32


def start_epoch(path: Path) -> float:
    """Seconds since 1970 (UTC) of an MPAS file's first xtime. THE BREAKAGE A MISSING ONE WOULD CAUSE: the sun at a
    made-up hour. Refused by name instead."""
    import netCDF4
    with netCDF4.Dataset(str(path)) as d:
        if "xtime" not in d.variables:
            raise ValueError(f"{path}: no xtime, so the solar position of the window is not known")
        raw = d.variables["xtime"][0]
        text = b"".join(x for x in np.asarray(raw).tolist() if x).decode(errors="ignore")
    m = re.match(r"\s*(\d{4})-(\d{2})-(\d{2})_(\d{2}):(\d{2}):(\d{2})", text)
    if not m:
        raise ValueError(f"{path}: xtime {text.strip()!r} is not YYYY-MM-DD_hh:mm:ss")
    return float(calendar.timegm(tuple(int(g) for g in m.groups())))


_WIND_SOURCE = r"""
extern "C" __global__ void edge_to_cell_uv_f32(
    const int nz, const int nCells, const int strideC, const int strideE, const int maxEdges,
    const int* eoc, const float* we, const float* wn,
    const float* u_edge, float* u_cell, float* v_cell
) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nz * nCells) return;
    const int k = idx / nCells, c = idx - k * nCells;
    float su = 0.0f, sv = 0.0f;
    for (int j = 0; j < maxEdges; ++j) {
        const float w_e = we[c * maxEdges + j], w_n = wn[c * maxEdges + j];
        if (w_e != 0.0f || w_n != 0.0f) {
            const float ue = u_edge[k * strideE + eoc[c * maxEdges + j]];
            su += w_e * ue;
            sv += w_n * ue;
        }
    }
    u_cell[k * strideC + c] = su;
    v_cell[k * strideC + c] = sv;
}

// the reverse as a gather over each edge's (at most two) cells, in a fixed order: it repeats byte for byte
extern "C" __global__ void edge_to_cell_uv_adj_f32(
    const int nz, const int nEdges, const int strideC, const int strideE, const int maxEdges,
    const int* edge_cell, const int* edge_slot,
    const float* we, const float* wn,
    const float* a_u_cell, const float* a_v_cell, float* a_u_edge
) {
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nz * nEdges) return;
    const int k = idx / nEdges, e = idx - k * nEdges;
    float s = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int c = edge_cell[2 * e + i];
        if (c < 0) continue;
        const int j = edge_slot[2 * e + i];
        s += we[c * maxEdges + j] * a_u_cell[k * strideC + c] + wn[c * maxEdges + j] * a_v_cell[k * strideC + c];
    }
    a_u_edge[k * strideE + e] = s;
}
"""


class SimplifiedPhysicsRegionalModel(RegionalMoistCompiledModel):
    """The regional moist step with ``--inner-physics simplified`` (see the module text). ``keep``: the pieces run
    (``simplified_physics.PIECES``; default all three)."""

    #: the keys of the state, its cotangents and its gradient
    state_keys = STATE_KEYS
    land_keys = LAND_KEYS

    def __init__(self, grid_nc: Path, init_nc: Path, start_nc: Path, *, dt: float,
                 keep: Sequence[str] = SP.PIECES, **kwargs: Any) -> None:
        import netCDF4
        super().__init__(grid_nc, init_nc, start_nc, dt=dt, **kwargs)
        self.keep = SP.keep_of(",".join(tuple(keep)))   # the door's rules: unknown pieces, land without radiation
        self.t0_epoch = start_epoch(self.start_nc)
        nC, nCp, nz = self.n_cells, self.n_cells_pad, self.nz
        with netCDF4.Dataset(str(self.init_nc)) as d:
            d.set_auto_maskandscale(False)
            lat = np.asarray(d["latCell"][:], dtype=np.float64)
            lon = np.asarray(d["lonCell"][:], dtype=np.float64)
            coeffs = np.asarray(d["coeffs_reconstruct"][:], dtype=np.float64)
            eoc = np.asarray(d["edgesOnCell"][:], dtype=np.int64) - 1
            neoc = np.asarray(d["nEdgesOnCell"][:], dtype=np.int64)
            coe = np.asarray(d["cellsOnEdge"][:], dtype=np.int64) - 1
            zgrid = np.asarray(d["zgrid"][:], dtype=np.float64)
            landmask = (np.asarray(d["landmask"][:], dtype=np.float32) if "landmask" in d.variables
                        else (np.asarray(d["xland"][0], dtype=np.float32) < 1.5).astype(np.float32))
            month = time.gmtime(self.t0_epoch).tm_mon - 1
            albedo = (np.asarray(d["albedo12m"][:, month], dtype=np.float32) if "albedo12m" in d.variables
                      else np.where(landmask > 0.5, 16.0, 8.0).astype(np.float32))
        surf, self.surface_source = self._surface_fields(self.start_nc, self.init_nc, landmask)
        self.max_edges = int(coeffs.shape[1])

        # cell winds from edge normal winds (MPAS coeffs_reconstruct, east and north components) and the cells of
        # each edge; padded slots point at cell / edge 0 with zero weight
        we = -np.sin(lon)[:, None] * coeffs[:, :, 0] + np.cos(lon)[:, None] * coeffs[:, :, 1]
        wn = (-np.sin(lat)[:, None] * np.cos(lon)[:, None] * coeffs[:, :, 0]
              - np.sin(lat)[:, None] * np.sin(lon)[:, None] * coeffs[:, :, 1] + np.cos(lat)[:, None] * coeffs[:, :, 2])
        valid = (np.arange(self.max_edges)[None, :] < neoc[:, None]) & (eoc >= 0) & (eoc < self.n_edges)
        self._eoc = cp.asarray(np.where(valid, eoc, 0).astype(np.int32))
        self._eoc_valid = cp.asarray(valid)
        # each edge's cells and its slot in their edgesOnCell (the transpose of the reconstruction, for a gather)
        edge_cell = np.full((self.n_edges, 2), -1, dtype=np.int32)
        edge_slot = np.zeros((self.n_edges, 2), dtype=np.int32)
        fill = np.zeros((self.n_edges,), dtype=np.int64)
        for c, j in zip(*np.nonzero(valid)):
            e = eoc[c, j]
            if fill[e] < 2:
                edge_cell[e, fill[e]], edge_slot[e, fill[e]] = c, j
                fill[e] += 1
        self._edge_cell, self._edge_slot = cp.asarray(edge_cell), cp.asarray(edge_slot)
        self._we = cp.asarray(np.where(valid, we, 0.0).astype(np.float32))
        self._wn = cp.asarray(np.where(valid, wn, 0.0).astype(np.float32))
        c0, c1 = coe[:, 0], coe[:, 1]
        v0, v1 = (c0 >= 0) & (c0 < nC), (c1 >= 0) & (c1 < nC)
        self._c0 = cp.asarray(np.concatenate([np.where(v0, c0, np.where(v1, c1, 0)), [0]]).astype(np.int32))
        self._c1 = cp.asarray(np.concatenate([np.where(v1, c1, np.where(v0, c0, 0)), [0]]).astype(np.int32))
        self._wind = cp.RawModule(code=_WIND_SOURCE, options=("--std=c++14",), backend="nvrtc")
        # the edge density that turns rho_u into the edge normal wind: the two cells' mean at the window start,
        # held (u = rho_u / rho_edge0 and back are one linear map, the same in the forward and the reverse)
        rho0 = cp.asarray(self.state0_host["rho"])
        rho_e = cp.empty((nz, self.n_edges_pad), dtype=cp.float32)
        rho_e[:, :-1] = _F(0.5) * (rho0[:, self._c0[:-1]] + rho0[:, self._c1[:-1]])
        rho_e[:, -1] = rho_e[:, 0]
        self.rho_edge0 = cp.maximum(_F(1e-5), rho_e)

        pad = lambda a: cp.asarray(np.concatenate([np.asarray(a, np.float32), np.asarray(a, np.float32)[..., :1]],
                                                  axis=-1))
        self.zz = pad(np.asarray(self.vertical.zz, dtype=np.float32))                 # (nz, nCp)
        self.dz = pad(np.ascontiguousarray((zgrid[:, 1:] - zgrid[:, :-1]).T))         # (nz, nCp)
        self.zm = pad(np.ascontiguousarray((0.5 * (zgrid[:, 1:] + zgrid[:, :-1]) - zgrid[:, :1]).T))
        self.lat_rad = pad(lat)
        self.lon_rad = pad(lon)
        self.landmask = pad(landmask)
        self.albedo = pad(np.clip(np.where(albedo > 1.0, albedo * 0.01, albedo), 0.06, 0.45))
        for k, v in surf.items():
            setattr(self, k, pad(v))
        self.rad = SP.SimplifiedRadiationF32(nz, nC, nCp, self.dt)
        self.bl = SP.SimplifiedSurfaceBoundaryLayerF32(nz, nC, nCp, self.dt)
        self.land = SP.ForceRestoreLandF32(nC, nCp, self.dt)
        self._cosz: dict[int, cp.ndarray] = {}
        self._ring_phys: list[dict[str, np.ndarray]] = []
        self.metrics.update({"inner_physics": "simplified", "inner_physics_keep": list(self.keep),
                             "surface_fields_from": dict(self.surface_source),
                             "physics_forward_s": 0.0, "physics_reverse_s": 0.0})

    # -- the surface fields ------------------------------------------------------------------------------------
    @staticmethod
    def _surface_fields(start: Path, init: Path, landmask: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """Skin and soil temperature, top-layer soil moisture, vegetation fraction and roughness at the window start:
        each from the start file, or from the init file where the start file (a history file) does not carry it;
        which file each came from is returned for the receipt. The roughness, when neither has znt, is
        0.08 + 0.35 x vegetation fraction m on land and 2e-4 m at sea."""
        import netCDF4
        names = ("skintemp", "tslb", "smois", "vegfra", "znt")
        got: dict[str, np.ndarray] = {}
        source: dict[str, str] = {}
        for path in (start, init):
            with netCDF4.Dataset(str(path)) as d:
                d.set_auto_maskandscale(False)
                for v in names:
                    if v not in got and v in d.variables:
                        got[v] = np.asarray(d[v][0], dtype=np.float32)
                        source[v] = str(path)
        need = [v for v in names[:4] if v not in got]
        if need:
            raise ValueError(f"{start} and {init}: no {', '.join(need)}: the simplified land and surface layer start "
                             "from them")
        vf = np.clip(np.where(got["vegfra"] > 1.5, got["vegfra"] * 0.01, got["vegfra"]), 0.0, 1.0)
        z0 = got.get("znt")
        if z0 is None:
            z0 = np.where(landmask > 0.5, 0.08 + 0.35 * vf, 2.0e-4).astype(np.float32)
            source["znt"] = "0.08 + 0.35 vegfra on land, 2e-4 at sea"
        tslb = got["tslb"]
        return ({"tskin0": got["skintemp"], "tsoil0": tslb[:, 0], "tdeep": tslb[:, min(2, tslb.shape[1] - 1)],
                 "smois": np.clip(got["smois"][:, 0], 0.01, 1.0), "vegfra": vf, "z0": np.clip(z0, 1.0e-4, 1.5)},
                source)

    # -- states ------------------------------------------------------------------------------------------------
    def initial_state(self) -> dict[str, cp.ndarray]:
        out = super().initial_state()
        out["tskin"] = self.tskin0.copy()
        out["tsoil"] = self.tsoil0.copy()
        return out

    def zero_cotangent(self) -> dict[str, cp.ndarray]:
        out = super().zero_cotangent()
        for k in LAND_KEYS:
            out[k] = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        return out

    def mask_boundary_cotangent(self, xbar: Mapping[str, cp.ndarray]) -> dict[str, cp.ndarray]:
        out = super().mask_boundary_cotangent(xbar)
        for k in LAND_KEYS:
            out[k] = xbar[k] * self.cell_keep_d
        return out

    def _hold_land(self) -> None:
        keep = self.cell_keep_d > _F(0.5)
        self.tskin = cp.where(keep, self.tskin, self.tskin0)
        self.tsoil = cp.where(keep, self.tsoil, self.tsoil0)

    # -- shared pieces -----------------------------------------------------------------------------------------
    def _cosz_at(self, k: int) -> cp.ndarray:
        b = int((k * self.dt) // COSZ_SECONDS)
        if b not in self._cosz:
            self._cosz[b] = SP.solar_cosz(self.lat_rad, self.lon_rad, self.t0_epoch + (b + 0.5) * COSZ_SECONDS)
        return self._cosz[b]

    def cell_winds(self, u_edge: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        """(u, v) east and north at the cells (nz, nCells+1; the pad copies cell 0) from edge normal winds."""
        uc = cp.empty((self.nz, self.n_cells_pad), dtype=cp.float32)
        vc = cp.empty_like(uc)
        n = self.nz * self.n_cells
        self._wind.get_function("edge_to_cell_uv_f32")(
            ((n + 255) // 256,), (256,), (np.int32(self.nz), np.int32(self.n_cells), np.int32(self.n_cells_pad),
                                          np.int32(self.n_edges_pad), np.int32(self.max_edges), self._eoc, self._we,
                                          self._wn, cp.ascontiguousarray(u_edge), uc, vc))
        uc[:, -1] = uc[:, 0]
        vc[:, -1] = vc[:, 0]
        return uc, vc

    def cell_winds_adjoint(self, a_u: cp.ndarray, a_v: cp.ndarray) -> cp.ndarray:
        """The reverse of cell_winds (the pad column's cotangent is ignored: it is a copy)."""
        a_ue = cp.zeros((self.nz, self.n_edges_pad), dtype=cp.float32)
        n = self.nz * self.n_edges
        self._wind.get_function("edge_to_cell_uv_adj_f32")(
            ((n + 255) // 256,), (256,), (np.int32(self.nz), np.int32(self.n_edges), np.int32(self.n_cells_pad),
                                          np.int32(self.n_edges_pad), np.int32(self.max_edges), self._edge_cell,
                                          self._edge_slot, self._we, self._wn, cp.ascontiguousarray(a_u),
                                          cp.ascontiguousarray(a_v), a_ue))
        return a_ue

    def _thermo(self, rho_zz: cp.ndarray, rt: cp.ndarray, qv: cp.ndarray) -> dict[str, cp.ndarray]:
        """theta, the dry density, pressure, Exner function and layer mass of the state (binary32)."""
        rho_s = cp.maximum(_F(1e-5), rho_zz)
        denom = _F(1.0) + _F(RVORD) * cp.maximum(_F(0.0), qv)
        th = rt / rho_s / denom
        arg_raw = _F(RD / P0) * self.zz * rt
        arg = cp.maximum(_F(1e-6), arg_raw)
        pres = _F(P0) * cp.power(arg, _F(GAMMA))
        exner = cp.power(cp.maximum(_F(100.0), pres) / _F(P0), _F(RCP))
        rho_phys = rho_s * self.zz
        return {"rho_s": rho_s, "denom": denom, "th": th, "arg_raw": arg_raw, "arg": arg, "pres": pres,
                "exner": exner, "rho": rho_phys, "dp": rho_phys * _F(G) * self.dz}

    def _thermo_reverse(self, T: Mapping[str, cp.ndarray], rho_zz, rt, qv, a: dict[str, cp.ndarray]):
        """(a_rho_zz, a_rho_theta, a_qv) from the cotangents of _thermo's outputs (a: th, rho, pres, exner, dp,
        rho_s; any may be absent)."""
        z = lambda name: a.get(name) if a.get(name) is not None else _F(0.0)   # noqa: E731
        a_rho_phys = z("rho") + z("dp") * _F(G) * self.dz
        a_pres = z("pres") + z("exner") * _F(RCP) * T["exner"] / cp.maximum(_F(100.0), T["pres"]) * (T["pres"] > _F(100.0))
        a_arg = a_pres * _F(GAMMA) * T["pres"] / T["arg"] * (T["arg_raw"] > _F(1e-6))
        a_th = z("th")
        a_rt = a_arg * _F(RD / P0) * self.zz + a_th / (T["rho_s"] * T["denom"])
        a_rho_s = z("rho_s") + a_rho_phys * self.zz - a_th * T["th"] / T["rho_s"]
        a_qv = cp.where(qv > _F(0.0), -a_th * T["th"] * _F(RVORD) / T["denom"], _F(0.0))
        a_rho = cp.where(rho_zz > _F(1e-5), a_rho_s, _F(0.0))
        return a_rho, a_rt, a_qv

    # -- the physics step --------------------------------------------------------------------------------------
    def _physics_inputs(self, rho, rt, rho_u, sc, tskin):
        T = self._thermo(rho, rt, sc[0])
        u_e = rho_u / self.rho_edge0
        uc, vc = self.cell_winds(u_e)
        return T, u_e, uc, vc

    def _physics_forward_arrays(self, k: int, rho, rt, rho_u, sc, tskin, tsoil):
        """The physics of one step on given arrays; returns the new (rho_theta, qv, rho_u, tskin, tsoil) and what the
        reverse needs."""
        T, u_e, uc, vc = self._physics_inputs(rho, rt, rho_u, sc, tskin)
        keep = self.cell_keep_d
        if "radiation" in self.keep:
            th_rad, sw, lw = self.rad.forward(T["th"], sc[0], sc[1], sc[3], sc[4], sc[5], T["rho"], T["exner"],
                                              self.dz, T["dp"], tskin, self._cosz_at(k), keep)
        else:
            th_rad = T["th"]
            sw = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
            lw = cp.full((self.n_cells_pad,), _F(350.0), dtype=cp.float32)
        if "boundary-layer" in self.keep:
            bl = self.bl.forward(uc, vc, th_rad, sc[0], T["rho"], T["pres"], T["exner"], self.zm, self.dz, tskin,
                                 self.smois, self.vegfra, self.landmask, self.z0, keep)
            th_out, qv_out, chv = bl["theta"], bl["qv"], bl["chv"]
            ue_out = self.bl.edge_momentum(u_e, bl["km"], bl["cdrag"], self.zm, self.dz, self._c0, self._c1,
                                           self.edge_keep_d, self.n_edges)
        else:
            bl, ue_out = None, None
            th_out, qv_out = th_rad, sc[0]
            chv = cp.full((self.n_cells_pad,), _F(0.005), dtype=cp.float32)
        if "land" in self.keep:
            ts_out, t1_out = self.land.forward(tskin, tsoil, self.tdeep, sw, lw, chv, th_rad[0], sc[0][0], T["rho"][0],
                                               T["pres"][0], self.zm[0], self.albedo, self.smois, self.vegfra,
                                               self.landmask, keep)
        else:
            ts_out, t1_out = tskin, tsoil
        denom_out = _F(1.0) + _F(RVORD) * cp.maximum(_F(0.0), qv_out)
        rt_out = T["rho_s"] * th_out * denom_out
        ru_out = self.rho_edge0 * ue_out if ue_out is not None else rho_u
        cache = {"T": T, "u_e": u_e, "uc": uc, "vc": vc, "th_rad": th_rad, "sw": sw, "lw": lw, "bl": bl, "chv": chv,
                 "th_out": th_out, "qv_out": qv_out, "denom_out": denom_out}
        return (rt_out, qv_out, ru_out, ts_out, t1_out), cache

    def _physics_forward(self, k: int) -> None:
        t0 = time.perf_counter()
        st = self.dycore.atmosphere.state
        (rt, qv, ru, ts, t1), _ = self._physics_forward_arrays(k, st.rho, st.rho_theta, st.rho_u, st.scalars,
                                                               self.tskin, self.tsoil)
        st.rho_theta[...] = rt
        st.scalars[0][...] = qv
        if ru is not st.rho_u:
            st.rho_u[...] = ru
        self.tskin, self.tsoil = ts, t1
        self.metrics["physics_forward_s"] += time.perf_counter() - t0

    def _physics_reverse(self, snap: Mapping[str, Any], k: int, xbar: Mapping[str, cp.ndarray]) -> dict:
        """The reverse of _physics_forward from the state before it (snap) and the cotangent after it."""
        t0 = time.perf_counter()
        g = {key: (cp.asarray(snap[key], dtype=cp.float32) if not isinstance(snap[key], cp.ndarray) else snap[key])
             for key in ("rho", "rho_theta", "rho_u", "scalars", "tskin", "tsoil")}
        rho, rt, rho_u, sc, tskin, tsoil = (g[n] for n in ("rho", "rho_theta", "rho_u", "scalars", "tskin", "tsoil"))
        _, c = self._physics_forward_arrays(k, rho, rt, rho_u, sc, tskin, tsoil)
        T, keep = c["T"], self.cell_keep_d
        zc = lambda: cp.zeros((self.n_cells_pad,), dtype=cp.float32)   # noqa: E731
        a_rt_out = cp.asarray(xbar["rho_theta"], dtype=cp.float32)
        a_sc = cp.asarray(xbar["scalars"], dtype=cp.float32).copy()
        a_ts_out, a_t1_out = xbar["tskin"], xbar["tsoil"]
        # commit: rho_theta = rho_s theta_out (1 + rvord qv_out), qv = qv_out, rho_u = rho_edge0 ue_out
        a_th_out = a_rt_out * T["rho_s"] * c["denom_out"]
        a_rho_s = a_rt_out * c["th_out"] * c["denom_out"]
        a_qv_out = a_sc[0] + cp.where(c["qv_out"] > _F(0.0), a_rt_out * T["rho_s"] * c["th_out"] * _F(RVORD), _F(0.0))
        a_ru = cp.asarray(xbar["rho_u"], dtype=cp.float32)
        a_pres = cp.zeros_like(rt)
        a_rho_phys = cp.zeros_like(rt)
        a_exner = a_dp = None
        a_th_rad_land = a_qv_land = None
        # land
        if "land" in self.keep:
            gl = self.land.adjoint(tskin, tsoil, self.tdeep, c["sw"], c["lw"], c["chv"], c["th_rad"][0], sc[0][0],
                                   T["rho"][0], T["pres"][0], self.zm[0], self.albedo, self.smois, self.vegfra,
                                   self.landmask, keep, a_ts_out, a_t1_out)
            a_ts, a_t1, a_sw, a_lw, a_chv = gl["tskin"], gl["tsoil"], gl["sw"], gl["lw"], gl["chv"]
            a_th_rad_land, a_qv_land = gl["th0"], gl["qv0"]
            a_rho_phys[0] += gl["rho0"]
            a_pres[0] += gl["p0"]
        else:
            a_ts, a_t1, a_sw, a_lw, a_chv = a_ts_out.copy(), a_t1_out.copy(), zc(), zc(), None
        # boundary layer and edge momentum
        a_ue = a_ru * self.rho_edge0
        if "boundary-layer" in self.keep:
            bl = c["bl"]
            a_ue_in, a_km, a_cd = self.bl.edge_momentum_adjoint(c["u_e"], bl["km"], bl["cdrag"], self.zm, self.dz,
                                                                self._c0, self._c1, self.edge_keep_d, self.n_edges,
                                                                a_ue, self._eoc, self._eoc_valid)
            gb = self.bl.adjoint(c["uc"], c["vc"], c["th_rad"], sc[0], T["rho"], T["pres"], T["exner"], self.zm, self.dz,
                                 tskin, self.smois, self.vegfra, self.landmask, self.z0, keep, a_th_out, a_qv_out,
                                 a_chv=a_chv, a_km=a_km, a_cdrag=a_cd)
            a_ue = a_ue_in + self.cell_winds_adjoint(gb["u"], gb["v"])
            a_th_rad, a_qv_in = gb["theta"], gb["qv"]
            a_ts = a_ts + gb["tskin"]
            a_rho_phys[0] += gb["rho0"]
            a_pres[0] += gb["p0"]
        else:
            a_th_rad, a_qv_in = a_th_out, a_qv_out
        if a_th_rad_land is not None:
            a_th_rad[0] += a_th_rad_land
            a_qv_in[0] += a_qv_land
        # radiation
        if "radiation" in self.keep:
            gr = self.rad.adjoint(T["th"], sc[0], sc[1], sc[3], sc[4], sc[5], T["rho"], T["exner"], self.dz, T["dp"],
                                  tskin, self._cosz_at(k), keep, a_th_rad, a_sw, a_lw)
            a_th = gr["theta"]
            a_qv_in = a_qv_in + gr["qv"]
            for i, n in ((1, "qc"), (3, "qi"), (4, "qs"), (5, "qg")):
                a_sc[i] += gr[n]
            a_ts = a_ts + gr["tskin"]
            a_rho_phys += gr["rho"]
            a_exner, a_dp = gr["exner"], gr["dp"]
        else:
            a_th = a_th_rad
        a_rho, a_rt, a_qv_th = self._thermo_reverse(T, rho, rt, sc[0], {"th": a_th, "rho": a_rho_phys, "pres": a_pres,
                                                                        "exner": a_exner, "dp": a_dp,
                                                                        "rho_s": a_rho_s})
        a_sc[0] = a_qv_in + a_qv_th
        out = {"rho": cp.asarray(xbar["rho"], dtype=cp.float32) + a_rho, "rho_theta": a_rt,
               "rho_u": a_ue / self.rho_edge0, "rho_w": cp.asarray(xbar["rho_w"], dtype=cp.float32), "scalars": a_sc,
               "tskin": a_ts, "tsoil": a_t1}
        self.metrics["physics_reverse_s"] += time.perf_counter() - t0
        return out

    # -- surface diagnostics -----------------------------------------------------------------------------------
    def diagnose_surface(self, state: Mapping[str, cp.ndarray]) -> tuple[dict[str, cp.ndarray], dict]:
        """{t2m, q2m, u10, v10} on the mesh's cells from the lowest level and the skin, and the cache their reverse
        needs."""
        T = self._thermo(state["rho"], state["rho_theta"], state["scalars"][0])
        uc, vc = self.cell_winds(state["rho_u"] / self.rho_edge0)
        lv = {"u0": uc[0], "v0": vc[0], "th0": T["th"][0], "qv0": state["scalars"][0][0], "rho0": T["rho"][0],
              "p0": T["pres"][0], "ex0": T["exner"][0]}
        lv = {k: cp.ascontiguousarray(v) for k, v in lv.items()}
        args = (lv["u0"], lv["v0"], lv["th0"], lv["qv0"], lv["rho0"], lv["p0"], lv["ex0"],
                cp.ascontiguousarray(self.zm[0]), state["tskin"], self.smois, self.vegfra, self.landmask, self.z0)
        t2, q2, u10, v10 = self.bl.diagnose(*args)
        return {"t2m": t2, "q2m": q2, "u10": u10, "v10": v10}, {"T": T, "args": args, "state": state}

    def diagnose_surface_adjoint(self, cache: Mapping[str, Any], a: Mapping[str, cp.ndarray]) -> dict[str, cp.ndarray]:
        """The cotangent of the state from cotangents of {t2m, q2m, u10, v10} (each of length nCells; absent = 0)."""
        n = self.n_cells
        z = cp.zeros((n,), dtype=cp.float32)
        g = self.bl.diagnose_adjoint(*cache["args"], *(cp.ascontiguousarray(a.get(k, z)) for k in SURFACE_METRICS))
        state, T = cache["state"], cache["T"]
        out = self.zero_cotangent()
        full = lambda v: cp.concatenate([v, cp.zeros((self.n_cells_pad - n,), dtype=cp.float32)])   # noqa: E731
        a_t = {k: cp.zeros_like(state["rho"]) for k in ("th", "rho", "pres", "exner")}
        a_t["th"][0] = full(g["th0"])
        a_t["rho"][0] = full(g["rho0"])
        a_t["pres"][0] = full(g["p0"])
        a_t["exner"][0] = full(g["ex0"])
        a_rho, a_rt, a_qv = self._thermo_reverse(T, state["rho"], state["rho_theta"], state["scalars"][0], a_t)
        out["rho"] += a_rho
        out["rho_theta"] += a_rt
        out["scalars"][0] += a_qv
        out["scalars"][0][0] += full(g["qv0"])
        au = cp.zeros((self.nz, self.n_cells_pad), dtype=cp.float32)
        av = cp.zeros_like(au)
        au[0, :n] = g["u0"]
        av[0, :n] = g["v0"]
        out["rho_u"] += self.cell_winds_adjoint(au, av) / self.rho_edge0
        out["tskin"][:n] += g["tskin"]
        return out

    # -- trajectories ------------------------------------------------------------------------------------------
    def _ensure_ring(self, n_steps: int) -> None:
        grow = self.pinned_snapshots and self._ring_steps < n_steps
        super()._ensure_ring(n_steps)
        if grow:
            import cupyx
            st = self.dycore.atmosphere.state
            shapes = {k: tuple(getattr(st, k).shape) for k in ("rho", "rho_theta", "rho_u", "scalars")}
            shapes.update({k: (self.n_cells_pad,) for k in LAND_KEYS})
            self._ring_phys = [{k: cupyx.empty_pinned(s, dtype=np.float32) for k, s in shapes.items()}
                               for _ in range(n_steps)]

    def _snapshot_physics(self, k: int | None) -> dict[str, np.ndarray]:
        st = self.dycore.atmosphere.state
        arrays = {"rho": st.rho, "rho_theta": st.rho_theta, "rho_u": st.rho_u, "scalars": st.scalars,
                  "tskin": self.tskin, "tsoil": self.tsoil}
        if k is None:
            return {key: cp.asnumpy(v) for key, v in arrays.items()}
        for key, v in arrays.items():
            v.get(out=self._ring_phys[k][key])
        return self._ring_phys[k]

    def _view(self) -> dict[str, cp.ndarray]:
        out = {k: getattr(self.dycore.atmosphere.state, k) for k in PROG_KEYS}
        out["tskin"], out["tsoil"] = self.tskin, self.tsoil
        return out

    def forward_trajectory(self, x0: Mapping[str, cp.ndarray], n_steps: int, *,
                           on_step: Callable[[int, dict[str, cp.ndarray]], None] | None = None,
                           store_for_adjoint: bool = True, start_step: int = 0,
                           initial_heating=None, carry_heating: bool = False) -> dict[str, Any]:
        """The regional moist forward with the physics after TEMPO each step; ``x0`` carries tskin and tsoil too."""
        t0 = time.perf_counter()
        self._invalid.fill(0)
        if store_for_adjoint:
            self._ensure_ring(n_steps)
        ringed = store_for_adjoint and self.pinned_snapshots
        pre_ring = self._ring_pre if ringed else None
        mid_ring = self._ring_mid if (ringed and self.use_tempo) else None
        self._restore(x0, start_step * self.dt, rebuild_saved=False)
        self.tskin = cp.asarray(x0.get("tskin", self.tskin0), dtype=cp.float32).copy()
        self.tsoil = cp.asarray(x0.get("tsoil", self.tsoil0), dtype=cp.float32).copy()
        self._clamp_boundary(start_step * self.dt)
        self._hold_land()
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
        pre, mid, phys, rates = [], [], [], []
        if on_step is not None:
            on_step(0, self._view())
        diabatic = initial_heating
        for k in range(n_steps):
            step = start_step + k
            if store_for_adjoint:
                pre.append(self._snapshot(pre_ring, k))
                if diabatic is not None:
                    if self.pinned_snapshots:
                        diabatic.get(out=self._ring_rates[k])
                        rates.append(self._ring_rates[k])
                    else:
                        rates.append(cp.asnumpy(diabatic))
                else:
                    rates.append(None)
            self.dycore.atmosphere.state.time_seconds = step * self.dt
            self._step_dynamics(diabatic)
            diabatic = None
            if self.use_tempo:
                if store_for_adjoint:
                    mid.append(self._snapshot(mid_ring, k))
                rate = self._tempo_forward()
                if self.lagged_heating:
                    diabatic = rate * self.cell_keep_d[None, :]
            if store_for_adjoint:
                phys.append(self._snapshot_physics(k if ringed else None))
            self._physics_forward(step)
            self._clamp_boundary((step + 1) * self.dt)
            self._hold_land()
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            if on_step is not None:
                on_step(k + 1, self._view())
        if int(self._invalid.get()[0]) != 0:
            raise FloatingPointError("regional moist forward: the TEMPO state recovery produced an invalid "
                                     "(negative or non-finite) state")
        end = {k: v.copy() for k, v in self._view().items()}
        cp.cuda.Stream.null.synchronize()
        wall = time.perf_counter() - t0
        self.metrics["forward_steps"] += n_steps
        self.metrics["forward_s"] += wall
        result = {"endpoint": end, "n_steps": n_steps, "pre": pre, "mid": mid, "phys": phys, "rates": rates,
                "wall_s": wall}
        if carry_heating:
            result.update(start_step=start_step, final_heating=diabatic)
        return result

    def adjoint_trajectory(self, traj: Mapping[str, Any],
                           cotangents_by_step: Mapping[int, Mapping[str, cp.ndarray]], *,
                           boundary_vjp=None, final_heating_grad=None, initial_heating_vjp=None) -> dict[str, cp.ndarray]:
        """The reverse sweep (as the base model's), with the physics reversed before TEMPO each step; the
        cotangents and the gradient carry tskin and tsoil."""
        t0 = time.perf_counter()
        n = int(traj["n_steps"])
        xbar = self.zero_cotangent()
        a_rate = final_heating_grad
        offset = traj.get("start_step", 0)
        for k in range(n - 1, -1, -1):
            step = offset + k
            c_t = cotangents_by_step.get(k + 1)
            if c_t:
                for key in STATE_KEYS:
                    if c_t.get(key) is not None:
                        xbar[key] = xbar[key] + c_t[key]
            if boundary_vjp is not None:
                boundary_vjp(step + 1, xbar)
            xbar = self.mask_boundary_cotangent(xbar)
            xbar = self._physics_reverse(traj["phys"][k], step, xbar)
            land = {key: xbar[key] for key in LAND_KEYS}
            atm = {key: xbar[key] for key in PROG_KEYS}
            xmid = self._tempo_reverse(traj["mid"][k], (step + 1) * self.dt, atm, a_rate) if self.use_tempo else atm
            atm, a_rate = self._dynamics_reverse(traj["pre"][k], step * self.dt, traj["rates"][k], xmid)
            xbar = {**atm, **land}
        c0 = cotangents_by_step.get(0)
        if c0:
            for key in STATE_KEYS:
                if c0.get(key) is not None:
                    xbar[key] = xbar[key] + c0[key]
        if boundary_vjp is not None:
            boundary_vjp(offset, xbar)
        if initial_heating_vjp is not None:
            initial_heating_vjp(a_rate)
        xbar = self.mask_boundary_cotangent(xbar)
        cp.cuda.Stream.null.synchronize()
        self.metrics["adjoint_steps"] += n
        self.metrics["adjoint_s"] += time.perf_counter() - t0
        return xbar

    def close(self) -> None:
        self._ring_phys.clear()
        self._cosz.clear()
        super().close()

