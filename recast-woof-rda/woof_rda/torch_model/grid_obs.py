"""RDA's global observation operators on a model's regular latitude-longitude grid and pressure levels.

The grid enters as data: its points become the "cells" of ``GlobalObsOperator`` (k-nearest spherical weights built by
the same ``build_horizontal_knn_weights``), and the pressure levels become its vertical coordinate (log-pressure
brackets built by the same ``build_vertical_interp_weights``). Two operators a slot, both ``GlobalObsOperator``:

* upper air (raob, aircraft, satellite winds, GNSS-RO) on the pressure levels, level 0 the level of highest pressure;
  geopotential / g is the height of each level (GNSS-RO), and observations outside the model's pressure range are
  left out (counted);
* surface (SYNOP, METAR, ships, buoys) on one level: 2 m temperature, 10 m wind, and surface pressure where the
  model's own geopotential profile meets its orography (hypsometric from the levels either side, virtual temperature
  linear in height between them; hypsometric below the lowest level); the operator's own elevation adjustment
  (lapse rate for T, hypsometric for
  pressure) takes it to the station. The sea-level pressure is not read: over high ground its reduction is a
  convention, and inverting it with another convention puts a bias that follows the terrain into the background.
  Surface humidity is left out where the model has no near-surface humidity field (WeatherNext 2 has none).

The state-to-operator mapping is torch (differentiable); the operators run on CuPy when the state is on the card
(NumPy otherwise) in float64, and their exact adjoints give the cotangent that torch's backward takes from there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..engines.global_4dvar.gfs17_window_adapter import GRAVITY, R_D, latlon_to_unit_xyz
from ..engines.global_4dvar.global_obs_ops import (
    UPPER_WIND_GROSS_MS,
    GlobalObsOperator,
    GlobalObsSlot,
    GpsroObsSet,
    SatWindObsSet,
    SurfaceObsSet,
    UpperAirObsSet,
)
from .schema import StateSchema

#: Standard-atmosphere lapse rate used to reduce sea-level pressure to the orography [K m-1].
LAPSE_RATE = 0.0065
UPPER_FAMILIES = ("global_raob", "global_aircraft", "global_satwnd", "global_gpsro")


class GridTables:
    """The grid and levels of one schema, as the operators read them."""

    def __init__(self, schema: StateSchema):
        schema.check()
        self.schema = schema
        lat = np.asarray(schema.lat_deg, dtype=np.float64)
        lon = np.asarray(schema.lon_deg, dtype=np.float64)
        lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
        self.ny, self.nx = lat.size, lon.size
        self.n_cells = int(lat2.size)
        self.lat_cells = lat2.ravel()
        self.lon_cells = lon2.ravel()
        self.mesh_xyz = latlon_to_unit_xyz(self.lat_cells, self.lon_cells)
        lev = np.asarray(schema.levels_hpa, dtype=np.float64)
        self.order = np.argsort(-lev, kind="stable")          # operator level k -> model level index
        self.p_pa = lev[self.order] * 100.0                    # level 0: highest pressure
        self.nz = int(lev.size)
        self.p_min_pa = float(self.p_pa.min())
        self.p_max_pa = float(self.p_pa.max())

    def describe(self) -> Dict[str, Any]:
        return {"cells": self.n_cells, "n_lat": self.ny, "n_lon": self.nx, "levels_pa_ground_up": self.p_pa.tolist(),
                "horizontal": "k nearest grid points, spherical inverse-distance weights (k=4)",
                "vertical": "linear in log pressure between the model's levels"}


# ---------------------------------------------------------------------------------------------------------------------
# State -> operator fields (torch, differentiable)
# ---------------------------------------------------------------------------------------------------------------------

def surface_pressure(h, T, qv, p_lev, z_sfc):
    """Surface pressure (nc,) where the height profile ``h`` (nz, nc; m, level 0 the highest pressure) meets the ground
    ``z_sfc`` (nc,). Between the levels either side: the hypsometric equation from each of the two levels to the
    ground, with the mean virtual temperature of the layer between (virtual temperature linear in height between the
    levels), weighted by where the ground sits between them; exact for an isothermal profile, within 1 Pa of a
    constant lapse rate, and continuous in the ground height and the state. Below the lowest level: hypsometric from
    it with its virtual temperature and the standard lapse rate.

    The first read (log pressure linear in height between the levels; the runs of record of 18 Dec 2026) leaves out
    the lapse inside the layer (64.5 Pa low at 2,000 m in a constant-lapse atmosphere). On ERA5's 13 levels at 0.25 degree (2025-01-06 and
    2023-03-31 12Z) that read was 41 to 63 Pa below ERA5's own surface pressure over ground above 1,500 m, and with
    ERA5 as the background the stations above 1,500 m within 500 m of its ground had O-B +54.6 Pa through it (+5.7
    with ERA5's own surface pressure; +14.4 through this read)."""
    import torch

    nz = h.shape[0]
    p_lev = torch.as_tensor(p_lev, device=h.device, dtype=h.dtype)
    lnp = torch.log(p_lev)
    tv = T * (1.0 + 0.608 * qv)
    above = h > z_sfc[None]
    k = torch.where(above.any(0), above.to(torch.float32).argmax(0), torch.full_like(z_sfc, nz - 1, dtype=torch.int64))
    under = k > 0
    km = (k - 1).clamp(min=0)
    h_k, h_km = h.gather(0, k[None])[0], h.gather(0, km[None])[0]
    tv_k, tv_km = tv.gather(0, k[None])[0], tv.gather(0, km[None])[0]
    span = torch.where(under, h_k - h_km, torch.ones_like(h_k))
    w = (z_sfc - h_km) / span
    tv_s = tv_km + w * (tv_k - tv_km)
    from_above = lnp[k] + GRAVITY * (h_k - z_sfc) / (R_D * 0.5 * (tv_k + tv_s))
    from_below = lnp[km] - GRAVITY * (z_sfc - h_km) / (R_D * 0.5 * (tv_km + tv_s))
    ln_in = w * from_above + (1.0 - w) * from_below
    tv0 = tv[0]
    ln_below = lnp[0] + GRAVITY * (h[0] - z_sfc) / (R_D * (tv0 + 0.5 * LAPSE_RATE * (h[0] - z_sfc)))
    return torch.exp(torch.where(under, ln_in, ln_below))


def operator_fields(tables: GridTables, state: Mapping[str, Any], static: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{"upper": fields on levels (nz, n_cells), "sfc": fields on one level (1, n_cells)} as torch tensors."""
    import torch

    sch = tables.schema
    nz, nc = tables.nz, tables.n_cells
    any_t = state[sch.key("T")]
    dev, dt = any_t.device, any_t.dtype
    order = torch.as_tensor(tables.order, device=dev)

    def lv(role: str):
        return state[sch.key(role)][0].index_select(0, order).reshape(nz, nc)

    up: Dict[str, Any] = {"T": lv("T"), "u": lv("u"), "v": lv("v")}
    up["qv"] = lv("qv") if sch.key("qv") in sch.level_keys else torch.zeros((nz, nc), device=dev, dtype=dt)
    up["p"] = torch.as_tensor(tables.p_pa, device=dev, dtype=dt)[:, None].expand(nz, nc)
    z_sfc = None
    if sch.key("z_sfc") is not None and sch.key("z_sfc") in static:
        z_sfc = torch.as_tensor(static[sch.key("z_sfc")], device=dev, dtype=dt).reshape(nc) / GRAVITY
    up["z_mid"] = lv("z") / GRAVITY if sch.key("z") in sch.level_keys else up["p"] * 0.0
    sfc: Dict[str, Any] = {}
    if sch.key("t2m") and z_sfc is not None and (sch.key("z") in sch.level_keys or sch.key("mslp")):
        t2 = state[sch.key("t2m")][0].reshape(nc)
        if sch.key("z") in sch.level_keys:
            p_sfc = surface_pressure(up["z_mid"], up["T"], up["qv"], tables.p_pa, z_sfc)
        else:
            # No geopotential on levels: sea-level pressure to the orography, p = mslp exp(-g zs / (R_d (T2m + L zs/2))).
            mslp = state[sch.key("mslp")][0].reshape(nc)
            p_sfc = mslp * torch.exp(-GRAVITY * z_sfc / (R_D * (t2 + 0.5 * LAPSE_RATE * z_sfc)))
        up["p_sfc"] = p_sfc
        sfc["T"] = t2[None]
        sfc["u"] = (state[sch.key("u10")][0].reshape(1, nc) if sch.key("u10") else up["u"][:1])
        sfc["v"] = (state[sch.key("v10")][0].reshape(1, nc) if sch.key("v10") else up["v"][:1])
        sfc["qv"] = torch.zeros((1, nc), device=dev, dtype=dt)
        sfc["p"] = p_sfc[None]
        sfc["p_sfc"] = p_sfc
        sfc["z_sfc"] = z_sfc
        sfc["z_mid"] = (z_sfc + 2.0)[None]
    else:
        up["p_sfc"] = up["p"][0]
    up["z_sfc"] = z_sfc if z_sfc is not None else up["p"][0] * 0.0
    return {"upper": up, "sfc": sfc}


# ---------------------------------------------------------------------------------------------------------------------
# torch <-> operator arrays
# ---------------------------------------------------------------------------------------------------------------------

def _cupy_or_none():
    try:
        import cupy
        return cupy
    except Exception:  # no CuPy: the operators run on NumPy
        return None


def to_operator_arrays(fields: Mapping[str, Any]) -> Dict[str, Any]:
    """float64 arrays for the operators, detached from the graph: CuPy (zero-copy) for card tensors, else NumPy."""
    import torch

    cp = _cupy_or_none()
    out = {}
    for k, t in fields.items():
        t64 = t.detach().to(torch.float64).contiguous()
        if t64.is_cuda and cp is not None:
            out[k] = cp.from_dlpack(t64)
        elif t64.is_cuda:
            out[k] = t64.cpu().numpy()
        else:
            out[k] = t64.numpy()
    return out


def from_operator_array(a: Any, like: Any):
    import torch

    if type(a).__module__.startswith("cupy"):
        t = torch.from_dlpack(a)
    else:
        t = torch.from_numpy(np.ascontiguousarray(a))
    return t.to(device=like.device, dtype=like.dtype).reshape(like.shape)


def numpy_fields(fields: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    return {k: v.detach().to("cpu").double().numpy() for k, v in fields.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Observations into slots, by RDA's loader and error model
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class SlotObs:
    upper: GlobalObsSlot
    sfc: GlobalObsSlot
    dropped: Dict[str, int] = field(default_factory=dict)


def _keep_upper(obs, lo: float, hi: float):
    keep = (np.asarray(obs.p_pa) >= lo) & (np.asarray(obs.p_pa) <= hi)
    n_drop = int((~keep).sum())
    if n_drop == 0:
        return obs, 0
    cls = type(obs)
    if cls is UpperAirObsSet:
        return UpperAirObsSet(obs.family, obs.lat_deg[keep], obs.lon_deg[keep], obs.p_pa[keep], obs.var_name[keep],
                              obs.obs_val[keep], obs.sigma[keep], weight=obs.weight,
                              report_id=None if obs.report_id is None else obs.report_id[keep]), n_drop
    return SatWindObsSet(obs.lat_deg[keep], obs.lon_deg[keep], obs.p_pa[keep], obs.var_name[keep], obs.obs_val[keep],
                         obs.sigma[keep], weight=obs.weight), n_drop


def _keep_surface(obs: SurfaceObsSet, has_qv: bool):
    keep = np.ones(obs.obs_val.size, dtype=bool) if has_qv else (np.asarray(obs.var_name) != "qv")
    n_drop = int((~keep).sum())
    if n_drop == 0:
        return obs, 0
    return SurfaceObsSet(obs.lat_deg[keep], obs.lon_deg[keep], obs.elev_m[keep], obs.var_name[keep], obs.obs_val[keep],
                         obs.sigma[keep], gross_check_sigma=obs.gross_check_sigma, weight=obs.weight), n_drop


def load_slots(obs_dir, tables: GridTables, t0_epoch: float, slot_s: float, n_slots: int, *, withheld: bool = False,
               calibrate_upper_errors: bool = True) -> Tuple[Dict[int, SlotObs], Dict[str, Any]]:
    """The window's observations (train split, or the withheld split) in slots 0..n_slots-1, ``slot_s`` apart,
    each at its true time's nearest slot, through the global driver's loader and error model."""
    from types import SimpleNamespace
    from pathlib import Path

    from ..engines.global_4dvar.native_15km_8gpu_4dvar import load_and_partition_train_obs_for_8gpu

    steps = list(range(int(n_slots)))
    layout = SimpleNamespace(cell_l2g=np.arange(tables.n_cells, dtype=np.int64), n_owned_cells=tables.n_cells)
    window_min = (n_slots - 1) * slot_s / 60.0
    by_rank, summary = load_and_partition_train_obs_for_8gpu(
        Path(obs_dir), None, [layout], float(t0_epoch), steps, true_obs_time=True, dt_s=float(slot_s),
        window_minutes=window_min, calibrate_upper_errors=calibrate_upper_errors,
        cell_lat_lon_deg=(tables.lat_cells, tables.lon_cells), withheld=withheld, specific_humidity=True)
    # Surface humidity is read only by a model with a near-surface humidity field (none in this table yet).
    has_qv_sfc = any(k in ("2m_specific_humidity",) for k in tables.schema.surface_keys)
    out: Dict[int, SlotObs] = {}
    dropped = {"upper_outside_levels": 0, "surface_humidity_no_field": 0}
    for s in steps:
        g = by_rank[0][s]
        up = GlobalObsSlot(step=s)
        for name in ("raob", "aircraft", "satwnd"):
            o = getattr(g, name)
            if o is not None:
                o, n = _keep_upper(o, tables.p_min_pa, tables.p_max_pa)
                dropped["upper_outside_levels"] += n
                setattr(up, name, o if o.obs_val.size else None)
        up.gpsro = g.gpsro
        sf = GlobalObsSlot(step=s)
        if g.sfc is not None:
            o, n = _keep_surface(g.sfc, has_qv_sfc)
            dropped["surface_humidity_no_field"] += n
            sf.sfc = o if o.obs_val.size else None
        out[s] = SlotObs(upper=up, sfc=sf)
    summary = dict(summary)
    summary["left_out_for_this_grid"] = dropped
    summary["split"] = "withheld" if withheld else "train"
    return out, summary


#: A surface report whose station is more than this far above or below the model's ground (interpolated to the
#: station) is left out: carried through that much assumed-lapse-rate column, its station pressure is biased low and
#: pulls increments that follow the terrain. Withheld O-B of surface pressure against the height difference after
#: the 8-sigma background check (WeatherNext 2 Mini, 1 degree, 2023-03-31 09Z): within 200 m bias -0.19 hPa, rms
#: 1.7 hPa; 200-500 m -0.1 to -0.4 and 2.1-2.2; beyond 500 m -1.3 to -2.2 and 3.0-4.0 (4.4% of the reports).
SFC_HEIGHT_DIFFERENCE_MAX_M = 500.0


class SlotOperator:
    """The upper-air and surface ``GlobalObsOperator`` of one slot, read as one operator by the global solver."""

    def __init__(self, slot: SlotObs, bg_fields: Mapping[str, Mapping[str, np.ndarray]], tables: GridTables, *,
                 huber_delta: float = 3.0, gross_wind_ms: float = UPPER_WIND_GROSS_MS, k_nn: int = 4,
                 sfc_height_difference_max_m: float = SFC_HEIGHT_DIFFERENCE_MAX_M):
        self.step = slot.upper.step
        self.upper = GlobalObsOperator(tables.mesh_xyz, bg_fields["upper"], slot.upper, huber_delta=huber_delta,
                                       k_nn=k_nn, gross_wind_ms=gross_wind_ms, specific_humidity=True)
        self.sfc = None
        if slot.sfc.sfc is not None and bg_fields.get("sfc"):
            self.sfc = GlobalObsOperator(tables.mesh_xyz, bg_fields["sfc"], slot.sfc, huber_delta=huber_delta,
                                         k_nn=k_nn, gross_wind_ms=gross_wind_ms, specific_humidity=True)
        self.sfc_height_left_out = 0
        if self.sfc is not None and "global_sfc" in self.sfc.ops:
            o = self.sfc.ops["global_sfc"]
            far = np.abs(np.asarray(o.dz_elev, dtype=np.float64)) > float(sfc_height_difference_max_m)
            self.sfc_height_left_out = int(np.sum(far & (o.qc_mask > 0.5)))
            o.qc_mask[far] = 0.0

    def parts(self):
        return [(p, op) for p, op in (("upper", self.upper), ("sfc", self.sfc)) if op is not None and op.ops]

    def eval_cost_and_cotangent(self, phys: Mapping[str, Mapping[str, Any]]):
        jo = 0.0
        metrics: Dict[str, Dict[str, float]] = {}
        cot: Dict[str, Dict[str, Any]] = {}
        for part, op in self.parts():
            j, m, c = op.eval_cost_and_cotangent(phys[part])
            jo += j
            metrics.update(m)
            cot[part] = c
        return jo, metrics, cot

    def counts(self) -> Dict[str, Dict[str, int]]:
        out = {}
        for _, op in self.parts():
            for fname, o in op.ops.items():
                acc = int(np.sum(getattr(o, "qc_mask", np.ones(o.n_obs))))
                out[fname] = {"n_obs": int(o.n_obs), "n_accepted": acc}
                if fname == "global_sfc":
                    out[fname]["n_left_out_station_height_vs_model_ground"] = self.sfc_height_left_out
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Verification against observations (O-B, O-A)
# ---------------------------------------------------------------------------------------------------------------------

def _band(p_pa: np.ndarray) -> np.ndarray:
    """Level bands of upper-air observations: 1000-700, 700-300 and 300-50 hPa (upper bound inclusive)."""
    p = np.asarray(p_pa, dtype=np.float64) / 100.0
    return np.where(p > 700.0, "1000-700", np.where(p > 300.0, "700-300", "300-50")).astype(object)


def _elevation_band(elev_m, shape) -> np.ndarray:
    """Surface observations by station height: "surface" (all), then 0-500, 500-1500 and >1500 m rows beside it."""
    if elev_m is None:
        return np.full(shape, "surface", dtype=object)
    z = np.asarray(elev_m, dtype=np.float64)
    return np.where(z > 1500.0, "surface >1500 m", np.where(z > 500.0, "surface 500-1500 m", "surface <=500 m")
                    ).astype(object)


def innovations(op: SlotOperator, phys: Mapping[str, Mapping[str, Any]], slot: SlotObs) -> List[Dict[str, Any]]:
    """Per family: the observations' variables, pressures, values, model equivalents and kept marks (the gross checks
    made against the background when the operator was built)."""
    rows = []
    for part, gop in op.parts():
        ph = phys[part]
        for fname, o in gop.ops.items():
            if fname == "global_gpsro":
                hx, _ = o.forward_with_partials(ph)
                var = np.full(o.n_obs, "N", dtype=object)
                p = np.full(o.n_obs, np.nan)
            elif fname == "global_sfc":
                hx = o.forward(ph, linear=False)
                var = np.asarray(o.var_name, dtype=object)
                p = np.full(o.n_obs, np.nan)
                elev = np.asarray(slot.sfc.sfc.elev_m, dtype=np.float64)
            else:
                hx = o.forward(ph)
                var = np.asarray(o.var_name, dtype=object)
                src = {"global_raob": slot.upper.raob, "global_aircraft": slot.upper.aircraft,
                       "global_satwnd": slot.upper.satwnd}[fname]
                p = np.asarray(src.p_pa, dtype=np.float64)
            hx = hx.get() if hasattr(hx, "get") else np.asarray(hx)
            rows.append({"family": fname, "var": var, "p_pa": p, "y": np.asarray(o.obs_val, dtype=np.float64),
                         "elev_m": elev if fname == "global_sfc" else None,
                         "hx": np.asarray(hx, dtype=np.float64),
                         "kept": np.asarray(getattr(o, "qc_mask", np.ones(o.n_obs)), dtype=np.float64) > 0.5})
    return rows


def verification_table(rows_b: Sequence[Mapping[str, Any]], rows_a: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """O-B and O-A (observation minus model) bias and RMS by family, variable and level band, over the observations
    the background's gross checks kept; the same observations for both."""
    acc: Dict[Tuple[str, str, str], Dict[str, list]] = {}
    for rb, ra in zip(rows_b, rows_a):
        assert rb["family"] == ra["family"]
        band = _band(rb["p_pa"]) if rb["family"] != "global_sfc" else _elevation_band(rb.get("elev_m"), rb["y"].shape)
        ok = rb["kept"]
        for i in np.nonzero(ok)[0]:
            keys = [(rb["family"], str(rb["var"][i]), str(band[i]) or "outside")]
            if rb["family"] == "global_sfc" and keys[0][2] != "surface":
                keys.append((rb["family"], str(rb["var"][i]), "surface"))
            for key in keys:
                d = acc.setdefault(key, {"omb": [], "oma": []})
                d["omb"].append(rb["y"][i] - rb["hx"][i])
                d["oma"].append(ra["y"][i] - ra["hx"][i])
    table = []
    for (fam, var, band), d in sorted(acc.items()):
        omb = np.asarray(d["omb"])
        oma = np.asarray(d["oma"])
        table.append({"family": fam, "var": var, "band_hpa": band, "n": int(omb.size),
                      "omb_bias": float(omb.mean()), "omb_rms": float(np.sqrt(np.mean(omb ** 2))),
                      "oma_bias": float(oma.mean()), "oma_rms": float(np.sqrt(np.mean(oma ** 2)))})
    return table
