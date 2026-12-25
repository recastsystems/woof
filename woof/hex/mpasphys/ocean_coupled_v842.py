"""Dynamic ocean coupling on the MPAS native physics route (``--ocean-mode coupled``).

Selected by the exact same door flags as the WOOF-ArWen route (``--ocean-mode coupled``,
``--coupled-ocean-grid``, ``--coupled-ocean-init``, ``--coupled-ocean-seconds``, ...).
On this route the coupled exchange runs in the OML1D slot's place and timing in the MPAS
driver (after the surface layer and before the land surface, once per ``dt_pbl``), forced by
MPAS's own pool fluxes:

* shortwave: ``gsw`` (net downward shortwave over open water; ``swdown * (1 - WATER_ALBEDO)``
  over leads under sea ice), positive downward into the ocean (W m-2);
* non-solar heat: ``sfc_emiss * (glw - SIGMA * skintemp^4) - hfx - lh`` (positive downward, W m-2);
* wind stress: ``rho_air * ust^2`` along the lowest-level reconstructed wind
  ``(uReconstructZonal, uReconstructMeridional)``, remapped via 3D Cartesian tangent-vector
  projection and rotated into the Murray tripolar ``(+i, +j)`` frame (N m-2);
* freshwater: ``(raincv + rainncv) - qfx * dt`` plus conservatively routed coastal land runoff
  from ``sfcrunoff``/``udrunoff`` (kg m-2, positive into ocean).

Cell ownership follows the exact same rule as the WOOF-ArWen route (:func:`woof.hex.ocean_coupled.open_ocean_sea_mask`):
only connected global sea cells that overlap wet ocean cells are updated; inland lakes, land,
and unmapped Hex sea cells keep MPAS's own surface untouched, and unmapped sea counts are
recorded in the startup banner and run receipt.

With ``--ocean-mode`` unset or anything other than ``coupled``, nothing in this module is
imported or executed.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

from ..ocean_coupled import (
    ACCUMULATORS,
    CON_HFUS,
    CoupledOceanRefusal,
    KELVIN,
    MODE,
    FLUX_EVERY_S,
    OPTION_KEYS,
    STATE_EVERY_S,
    RD,
    SIGMA,
    SPREAD,
    WATER_ALBEDO,
    WATER_EMISSIVITY,
    _exchange_module,
    _largest_water_component,
    assert_books_close,
    cell_ocean_fraction,
    coastline_terms,
    coverage_refusal,
    open_ocean_sea_mask,
    options as coupled_options,
    own_area_m2,
    runoff_above_highest,
    sst_owner_line,
)


def _log(text: str) -> None:
    print(f"woof hex: {text}", file=sys.stderr, flush=True)


def _vector(pools, pool: str, name: str, n: int, *, required: bool = True):
    field = pools.get(pool, {}).get(name)
    if field is None:
        if required:
            raise CoupledOceanRefusal(f"--ocean-mode coupled (mpas-physics): pool {pool}.{name} is missing")
        return None
    if field.ndim != 1 or field.shape[0] < n:
        raise CoupledOceanRefusal(f"--ocean-mode coupled (mpas-physics): {pool}.{name} has shape {field.shape}, expected >= {n}")
    return field[:n]


def extract_mpas_step_fluxes(
    sfc: dict,
    dp: dict,
    u_bot,
    v_bot,
    psfc,
    dt: float,
    owned,
    xp,
    *,
    ocean_frac=None,
    threshold: float = 0.02,
    routed_runoff=None,
) -> dict:
    """Compute every atmosphere-to-ocean/ice flux increment over one MPAS-physics step (SI units, float64)."""
    dt = float(dt)
    flat = lambda x: xp.asarray(x, dtype=xp.float64).reshape(-1)  # noqa: E731
    owned_b = xp.asarray(owned, dtype=bool).reshape(-1)
    if ocean_frac is None:
        ofrac = owned_b.astype(xp.float64)
    else:
        ofrac = xp.where(owned_b, xp.clip(flat(ocean_frac), 0.0, 1.0), 0.0)

    cover = xp.clip(flat(sfc["xice"]), 0.0, 1.0)
    iced = cover >= float(threshold)
    open_frac = ofrac * xp.where(iced, 1.0 - cover, 1.0)
    ice_frac = ofrac * xp.where(iced, cover, 0.0)

    gsw = xp.maximum(flat(dp["gsw"]), 0.0)
    swdown = xp.maximum(flat(dp["swdown"]), 0.0) if dp.get("swdown") is not None else gsw / max(1.0 - WATER_ALBEDO, 1e-6)
    q_sw = xp.where(iced, swdown * (1.0 - WATER_ALBEDO), gsw)

    glw = flat(dp["glw"])
    emiss = flat(dp["sfc_emiss"]) if dp.get("sfc_emiss") is not None else xp.full_like(glw, WATER_EMISSIVITY)
    tsk = xp.maximum(flat(sfc["skintemp"]), 180.0)
    sst = xp.maximum(flat(sfc["sst"]), 268.0)
    lw_open = emiss * (glw - SIGMA * (tsk ** 4))
    lw_lead = WATER_EMISSIVITY * (glw - SIGMA * (sst ** 4))
    lw_net = xp.where(iced, lw_lead, lw_open)
    hfx = flat(dp["hfx"])
    lh = flat(dp["lh"])
    q_ns = lw_net - hfx - lh

    t2m = xp.maximum(flat(dp["t2m"]), 180.0)
    p_sfc = xp.maximum(flat(psfc), 1000.0)
    rho_a = p_sfc / (RD * t2m)
    ust = flat(dp["ust"])
    u_a = flat(u_bot)
    v_a = flat(v_bot)
    speed = xp.maximum(xp.sqrt(u_a * u_a + v_a * v_a), 1.0e-3)
    tau = rho_a * ust * ust
    taux = tau * u_a / speed
    tauy = tau * v_a / speed

    rain = xp.zeros_like(t2m)
    if dp.get("raincv") is not None:
        rain = rain + xp.maximum(flat(dp["raincv"]), 0.0)
    frozen = xp.zeros_like(t2m)
    if dp.get("rainncv") is not None:
        grid_scale = xp.maximum(flat(dp["rainncv"]), 0.0)
        rain = rain + grid_scale
        if dp.get("sr") is not None:                 # the frozen share of the grid-scale precipitation
            frozen = grid_scale * xp.clip(flat(dp["sr"]), 0.0, 1.0)
    melt = CON_HFUS * frozen / dt                    # W m-2 out of the open water the snow falls on
    q_ns = q_ns - melt
    evap = flat(dp["qfx"])
    runoff_inc = (xp.zeros_like(rain) if routed_runoff is None
                  else xp.where(owned_b, xp.maximum(flat(routed_runoff), 0.0), 0.0))
    fw_step = open_frac * (rain - evap * dt) + runoff_inc

    q_sl_ice = hfx + lh
    heat_gross = open_frac * (xp.abs(q_sw) + xp.abs(lw_net) + xp.abs(hfx) + xp.abs(lh) + melt) * dt
    water_gross = open_frac * (xp.abs(rain) + xp.abs(evap * dt)) + xp.abs(runoff_inc)

    return {
        "acc_q_sw": open_frac * q_sw * dt,
        "acc_q_ns": open_frac * q_ns * dt,
        "acc_taux": open_frac * taux * dt,
        "acc_tauy": open_frac * tauy * dt,
        "acc_fw": fw_step,
        "acc_ice": ofrac * cover * dt,
        "acc_ice_heat": ice_frac * (swdown - q_sl_ice) * dt,
        "acc_ice_water": ice_frac * rain,
        "acc_heat_gross": heat_gross,
        "acc_water_gross": water_gross,
        "acc_f_sw_down": ofrac * swdown * dt,
        "acc_f_lw_down": ofrac * glw * dt,
        "acc_t_air_c": ofrac * (t2m - KELVIN) * dt,
        "acc_q_sl_ice": ofrac * q_sl_ice * dt,
        "acc_taux_ice": ofrac * taux * dt,
        "acc_tauy_ice": ofrac * tauy * dt,
        "acc_snowfall": ofrac * frozen,
    }


class MpasCoupledOcean:
    """Dynamic ocean coupled in the MPAS physics OML slot (``--ocean-mode coupled``)."""

    def __init__(self, provider, options_: dict[str, Any]):
        self.provider = provider
        self.run_options = dict(options_)
        self.X = _exchange_module()
        self.window_s = float(self.run_options["coupling_seconds"])
        self.sea_ice_opt = str(self.run_options.get("sea_ice", "held"))
        self.threshold = 0.02
        self.steps = 0
        self.couplings = 0
        self.acc_s = 0.0
        self.ocean_seconds = 0.0
        self.setup_seconds = 0.0
        self.books: list[dict] = []
        self._cum_books = {
            "heat_atm_j": 0.0, "heat_ocean_j": 0.0, "heat_gross_j": 0.0,
            "water_atm_kg": 0.0, "water_ocean_kg": 0.0, "water_gross_kg": 0.0,
            "worst_heat_gross_rel": 0.0, "worst_water_gross_rel": 0.0,
        }
        self._final_books_logged = False
        self._started = False
        self._pending_restore = None
        self.n = 0
        self.ocean = None
        self.grid = None
        self.weights = None
        self.ex_atm = None
        self.owned = None
        self.ocean_frac = None
        self.acc = {}
        self.sst_atm = None
        self.runoff_prev = None
        self._ice_atm = None
        self.cell_ownership = {}
        self.coastline = {}
        self.options = {}
        self.atm_device = 0
        self.ocean_device = 0
        self._execution = None
        self._comm = None
        self._rank = 0
        self._size = 1
        self._multi_rank = False
        self._global_n = 0
        self._owned_idx_by_rank = None
        self._global_owned = None
        self._global_ocean_frac = None
        self._global_sst_atm = None
        self._global_ice_atm = None
        self.acc_runoff = None

    def bind_execution(self, execution) -> None:
        """Bind multi-rank execution communicator/partitions (mirrors ``waves._attach_mpas_ranks``)."""
        comm = execution.wave_rank_comm() if hasattr(execution, "wave_rank_comm") else getattr(execution, "comm", None)
        if comm is None:
            return
        size = int(comm.Get_size())
        if size <= 1:
            return
        self._execution = execution
        self._comm = comm
        self._rank = int(comm.Get_rank())
        self._size = size
        self._multi_rank = True

    def _active_acc_keys(self) -> tuple[str, ...]:
        return ACCUMULATORS if self.sea_ice_opt == "mevp" else ACCUMULATORS[:10]

    def _start(self, pools, n: int) -> None:
        import cupy as cp

        t0 = time.perf_counter()
        mesh = pools["mesh"]
        sfc = pools["sfc_input"]
        if not self._multi_rank:
            n_total = int(mesh.get("nCells", n))
            if n != n_total:
                raise CoupledOceanRefusal(
                    f"--ocean-mode coupled (mpas-physics) runs the whole mesh on one rank; "
                    f"this rank solves {n} of {n_total} cells"
                )
        self.n = n
        self.atm_device = int(cp.cuda.Device().id)
        self.acc = {name: cp.zeros(n, dtype=cp.float64) for name in ACCUMULATORS}
        self.acc_runoff = cp.zeros(n, dtype=cp.float64)
        self.sst_atm = cp.zeros(n, dtype=cp.float64)
        self.runoff_prev = cp.zeros(n, dtype=cp.float64)

        if "landmask" in mesh:
            local_landmask = cp.asnumpy(mesh["landmask"][:n]).reshape(-1).astype(np.int32)
        elif "landmask" in sfc:
            local_landmask = cp.asnumpy(sfc["landmask"][:n]).reshape(-1).astype(np.int32)
        else:
            xland = cp.asnumpy(sfc["xland"][:n]).reshape(-1)
            local_landmask = np.where(xland > 1.5, 0, 1).astype(np.int32)

        local_lakemask = None
        for pool_name in ("sfc_input", "mesh"):
            for key in ("lakemask", "tc_lakemask"):
                if key in pools.get(pool_name, {}):
                    local_lakemask = cp.asnumpy(pools[pool_name][key][:n]).reshape(-1)
                    break
            if local_lakemask is not None:
                break

        if self._multi_rank:
            local_xice = cp.asnumpy(sfc["xice"][:n]).astype(np.float64) if self.sea_ice_opt == "mevp" else None
            gathered_meta = self._comm.gather(
                {"landmask": local_landmask, "lakemask": local_lakemask, "xice": local_xice},
                root=0,
            )
            if self._rank != 0:
                init_pkg = self._comm.scatter(None, root=0)
                self.options = dict(init_pkg["options"])
                self.owned = cp.asarray(init_pkg["owned"], dtype=bool)
                self.ocean_frac = cp.asarray(init_pkg["ocean_frac"], dtype=cp.float64)
                self._started = True
                if self._pending_restore is not None:
                    saved = self._pending_restore
                    self._pending_restore = None
                    self._apply_restore(saved)
                else:
                    self.sst_atm[...] = cp.asarray(init_pkg["sst_atm"])
                    ice_p = init_pkg.get("ice_atm")
                    self._ice_atm = None if ice_p is None else {k: cp.asarray(v) for k, v in ice_p.items()}
                    self._publish(pools)
                return

            global_mesh, _, _ = self._execution.wave_input()
            g_arr = global_mesh.arrays
            n_global = int(global_mesh.dimensions["nCells"])
            self._global_n = n_global
            g_ord = g_arr.get("cell_order_original")
            g_ord_arr = None if g_ord is None else np.asarray(g_ord, dtype=np.int64)
            partitions = self._execution.partitions
            owned_idx_by_rank = []
            for p in partitions:
                ids = np.asarray(p.cell_l2g[: int(p.n_owned_cells)], dtype=np.int64)
                owned_idx_by_rank.append(ids if g_ord_arr is None else g_ord_arr[ids])
            self._owned_idx_by_rank = owned_idx_by_rank
            lat = np.asarray(g_arr["latCell"], dtype=np.float64).reshape(-1)
            lon = np.asarray(g_arr["lonCell"], dtype=np.float64).reshape(-1)
            area_host = np.asarray(g_arr["areaCell"], dtype=np.float64).reshape(-1)
            coc = (np.where(np.asarray(g_arr["cellsOnCell"], dtype=np.int64) >= 0, np.asarray(g_arr["cellsOnCell"], dtype=np.int64) + 1, 0) if "cellsOnCell" in g_arr else None)
            nec = np.asarray(g_arr["nEdgesOnCell"]).reshape(-1) if "nEdgesOnCell" in g_arr else None
            if g_ord_arr is not None:
                inv = np.empty_like(g_ord_arr)
                inv[g_ord_arr] = np.arange(n_global, dtype=np.int64)
                lat = lat[inv]
                lon = lon[inv]
                area_host = area_host[inv]
                if coc is not None and nec is not None:
                    if coc.ndim == 2 and coc.shape[0] != n_global and coc.shape[1] == n_global:
                        coc = coc.T
                    coc_ord = coc[inv]
                    valid = (coc_ord >= 1) & (coc_ord <= n_global)
                    coc = np.where(valid, g_ord_arr[np.where(valid, coc_ord - 1, 0)] + 1, 0)
                    nec = nec[inv]
            elif coc is not None and coc.ndim == 2 and coc.shape[0] != n_global and coc.shape[1] == n_global:
                coc = coc.T

            landmask = np.zeros(n_global, dtype=np.int32)
            has_lake = any(item["lakemask"] is not None for item in gathered_meta)
            lakemask = np.zeros(n_global, dtype=np.float32) if has_lake else None
            xice_global = np.zeros(n_global, dtype=np.float64) if self.sea_ice_opt == "mevp" else None
            for r, item in enumerate(gathered_meta):
                idx_r = owned_idx_by_rank[r]
                landmask[idx_r] = item["landmask"]
                if has_lake and item["lakemask"] is not None:
                    lakemask[idx_r] = item["lakemask"]
                if xice_global is not None and item["xice"] is not None:
                    xice_global[idx_r] = item["xice"]
        else:
            self._global_n = n
            lat = cp.asnumpy(mesh["latCell"][:n]).astype(np.float64)
            lon = cp.asnumpy(mesh["lonCell"][:n]).astype(np.float64)
            area_host = cp.asnumpy(mesh["areaCell"][:n]).astype(np.float64)
            landmask = local_landmask
            lakemask = local_lakemask
            coc = cp.asnumpy(mesh["cellsOnCell"][:n]) if "cellsOnCell" in mesh else None
            nec = cp.asnumpy(mesh["nEdgesOnCell"][:n]).reshape(-1) if "nEdgesOnCell" in mesh else None
            if coc is not None and coc.ndim == 2 and coc.shape[0] != n and coc.shape[1] == n:
                coc = coc.T
            xice_global = None

        dev = self.run_options.get("device")
        self.ocean_device = self.atm_device if dev is None else int(dev)
        X = self.X
        ocean_sea_ice = "mevp" if self.sea_ice_opt == "mevp" else "none"
        try:
            self.ocean = X.OceanStepper(
                self.run_options["grid"], self.run_options["init"],
                dt_s=self.window_s, xp=cp, device=self.ocean_device, sea_ice=ocean_sea_ice,
            )
        except ValueError as err:
            raise CoupledOceanRefusal(f"--ocean-mode coupled (mpas-physics): {err}") from err
        self.grid = self.ocean.grid
        self.options = {
            "coupling_seconds": self.window_s,
            "sst_match": bool(self.run_options.get("sst_match", False)),
            "subcells": int(self.run_options.get("subcells", 6)),
            "sea_ice": self.sea_ice_opt,
            "grid_sha256": self.grid.sha256,
            "init_sha256": self.ocean.init.sha256,
        }
        if np.abs(lat).max() <= math.pi / 2 + 1e-6:
            lat, lon = np.degrees(lat), np.degrees(lon)

        raw_water = (landmask == 0)
        sea = open_ocean_sea_mask(
            landmask, lakemask=lakemask, cells_on_cell=coc, n_edges_on_cell=nec,
        )
        ofrac_host = cell_ocean_fraction(sea)
        gen = X.unit_xyz(lat, lon)
        cache = self.run_options.get("cache_dir") or os.path.join(
            os.path.dirname(os.path.abspath(self.run_options["grid"])), "exchange-cache"
        )
        try:
            self.weights = X.build_weights(
                self.grid, gen, sea, kind="mpas_voronoi",
                ns=int(self.run_options.get("subcells", 6)), cache_dir=cache, log=_log,
            )
        except ValueError as err:
            raise CoupledOceanRefusal(f"--ocean-mode coupled (mpas-physics): {err}") from err
        refusal = coverage_refusal(self.weights.stats)
        if refusal:
            raise CoupledOceanRefusal(refusal)

        from woof.globe.ocean_dyn.grid import RADIUS
        own_area = own_area_m2(area_host, RADIUS)
        owned_host = np.asarray(self.weights.owned, dtype=bool)
        atm_sea_n = int(sea.sum())
        owned_n = int(owned_host.sum())
        unmapped_sea_n = int((sea & ~owned_host).sum())
        excluded_lakes_n = int((raw_water & ~sea).sum())
        self.cell_ownership = {
            "total_cells": int(self._global_n),
            "land_cells": int((~raw_water).sum()),
            "atm_water_cells": int(raw_water.sum()),
            "excluded_lake_cells": excluded_lakes_n,
            "atm_sea_cells": atm_sea_n,
            "owned_cells": owned_n,
            "unmapped_atm_sea_cells": unmapped_sea_n,
            "unmapped_atm_sea_fraction": float(unmapped_sea_n / max(atm_sea_n, 1)),
            "fractional_sea_cells": 0,
        }
        self.coastline = {
            "owned_own_area_m2": float(own_area[owned_host].sum()),
            "exchange_area_m2": float(np.asarray(self.weights.s_area).sum()),
        }
        self.coastline["own_over_exchange"] = self.coastline["owned_own_area_m2"] / self.coastline["exchange_area_m2"]
        with cp.cuda.Device(self.atm_device):
            self.ex_atm = X.Exchange(self.weights, cp, atm_area_m2=own_area,
                                     grid=self.grid, atm_lat_deg=lat, atm_lon_deg=lon)
        self._global_owned = owned_host
        self._global_ocean_frac = np.where(owned_host, ofrac_host, 0.0).astype(np.float64)
        if self._multi_rank:
            idx0 = self._owned_idx_by_rank[0]
            self.owned = cp.asarray(self._global_owned[idx0])
            self.ocean_frac = cp.asarray(self._global_ocean_frac[idx0], dtype=cp.float64)
        else:
            self.owned = cp.asarray(owned_host)
            self.ocean_frac = cp.asarray(self._global_ocean_frac, dtype=cp.float64)
        self.setup_seconds = time.perf_counter() - t0
        self._started = True

        co = self.cell_ownership
        kind = "tripolar" if getattr(self.grid, "tripolar", False) else "regular"
        cells_label = f"{self._global_n} cells, {self._size} ranks" if self._multi_rank else f"{n} cells"
        _log(
            f"coupled ocean active: hex (mpas-physics, {cells_label}) <-> "
            f"arwen_global.ocean_dyn ({self.grid.ny} x {self.grid.nx} x {self.grid.nz} {kind}, "
            f"sea_ice={self.sea_ice_opt}) every {self.window_s:g} s "
            f"[atm gpu={self.atm_device}, ocean gpu={self.ocean_device}]; "
            f"ownership: {co['owned_cells']}/{co['atm_sea_cells']} hex sea cells coupled, "
            f"{co['unmapped_atm_sea_cells']} unmapped hex sea cells kept uncoupled, "
            f"{co['excluded_lake_cells']} inland lake cells excluded, "
            f"{co['land_cells']} land cells untouched; setup {self.setup_seconds:.1f} s"
        )
        _log(sst_owner_line(self.window_s, co["owned_cells"]))

        if self._pending_restore is not None:
            saved = self._pending_restore
            self._pending_restore = None
            self._apply_restore(saved)
            if self._multi_rank:
                pkgs = [None] + [{
                    "options": dict(self.options),
                    "owned": np.ascontiguousarray(self._global_owned[self._owned_idx_by_rank[r]]),
                    "ocean_frac": np.ascontiguousarray(self._global_ocean_frac[self._owned_idx_by_rank[r]]),
                    "sst_atm": None,
                    "ice_atm": None,
                } for r in range(1, self._size)]
                self._comm.scatter(pkgs, root=0)
        else:
            ice_kw = {}
            if self.sea_ice_opt == "mevp":
                xice = (cp.asarray(np.clip(xice_global, 0.0, 1.0)) if self._multi_rank
                        else cp.clip(sfc["xice"][:n].astype(cp.float64), 0.0, 1.0))
                ice_kw["ice_conc"] = cp.asnumpy(self.ex_atm.to_ocean(xice, spread=False))
            from ..ocean_coupled import balance_start_currents
            self.start_currents = balance_start_currents(self.ocean, self.run_options)
            self.ocean.start(**ice_kw)
            self._pull_ocean_state()
            if self._multi_rank:
                pkgs = [None] + [{
                    "options": dict(self.options),
                    "owned": np.ascontiguousarray(self._global_owned[self._owned_idx_by_rank[r]]),
                    "ocean_frac": np.ascontiguousarray(self._global_ocean_frac[self._owned_idx_by_rank[r]]),
                    "sst_atm": np.ascontiguousarray(self._global_sst_atm[self._owned_idx_by_rank[r]]),
                    "ice_atm": (None if self._global_ice_atm is None else
                                {k: np.ascontiguousarray(v[self._owned_idx_by_rank[r]])
                                 for k, v in self._global_ice_atm.items()}),
                } for r in range(1, self._size)]
                self._comm.scatter(pkgs, root=0)
            self._publish(pools)
            self._write_out(0.0, {})

    def _to_ocean_card(self, v):
        import cupy as cp

        if self.ocean_device == self.atm_device or not hasattr(v, "shape"):
            return v
        host = cp.asnumpy(v)
        with cp.cuda.Device(self.ocean_device):
            return cp.asarray(host)

    def _from_ocean_card(self, v):
        import cupy as cp

        if self.ocean_device == self.atm_device:
            return v
        with cp.cuda.Device(self.ocean_device):
            host = cp.asnumpy(v)
        with cp.cuda.Device(self.atm_device):
            return cp.asarray(host)

    def _pull_ocean_state(self) -> None:
        import cupy as cp

        with self.ocean._on():
            top_k = self.ocean.top_c() + 273.15
        sst_g = self.ex_atm.to_atmosphere(self._from_ocean_card(top_k))
        ice_g = None
        if self.sea_ice_opt == "mevp" and hasattr(self.ocean, "sea_ice_fields"):
            ice_o = self.ocean.sea_ice_fields()
            if ice_o is not None:
                ice_g = {
                    k: self.ex_atm.to_atmosphere(self._from_ocean_card(v))
                    for k, v in ice_o.items()
                }
        if not self._multi_rank:
            self.sst_atm[...] = sst_g
            self._ice_atm = ice_g
            return
        self._global_sst_atm = cp.asnumpy(sst_g)
        self._global_ice_atm = None if ice_g is None else {k: cp.asnumpy(v) for k, v in ice_g.items()}
        idx0 = self._owned_idx_by_rank[0]
        self.sst_atm[...] = cp.asarray(self._global_sst_atm[idx0])
        self._ice_atm = (None if self._global_ice_atm is None
                         else {k: cp.asarray(v[idx0]) for k, v in self._global_ice_atm.items()})

    def _publish(self, pools) -> None:
        import cupy as cp

        n = self.n
        sfc = pools["sfc_input"]
        owned = self.owned
        ofrac = self.ocean_frac
        sst_k = self.sst_atm
        if self._ice_atm is not None:
            ice_c = cp.clip(self._ice_atm["ice_conc"], 0.0, 1.0)
            sfc["xice"][:n] = cp.where(owned, ice_c, sfc["xice"][:n]).astype(sfc["xice"].dtype)
            if "sfc_albedo" in pools.get("diag_physics", {}):
                alb = pools["diag_physics"]["sfc_albedo"][:n]
                has_i = owned & (ice_c >= np.float32(self.threshold))
                mixed_alb = ice_c * 0.75 + (1.0 - ice_c) * WATER_ALBEDO
                pools["diag_physics"]["sfc_albedo"][:n] = cp.where(has_i, mixed_alb, alb).astype(alb.dtype)
        ice = sfc["xice"][:n] >= np.float32(self.threshold)
        old_sst = sfc["sst"][:n].astype(cp.float64)
        sfc["sst"][:n] = cp.where(owned, ofrac * sst_k + (1.0 - ofrac) * old_sst, old_sst).astype(sfc["sst"].dtype)
        old_tsk = sfc["skintemp"][:n].astype(cp.float64)
        new_tsk = cp.where(owned & ~ice, ofrac * sst_k + (1.0 - ofrac) * old_tsk, old_tsk)
        if self._ice_atm is not None:
            ice_t = cp.clip(self._ice_atm["ice_tsfc_k"], 210.0, 273.15)
            new_tsk = cp.where(owned & ice, ofrac * ice_t + (1.0 - ofrac) * old_tsk, new_tsk)
        sfc["skintemp"][:n] = new_tsk.astype(sfc["skintemp"].dtype)

    def launch_slot(self, call) -> None:
        """Execute one MPAS physics step in the OML slot."""
        import cupy as cp

        pools = call.pools
        mesh = pools["mesh"]
        n = int(mesh["nCellsSolve"])
        if not self._started:
            self._start(pools, n)
        dt = float(call.dt)
        if self.steps == 0:
            ratio = self.window_s / dt
            if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
                raise CoupledOceanRefusal(
                    f"--ocean-mode coupled (mpas-physics): physics step {dt:g} s does not divide "
                    f"coupling window {self.window_s:g} s"
                )
        diag = pools["diag"]
        u_bot = diag["uReconstructZonal"][0, :n]
        v_bot = diag["uReconstructMeridional"][0, :n]
        psfc = _vector(pools, "diag", "surface_pressure", n)
        sfc = {k: _vector(pools, "sfc_input", k, n) for k in ("xland", "xice", "sst", "skintemp")}
        dp = {k: _vector(pools, "diag_physics", k, n) for k in ("hfx", "lh", "qfx", "gsw", "glw", "ust", "t2m")}
        for opt in ("sfc_emiss", "swdown", "raincv", "rainncv", "sr", "sfcrunoff", "udrunoff"):
            dp[opt] = _vector(pools, "diag_physics", opt, n, required=False)

        routed_runoff = None
        if dp.get("sfcrunoff") is not None:
            cur = cp.maximum(dp["sfcrunoff"].astype(cp.float64), 0.0)
            if dp.get("udrunoff") is not None:
                cur = cur + cp.maximum(dp["udrunoff"].astype(cp.float64), 0.0)
            inc = runoff_above_highest(cur, self.runoff_prev, cp)
            if self._multi_rank:
                self.acc_runoff += inc
            else:
                routed_runoff = self.ex_atm.route_runoff(inc)

        inc = extract_mpas_step_fluxes(
            sfc, dp, u_bot, v_bot, psfc, dt, self.owned, cp,
            ocean_frac=self.ocean_frac, threshold=self.threshold, routed_runoff=routed_runoff,
        )
        for name in ACCUMULATORS:
            self.acc[name] += inc[name]
        self.steps += 1
        self.acc_s += dt
        if self.acc_s >= self.window_s - 1.0e-6:
            self._couple(self.acc_s, pools)

    def _couple(self, acc_s: float, pools) -> None:
        import cupy as cp

        t0 = time.perf_counter()
        X = self.X
        if abs(acc_s - self.window_s) > 1.0e-6:
            raise CoupledOceanRefusal(f"coupled ocean: window summed {acc_s:g} s for a {self.window_s:g} s step")

        if self._multi_rank:
            keys = self._active_acc_keys()
            local_pkt = (None if self._rank == 0 else {
                "acc_s": float(acc_s),
                "arrays": {k: cp.asnumpy(self.acc[k]) for k in keys},
                "acc_runoff": cp.asnumpy(self.acc_runoff),
            })
            gathered = self._comm.gather(local_pkt, root=0)
            if self._rank != 0:
                upd = self._comm.scatter(None, root=0)
                self.sst_atm[...] = cp.asarray(upd["sst_atm"])
                ice_p = upd.get("ice_atm")
                self._ice_atm = None if ice_p is None else {k: cp.asarray(v) for k, v in ice_p.items()}
                for name in ACCUMULATORS:
                    self.acc[name][...] = 0.0
                self.acc_runoff[...] = 0.0
                self.acc_s = 0.0
                self.couplings += 1
                self._publish(pools)
                return

            n_global = self._global_n
            global_host = {k: np.zeros(n_global, dtype=np.float64) for k in keys}
            global_runoff = np.zeros(n_global, dtype=np.float64)
            idx0 = self._owned_idx_by_rank[0]
            for k in keys:
                global_host[k][idx0] = cp.asnumpy(self.acc[k])
            global_runoff[idx0] = cp.asnumpy(self.acc_runoff)
            for r in range(1, self._size):
                pkt = gathered[r]
                idx_r = self._owned_idx_by_rank[r]
                for k in keys:
                    global_host[k][idx_r] = pkt["arrays"][k]
                global_runoff[idx_r] = pkt["acc_runoff"]
            acc_map = {k: cp.asarray(v) for k, v in global_host.items()}
            if np.any(global_runoff > 0.0):
                routed = self.ex_atm.route_runoff(cp.asarray(global_runoff))
                routed = cp.where(cp.asarray(self._global_owned), cp.maximum(routed, 0.0), 0.0)
                acc_map["acc_fw"] = acc_map["acc_fw"] + routed
                acc_map["acc_water_gross"] = acc_map["acc_water_gross"] + routed
        else:
            acc_map = self.acc

        mean = {k: acc_map[k] / acc_s for k in ("acc_q_sw", "acc_q_ns", "acc_taux", "acc_tauy", "acc_fw", "acc_ice")}
        on_ocean = {k: self.ex_atm.to_ocean(v, spread=k in SPREAD)
                    for k, v in mean.items() if k not in ("acc_taux", "acc_tauy")}
        taux_o, tauy_o = self.ex_atm.to_ocean_vector(mean["acc_taux"], mean["acc_tauy"], to_grid=True)
        fc_atm = {
            "q_sw": on_ocean["acc_q_sw"],
            "q_ns": on_ocean["acc_q_ns"],
            "taux": taux_o,
            "tauy": tauy_o,
            "fw": on_ocean["acc_fw"],
            "ice": cp.clip(on_ocean["acc_ice"], 0.0, 1.0),
            "time_s": float(self.couplings + 0.5) * self.window_s,
            "_stress_rotated": True,
        }
        if self.sea_ice_opt == "mevp":
            ti_x, ti_y = self.ex_atm.to_ocean_vector(
                acc_map["acc_taux_ice"] / acc_s, acc_map["acc_tauy_ice"] / acc_s, to_grid=True,
            )
            fc_atm.update(
                taux_ice=ti_x,
                tauy_ice=ti_y,
                f_sw_down=self.ex_atm.to_ocean(acc_map["acc_f_sw_down"] / acc_s, spread=False),
                f_lw_down=self.ex_atm.to_ocean(acc_map["acc_f_lw_down"] / acc_s, spread=False),
                t_air_c=self.ex_atm.to_ocean(acc_map["acc_t_air_c"] / acc_s, spread=False),
                q_sens_lat_up=self.ex_atm.to_ocean(acc_map["acc_q_sl_ice"] / acc_s, spread=False),
                snowfall_kg_m2_s=self.ex_atm.to_ocean(acc_map["acc_snowfall"] / acc_s, spread=True),
            )

        heat_atm = acc_map["acc_q_sw"] + acc_map["acc_q_ns"]
        water_atm = acc_map["acc_fw"]
        heat_gross = acc_map["acc_heat_gross"]
        water_gross = acc_map["acc_water_gross"]
        fc = {k: self._to_ocean_card(v) for k, v in fc_atm.items()}
        with cp.cuda.Device(self.ocean_device):
            books0 = cp.asnumpy(self.ocean.state["books"])
        self.ocean.step(fc)
        t_end = float(self.couplings + 1) * self.window_s
        extreme = self.ocean.check(t_end)
        with cp.cuda.Device(self.ocean_device):
            books1 = cp.asnumpy(self.ocean.state["books"])
        book = X.coupling_books(
            self.ex_atm,
            heat_atm_j_m2=heat_atm,
            water_atm_kg_m2=water_atm,
            fc=fc_atm,
            window_s=acc_s,
            ocean_books_before=books0,
            ocean_books_after=books1,
            own_area=True,
            heat_gross_j_m2=heat_gross,
            water_gross_kg_m2=water_gross,
            ice_heat_to_ocean_j=float(getattr(self.ocean, "last_ice_heat_to_ocean_j", 0.0)),
        )
        book.update(
            time_s=t_end, window_s=acc_s, **extreme,
            over_ice_heat_atm_j=self.ex_atm.integral_atm(acc_map["acc_ice_heat"], own_area=True),
            over_ice_water_atm_kg=self.ex_atm.integral_atm(acc_map["acc_ice_water"], own_area=True),
            ocean_step_s=self.ocean.seconds,
        )
        book.update(coastline_terms(book, self.ex_atm.integral_atm(heat_atm), self.ex_atm.integral_atm(water_atm)))
        self.books.append(book)
        self._cum_books["heat_atm_j"] += float(book["heat_atm_j"])
        self._cum_books["heat_ocean_j"] += float(book["heat_ocean_j"])
        self._cum_books["heat_gross_j"] += float(book["heat_gross_j"])
        self._cum_books["water_atm_kg"] += float(book["water_atm_kg"])
        self._cum_books["water_ocean_kg"] += float(book["water_ocean_kg"])
        self._cum_books["water_gross_kg"] += float(book["water_gross_kg"])
        self._cum_books["worst_heat_gross_rel"] = max(self._cum_books["worst_heat_gross_rel"], float(book["heat_gross_rel"]))
        self._cum_books["worst_water_gross_rel"] = max(self._cum_books["worst_water_gross_rel"], float(book["water_gross_rel"]))
        path = self.run_options.get("books")
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(book, sort_keys=True) + "\n")
        assert_books_close(book, X.BOOKS_REL_TOL, time_s=t_end)
        self._pull_ocean_state()
        self._write_out(t_end, fc_atm)
        if self._multi_rank:
            upds = [None] + [{
                "sst_atm": np.ascontiguousarray(self._global_sst_atm[self._owned_idx_by_rank[r]]),
                "ice_atm": (None if self._global_ice_atm is None else
                            {k: np.ascontiguousarray(v[self._owned_idx_by_rank[r]])
                             for k, v in self._global_ice_atm.items()}),
            } for r in range(1, self._size)]
            self._comm.scatter(upds, root=0)
        for name in ACCUMULATORS:
            self.acc[name][...] = 0.0
        if self.acc_runoff is not None:
            self.acc_runoff[...] = 0.0
        self.acc_s = 0.0
        self.couplings += 1
        self._publish(pools)
        self.ocean_seconds += time.perf_counter() - t0

    def _write_out(self, t_end: float, fc_atm: dict) -> None:
        """With an ``out`` folder: 6-hourly forcing and daily ocean state snapshots (rank 0 only)."""
        import cupy as cp
        from datetime import datetime, timedelta

        if self._multi_rank and self._rank != 0:
            return
        out = self.run_options.get("out")
        if not out:
            return
        os.makedirs(out, exist_ok=True)
        origin = getattr(getattr(self.provider, "session", None), "start_time", None)
        if isinstance(origin, str):
            origin = datetime.fromisoformat(origin.replace("_", "T"))
        elif origin is None:
            origin = datetime(1970, 1, 1)
        valid = (origin + timedelta(seconds=float(t_end))).strftime("%Y-%m-%dT%H:%MZ")
        stamp = valid.replace(":", "")

        def save(name, arrays):
            final = os.path.join(out, f"{name}-{stamp}.npz")
            tmp = final + ".part.npz"
            np.savez(tmp, **arrays, meta_json=np.asarray(json.dumps(
                {"valid_utc": valid, "time_s": float(t_end), "window_s": self.window_s,
                 "ocean": self.ocean.identity()}, sort_keys=True)))
            os.replace(tmp, final)

        if fc_atm and abs(math.remainder(t_end, FLUX_EVERY_S)) < 1e-6:
            save("flux", {k: cp.asnumpy(v).astype(np.float32) for k, v in fc_atm.items() if hasattr(v, "shape")})
        if abs(math.remainder(t_end, STATE_EVERY_S)) < 1e-6:
            with cp.cuda.Device(self.ocean_device):
                st = self.ocean.state
                payload = {k: cp.asnumpy(st[k]).astype(np.float32) for k in ("theta", "u", "v", "eta", "hbl")}
                if self.sea_ice_opt == "mevp":
                    ice_f = self.ocean.sea_ice_fields()
                    if ice_f is not None:
                        for k, v in ice_f.items():
                            payload[k] = cp.asnumpy(v).astype(np.float32)
                save("state", payload)

    def log_final_books(self) -> None:
        if self._final_books_logged or (self._multi_rank and self._rank != 0):
            return
        self._final_books_logged = True
        cb = self._cum_books
        h_scale = max(cb["heat_gross_j"], abs(cb["heat_atm_j"]), abs(cb["heat_ocean_j"]), 1.0e-300)
        w_scale = max(cb["water_gross_kg"], abs(cb["water_atm_kg"]), abs(cb["water_ocean_kg"]), 1.0e-300)
        _log(
            f"coupled ocean final books (mpas-physics, {self.couplings} couplings, {self.steps} steps, "
            f"ocean {self.ocean_seconds:.2f} s): "
            f"cum_heat atm {cb['heat_atm_j']:.6e} J ocean {cb['heat_ocean_j']:.6e} J "
            f"gross_rel {abs(cb['heat_atm_j'] - cb['heat_ocean_j']) / h_scale:.2e}; "
            f"cum_water atm {cb['water_atm_kg']:.6e} kg ocean {cb['water_ocean_kg']:.6e} kg "
            f"gross_rel {abs(cb['water_atm_kg'] - cb['water_ocean_kg']) / w_scale:.2e}"
        )

    def restart_state(self) -> dict | None:
        if not self._started:
            return None
        import cupy as cp

        ocn_arrays = None
        if self.ocean is not None:
            with cp.cuda.Device(self.ocean_device):
                ocn_arrays = {k: cp.asnumpy(v) for k, v in self.ocean.flat_state().items()}
        return {
            "options": dict(self.options),
            "steps": int(self.steps),
            "couplings": int(self.couplings),
            "acc_s": float(self.acc_s),
            "cum_books": dict(self._cum_books),
            "acc": {k: cp.asnumpy(v) for k, v in self.acc.items()},
            "acc_runoff": None if self.acc_runoff is None else cp.asnumpy(self.acc_runoff),
            "sst_atm": cp.asnumpy(self.sst_atm),
            "runoff_prev": cp.asnumpy(self.runoff_prev),
            "ocean_arrays": ocn_arrays,
        }

    def restore_state(self, saved: dict | None, donors=None) -> None:
        if saved is None:
            return
        if donors is not None:
            raise CoupledOceanRefusal("moving-mesh donor remap is not supported for coupled global ocean checkpoints")
        if self._started:
            self._apply_restore(saved)
        else:
            self._pending_restore = saved

    def _apply_restore(self, saved: dict) -> None:
        import cupy as cp

        if saved.get("options") != self.options:
            raise CoupledOceanRefusal("coupled ocean restart options differ from this run")
        if self.ocean is not None and saved.get("ocean_arrays") is not None:
            self.ocean.restore(saved["ocean_arrays"])
            self._pull_ocean_state()
        if saved.get("acc_runoff") is not None and self.acc_runoff is not None:
            self.acc_runoff[...] = cp.asarray(saved["acc_runoff"])
        self.steps = int(saved["steps"])
        self.couplings = int(saved["couplings"])
        self.ocean.steps = self.couplings
        self.acc_s = float(saved["acc_s"])
        if isinstance(saved.get("cum_books"), dict):
            self._cum_books.update({k: float(v) for k, v in saved["cum_books"].items() if k in self._cum_books})
        for k, v in saved["acc"].items():
            if k in self.acc:
                self.acc[k][...] = cp.asarray(v)
        self.sst_atm[...] = cp.asarray(saved["sst_atm"])
        self.runoff_prev[...] = cp.asarray(saved["runoff_prev"])

    def receipt(self) -> dict:
        return dict(
            mode=MODE, experimental=True, route="mpas-physics",
            slot="oml (dt_pbl, after the surface layer)",
            options=dict(self.options),
            run_options={k: self.run_options.get(k) for k in OPTION_KEYS},
            steps=self.steps, couplings=self.couplings,
            ocean=None if self.ocean is None else self.ocean.identity(),
            exchange=None if self.weights is None else {**self.weights.stats, "atmosphere": "mpas_voronoi"},
            cell_ownership=dict(self.cell_ownership),
            coastline=dict(self.coastline),
            ocean_seconds=self.ocean_seconds, setup_seconds=self.setup_seconds,
            books_last=self.books[-1] if self.books else None,
            cum_books=dict(self._cum_books),
            books_worst={
                "heat_rel": max((b["heat_rel"] for b in self.books), default=None),
                "water_rel": max((b["water_rel"] for b in self.books), default=None),
                "heat_gross_rel": self._cum_books["worst_heat_gross_rel"] if self.couplings else None,
                "water_gross_rel": self._cum_books["worst_water_gross_rel"] if self.couplings else None,
            },
        )


def configure(config, environ=os.environ):
    """The DriverConfig for --ocean-mode coupled on the MPAS physics route."""
    from dataclasses import replace

    if environ.get("WOOF_HEX_OCEAN_MODE") != MODE:
        return config
    if "oml" not in config.selectors:
        raise CoupledOceanRefusal("this MPAS suite table has no ocean-mixed-layer slot for the coupled ocean")
    return replace(config, ocean_coupled=coupled_options(environ))


def register(config, provider):
    """Install MpasCoupledOcean as the OML slot's CUDA callback."""
    from .driver_v842 import Backend

    if config.backends.get("oml") != Backend.HEX_CUDA:
        raise CoupledOceanRefusal(
            "coupled ocean on the MPAS route runs on the GPU in the OML slot; "
            f"this run puts that slot on {config.backends.get('oml')}"
        )
    ocean = MpasCoupledOcean(provider, config.ocean_coupled)
    provider.session.ocean_coupled = ocean
    return ocean


__all__ = ["MpasCoupledOcean", "configure", "extract_mpas_step_fluxes", "register"]

