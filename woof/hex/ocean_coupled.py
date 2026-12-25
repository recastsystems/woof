"""woof hex coupled to the dynamic ocean (experimental, opt-in: ``--ocean-mode coupled``).

The atmosphere is hex on its MPAS mesh; the ocean is gpuwm-global's dynamic ocean
(``arwen_global.ocean_dyn``: the 1440 x 1080 x 75 Murray tripolar grid at the GFSv17 class's
900 s step, or the 1 degree grid), reached through pip install 'gpuwm-hex[ocean]' in an environment of its own (ArWen Global's ocean cannot share an environment with recast-woof). The
exchange between them is the shared one in ``arwen_global.ocean_dyn.exchange`` (conservative
weights between any atmosphere mesh and the ocean grid, made by our own code; the remap on the
card both ways; 3D tangent-vector remapping rotated into Murray tripolar grid coordinates;
conservative land-runoff routing; and gross-flux conservation books).

Supports both physics routes:

* ArWen-physics route (``gfs_v17`` via :meth:`CoupledOcean.step_gfs_v17`, and Noah-MP suites
  such as ``tempo_edmf`` via :meth:`CoupledOcean.step`);
* MPAS native physics route (``woof.hex.mpasphys.ocean_coupled_v842`` in the OML slot, sharing
  the same cell-ownership mask, exchange, vector rotation, gross-flux gate, and books).

With ``--ocean-mode`` anything but ``coupled`` nothing in this module is imported.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

MODE = "coupled"
ENV = "WOOF_HEX_COUPLED_OCEAN"
PREFIX = "coupled_"
#: Window integrals on the atmosphere's cells (J m-2, N m-2 s, kg m-2, s), carried in the
#: surface service's words so step rollbacks and restarts carry every accumulator bit-for-bit.
ACCUMULATORS = (
    "acc_q_sw", "acc_q_ns", "acc_taux", "acc_tauy", "acc_fw", "acc_ice",
    "acc_ice_heat", "acc_ice_water", "acc_heat_gross", "acc_water_gross",
    "acc_f_sw_down", "acc_f_lw_down", "acc_t_air_c", "acc_q_sl_ice",
    "acc_taux_ice", "acc_tauy_ice", "acc_snowfall",
)
SIGMA = 5.670374419e-8
WATER_ALBEDO = 0.08
WATER_EMISSIVITY = 0.98
GFS_WATER_EMISSIVITY_DEFAULT = 0.97
RD = 287.04
CON_RD = 287.05
CON_CP = 1004.6
CON_RV = 461.50
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_HVAP = 2.5000e6
RHO_FW = 1000.0
#: heat the sea spends to melt a kilogram of snow, graupel or hail falling into it (J kg-1)
CON_HFUS = 3.3358e5
KELVIN = 273.15
INSTALL = "pip install 'gpuwm-hex[ocean]' in an environment of its own (ArWen Global's ocean cannot share an environment with recast-woof)"
#: what each option means; the door writes them as one JSON object in ENV
OPTION_KEYS = ("grid", "init", "coupling_seconds", "device", "sst_match", "subcells",
               "cache_dir", "books", "out", "sea_ice", "start_currents")
#: what a run with an ``out`` folder writes there, every this many seconds of model time
FLUX_EVERY_S = 21600.0
STATE_EVERY_S = 86400.0
#: the options a restart must agree on (the files by content, not path; where it runs and where it
#: writes may change between segments)
IDENTITY_KEYS = ("coupling_seconds", "sst_match", "subcells", "sea_ice")
#: the most of the ocean's wet area that may take its forcing from the nearest owned atmosphere cell
#: (where the atmosphere calls all of an ocean cell land). A global mesh feeds well under 1 % this way;
#: a mesh that does not cover the ocean feeds most of it.
MAX_NEAREST_FED_SHARE = 0.05
#: Required GFS v17 physics pool keys for coupled exchange (checked before step 0).
REQUIRED_GFS_V17_POOL_KEYS = (
    "reference_sea_surface_temperature",
    "sea_surface_temperature",
    "surface_skin_temperature_over_water",
    "sea_ice_area_fraction_of_sea_area_fraction",
    "air_temperature_at_surface_adjacent_layer",
    "air_pressure_at_surface_adjacent_layer",
    "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer",
    "x_wind_at_surface_adjacent_layer",
    "y_wind_at_surface_adjacent_layer",
    "kinematic_surface_upward_sensible_heat_flux_over_water",
    "kinematic_surface_upward_latent_heat_flux_over_water",
    "surface_wind_stress_over_water",
    "surface_downwelling_longwave_flux",
    "surface_downwelling_shortwave_flux",
    "surface_net_downwelling_shortwave_flux",
)


def coverage_refusal(stats: dict) -> str | None:
    """Why the atmosphere cannot drive this ocean, or None.

    THE BREAKAGE THIS PREVENTS: on a mesh that covers only part of the globe (a regional or moving
    region), every ocean cell outside it takes the forcing of the nearest edge cell, so the whole
    ocean would be driven by a few boundary columns and the run would look coupled."""
    wet = float(stats.get("wet_area_m2", 0.0))
    fed = float(stats.get("ocean_cells_fed_from_nearest_owned_area_m2", 0.0))
    owned = int(stats.get("owned_cells", 1))
    if owned <= 0:
        return "--ocean-mode coupled: zero atmosphere sea cells overlap wet ocean cells; nothing to couple"
    share = fed / wet if wet > 0.0 else 1.0
    if share > MAX_NEAREST_FED_SHARE:
        return (f"--ocean-mode coupled needs an atmosphere that covers the ocean: {100.0 * share:.1f} % of the "
                f"ocean's wet area lies under no open-sea cell of this mesh (allowed {100.0 * MAX_NEAREST_FED_SHARE:g} %); "
                "a regional mesh cannot drive the global ocean")
    return None


def own_area_m2(area_cell, ocean_radius_m: float) -> np.ndarray:
    """The atmosphere's own cell areas on the ocean's sphere (a global mesh: its areas sum to the sphere)."""
    a = np.asarray(area_cell, dtype=np.float64).ravel()
    return a * (4.0 * math.pi * float(ocean_radius_m) ** 2 / a.sum())


#: the exchanges whose global total is conserved: remapped with the spread (stress and ice cover are not)
SPREAD = ("acc_q_sw", "acc_q_ns", "acc_fw")


def coastline_terms(book: dict, exchange_heat_j: float, exchange_water_kg: float) -> dict:
    """The coastline term of one window. An all-sea hex cell takes its surface fluxes over its whole
    area A_a; the exchange's weights carry only its wet overlap S_a with the ocean. The books are kept
    on hex's own areas (what the atmosphere lost), and the heat and water remaps spread the global
    difference evenly over the wet ocean, so the ocean takes all of it."""
    rel = lambda a, b: (a - b) / max(abs(b), 1.0e-300)
    return {"heat_atm_exchange_area_j": float(exchange_heat_j), "water_atm_exchange_area_kg": float(exchange_water_kg),
            "coastline_heat_rel": rel(float(book["heat_atm_j"]), float(exchange_heat_j)),
            "coastline_water_rel": rel(float(book["water_atm_kg"]), float(exchange_water_kg))}


class CoupledOceanRefusal(ValueError):
    """The coupled ocean was asked for in a configuration it does not run."""


def options(environ=os.environ) -> dict:
    raw = environ.get(ENV)
    if not raw:
        raise CoupledOceanRefusal(
            "--ocean-mode coupled needs the ocean: --coupled-ocean-grid GRID.npz and --coupled-ocean-init INIT.npz "
            "(gpuwm-global ocean build-grid / build-init)")
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) - set(OPTION_KEYS):
        raise CoupledOceanRefusal(f"{ENV} must be an object of {', '.join(OPTION_KEYS)}")
    out = {"coupling_seconds": 900.0, "device": None, "sst_match": False, "subcells": 6, "cache_dir": None,
           "books": None, "out": None, "sea_ice": "held", "start_currents": "none", **value}
    if out["sea_ice"] not in ("held", "mevp"):
        raise CoupledOceanRefusal(f"--coupled-ocean-sea-ice must be 'held' or 'mevp'; got {out['sea_ice']!r}")
    if out["start_currents"] not in ("none", "geostrophic"):
        raise CoupledOceanRefusal(
            f"--coupled-ocean-start-currents must be 'none' or 'geostrophic'; got {out['start_currents']!r}")
    if float(out["coupling_seconds"]) <= 0.0:
        raise CoupledOceanRefusal(f"--coupled-ocean-seconds must be positive; got {out['coupling_seconds']!r}")
    if out["out"] and not out["books"]:
        out["books"] = os.path.join(out["out"], "books.jsonl")
    for key in ("grid", "init"):
        if not out.get(key) or not os.path.isfile(out[key]):
            raise CoupledOceanRefusal(f"--coupled-ocean-{key} {out.get(key)!r} is not a file")
    return out


def _divides(step: float, interval: float) -> bool:
    ratio = float(interval) / float(step)
    return ratio >= 1.0 - 1.0e-9 and abs(ratio - round(ratio)) <= 1.0e-9


def window_steps(window_s: float, radiation_seconds: float | None = None) -> list[float]:
    """Every step that divides the coupling window (and the radiation interval, when named), largest first:
    the whole seconds that do, then, for a window with too few, its exact fractions window / n."""
    window = float(window_s)
    out = [float(s) for s in range(int(math.floor(window)), 0, -1)
           if _divides(float(s), window) and (radiation_seconds is None or _divides(float(s), radiation_seconds))]
    if not out:
        for n in range(1, 4097):
            step = window / n
            if radiation_seconds is None or _divides(step, radiation_seconds):
                out.append(step)
                break
    return out


def nearest_window_steps(dt: float, window_s: float, radiation_seconds: float | None = None) -> list[float]:
    """The steps nearest ``dt`` that divide the window (the largest below it, then the smallest above it)."""
    steps = window_steps(window_s, radiation_seconds)
    below = [s for s in steps if s <= float(dt)]
    above = [s for s in steps if s > float(dt)]
    return ([below[0]] if below else []) + ([above[-1]] if above else [])


def coupled_window_seconds(environ=os.environ) -> float | None:
    """The coupling window of a coupled run (the door's ENV object, 900 s unless named), or None uncoupled."""
    if environ.get("WOOF_HEX_OCEAN_MODE") != MODE:
        return None
    raw = environ.get(ENV)
    value = json.loads(raw) if raw else {}
    return float(value.get("coupling_seconds", 900.0) if isinstance(value, dict) else 900.0)


def step_refusal(dt: float, window_s: float, radiation_seconds: float | None = None, *,
                 flag: str = "--dt") -> str | None:
    """Why a step the caller named cannot run coupled (None when it divides the window)."""
    if _divides(float(dt), float(window_s)):
        return None
    near = nearest_window_steps(float(dt), float(window_s), radiation_seconds)
    return (f"--ocean-mode coupled: the physics step {float(dt):g} s does not divide the coupling window "
            f"{float(window_s):g} s, so the run would build the ocean and stop at its first step; give "
            + " or ".join(f"{flag}={s:g}" for s in near)
            + (f" (steps that divide the {float(window_s):g} s window"
               + (f" and the {float(radiation_seconds):g} s radiation interval" if radiation_seconds else "") + ")")
            + f", or leave {flag} out and the door takes the largest step at or below its own that divides it")


def coupled_step(selection: Mapping[str, Any], window_s: float, *, radiation_seconds: float | None,
                 door: str | None = "woof hex") -> dict[str, Any]:
    """A run's step with the coupled ocean on: a DEFAULT step that does not divide the coupling window takes the
    largest step at or below it that divides the window (and the radiation interval), and says so in one line; a
    step the caller named (``--dt``, a namelist ``config_dt``) that does not divide it is refused here, before
    the ocean is built.

    THE BREAKAGE THIS PREVENTS (0.7.6 fold, 6 Dec 2026): ``woof hex global --row global-120km
    --forecast-arg=--ocean-mode=coupled`` took gfs_v17's 720 s step, built the ocean, and stopped inside its
    first composite step on "the physics step 720 s does not divide the coupling window 900 s".  The step's
    ``source`` is kept, so every cap the door applies after this still reads it as the default it is."""
    out = dict(selection)
    dt = float(out["dt_seconds"])
    window = float(window_s)
    if _divides(dt, window):
        return out
    if out.get("source") in ("explicit", "namelist"):
        raise CoupledOceanRefusal(step_refusal(
            dt, window, radiation_seconds, flag="--dt" if out.get("source") == "explicit" else "config_dt"))
    steps = [s for s in window_steps(window, radiation_seconds) if s <= dt]
    if not steps:
        raise CoupledOceanRefusal(
            f"--ocean-mode coupled: no step at or below {dt:g} s divides the {window:g} s coupling window"
            + (f" and the {float(radiation_seconds):g} s radiation interval" if radiation_seconds else ""))
    pick = steps[0]
    out.update(dt_seconds=pick, coupled_ocean_window={
        "window_seconds": window, "default_step_seconds": dt, "step_seconds": pick,
        "radiation_seconds": None if radiation_seconds is None else float(radiation_seconds),
        "rule": (f"the largest step at or below the {dt:g} s default that divides the {window:g} s coupling window"
                 + (f" and the {float(radiation_seconds):g} s radiation interval" if radiation_seconds else ""))})
    if door is None:
        return out
    print(f"{door}: timestep {pick:g} s, under the {dt:g} s default step: the coupled ocean exchanges every "
          f"{window:g} s and the physics step must divide that window"
          + (f" (and the {float(radiation_seconds):g} s radiation interval)" if radiation_seconds else "")
          + f"; --dt SECONDS that divides {window:g} s runs a step of your choosing", file=sys.stderr, flush=True)
    return out
def balance_start_currents(stepper, run_options: dict) -> dict | None:
    """--coupled-ocean-start-currents geostrophic (experimental): before the ocean's start, give it the surface
    geostrophic current of its start's sea level where the start file carries no currents (woof.hex.ocean_start_currents).
    Off (none, the default): nothing is touched and the start is the file's own."""
    choice = run_options.get("start_currents", "none")
    if choice in (None, "none"):
        return None
    from .ocean_start_currents import apply_to_start

    nj = None
    model = getattr(stepper, "model", None)
    if model is not None and getattr(model, "tripolar", False):
        xp = model.xp

        def nj(a):  # the grid's own north shift (the tripolar fold), on the ocean's card
            with stepper._on():
                out = model.nj(xp.asarray(a))
                return xp.asnumpy(out) if hasattr(xp, "asnumpy") else np.asarray(out)
    got = apply_to_start(stepper, choice, nj=nj)
    _log("coupled ocean start currents: " + ", ".join(
        f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in got.items()))
    return got


def _exchange_module():
    try:
        from woof.globe.ocean_dyn import exchange
    except ImportError as error:
        raise CoupledOceanRefusal(
            f"--ocean-mode coupled steps gpuwm-global's dynamic ocean, which is not installed ({error}); "
            f"install it with: {INSTALL}") from error
    return exchange


def exchange_api_missing(X) -> list:
    """What the coupler calls in gpuwm-global's ocean exchange that ``X`` lacks (an empty list when it has it all).

    THE BREAKAGE THIS PREVENTS: with gpuwm-global 0.5.1 installed (the ocean extra allowed 0.5.0 and up), a coupled
    run stopped at its start on a bare TypeError from coupled_params(sea_ice=) and never said which ocean it needs."""
    import inspect

    missing = []
    if "atm_area_m2" not in inspect.signature(X.Exchange).parameters:
        missing.append("Exchange(atm_area_m2=)")
    if "sea_ice" not in inspect.signature(X.coupled_params).parameters:
        missing.append("coupled_params(sea_ice=)")
    for name in ("to_ocean_vector", "to_atmosphere_vector", "route_runoff"):
        if not hasattr(X.Exchange, name):
            missing.append(f"Exchange.{name}")
    if "heat_gross_j_m2" not in inspect.signature(X.coupling_books).parameters:
        missing.append("coupling_books(heat_gross_j_m2=)")
    return missing


def door_preflight(opts: dict | None = None, *, dt_seconds: float | None = None) -> dict:
    """Validate coupled-ocean prerequisites at the forecast door BEFORE step 0.

    THE BREAKAGE THIS PREVENTS: a coupled run with missing ocean package, mismatched grid/init
    hashes, unsupported coupling interval, or non-dividing physics timestep would otherwise fail
    late or silently run uncoupled.
    """
    import inspect

    cfg = dict(opts) if opts is not None else options()
    X = _exchange_module()
    missing = exchange_api_missing(X)
    if missing:
        raise CoupledOceanRefusal(
            "--ocean-mode coupled needs gpuwm-global 0.5.2 or later (its ocean exchange with the coastline spread, "
            "the sea-ice option, vector rotation onto the ocean grid, runoff routing and gross-flux books); the "
            f"installed gpuwm-global lacks {', '.join(missing)}; install it with: {INSTALL}")
    from woof.globe.ocean_dyn.grid import OceanGrid
    from woof.globe.ocean_dyn.init import OceanInit

    grid = OceanGrid.load(cfg["grid"])
    init = OceanInit(cfg["init"])
    if init.provenance.get("grid_sha256") not in (None, grid.sha256):
        raise CoupledOceanRefusal(
            f"--coupled-ocean-init {cfg['init']} was built on another ocean grid "
            f"({init.provenance.get('grid_sha256')}, not {grid.sha256})"
        )
    window_s = float(cfg["coupling_seconds"])
    sea_ice_opt = "mevp" if cfg.get("sea_ice") == "mevp" else "none"
    try:
        X.coupled_params(grid, window_s, sea_ice=sea_ice_opt)
    except ValueError as err:
        raise CoupledOceanRefusal(f"--ocean-mode coupled: {err}") from err
    if dt_seconds is not None:
        dt = float(dt_seconds)
        if dt <= 0.0:
            raise CoupledOceanRefusal(f"--ocean-mode coupled: physics step {dt:g} s must be positive")
        refusal = step_refusal(dt, window_s)
        if refusal is not None:
            raise CoupledOceanRefusal(refusal)
    return {
        "grid_shape": [int(grid.nz), int(grid.ny), int(grid.nx)],
        "tripolar": bool(getattr(grid, "tripolar", False)),
        "grid_sha256": grid.sha256,
        "init_sha256": init.sha256,
        "coupling_seconds": window_s,
        "sea_ice": cfg.get("sea_ice", "held"),
    }


def _gfs_pool_get(gf: dict, name: str):
    """Fetch a GFS v17 pool field or level-slice view via gfs_v17_bind.get, or None."""
    if name in gf:
        return gf[name]
    try:
        from woof.core import gfs_v17_bind as _B
        return _B.get(gf, name)
    except Exception:
        return None


def validate_gfs_v17_pool(gf: Any) -> None:
    """Ensure the GFS v17 physics pool holds every field required for coupled exchange."""
    if not isinstance(gf, dict):
        raise CoupledOceanRefusal("--ocean-mode coupled (gfs_v17): GFS physics pool is missing")
    missing = [k for k in REQUIRED_GFS_V17_POOL_KEYS if _gfs_pool_get(gf, k) is None]
    if missing:
        raise CoupledOceanRefusal(
            "--ocean-mode coupled (gfs_v17): physics pool is missing required fields: "
            + ", ".join(missing)
        )


def _largest_water_component(water: np.ndarray, cells_on_cell: np.ndarray, n_edges_on_cell: np.ndarray) -> np.ndarray:
    """Return the largest connected component of ``water`` cells on an MPAS mesh (the global ocean).

    Excludes endorheic basins and inland lakes (Great Slave Lake, Lake Balkhash, Caspian Sea, Great Lakes,
    Lake Baikal, Lake Victoria, etc.) whose MPAS ``landmask`` is 0 even when no explicit ``lakemask`` exists.
    """
    water = np.asarray(water, dtype=bool).ravel()
    n = water.size
    if n == 0 or not water.any():
        return water.copy()
    coc = np.asarray(cells_on_cell, dtype=np.int64) - 1
    nec = np.asarray(n_edges_on_cell, dtype=np.int64).ravel()
    if coc.ndim != 2 or coc.shape[0] != n or nec.shape != (n,):
        return water.copy()
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    w_idx = np.flatnonzero(water)
    max_e = coc.shape[1]
    nbrs = coc[w_idx]
    e_ord = np.arange(max_e, dtype=np.int64)[None, :]
    valid = (e_ord < nec[w_idx, None]) & (nbrs >= 0) & (nbrs < n)
    rows = np.repeat(w_idx, max_e)[valid.ravel()]
    cols = nbrs[valid]
    keep = water[cols]
    rows, cols = rows[keep], cols[keep]
    adj = csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    w_labels = labels[w_idx]
    vals, cnts = np.unique(w_labels, return_counts=True)
    main_label = int(vals[int(np.argmax(cnts))])
    return water & (labels == main_label)


def open_ocean_sea_mask(
    landmask: np.ndarray,
    *,
    lakemask: np.ndarray | None = None,
    cells_on_cell: np.ndarray | None = None,
    n_edges_on_cell: np.ndarray | None = None,
    gfs_landfrac: np.ndarray | None = None,
    gfs_lakefrac: np.ndarray | None = None,
    gfs_slmsk: np.ndarray | None = None,
) -> np.ndarray:
    """Atmosphere cells eligible for dynamic-ocean coupling: connected global sea only.

    Excludes land cells, explicit lake masks, GFS land/lake cells, and disconnected inland lakes
    (Great Slave Lake, Lake Balkhash, Caspian Sea, Great Lakes, Lake Victoria, Lake Baikal, etc.)
    so the ocean never writes over lakes or coastal land.
    """
    sea = np.asarray(landmask).ravel() == 0
    if lakemask is not None:
        sea &= np.asarray(lakemask).ravel() <= 0
    if gfs_lakefrac is not None:
        sea &= np.asarray(gfs_lakefrac, dtype=np.float64).ravel() <= 0.0
    if gfs_landfrac is not None:
        sea &= np.asarray(gfs_landfrac, dtype=np.float64).ravel() < 1.0 - 1.0e-6
    if gfs_slmsk is not None:
        sea &= np.asarray(gfs_slmsk, dtype=np.float64).ravel() != 1.0
    if cells_on_cell is not None and n_edges_on_cell is not None:
        sea = _largest_water_component(sea, cells_on_cell, n_edges_on_cell)
    return sea


def cell_ocean_fraction(
    sea_mask: np.ndarray,
    *,
    gfs_landfrac: np.ndarray | None = None,
    gfs_lakefrac: np.ndarray | None = None,
) -> np.ndarray:
    """Ocean fraction in [0, 1] per atmosphere cell: 0 on land/lakes, fractional on mixed coasts, 1 on pure sea."""
    sea = np.asarray(sea_mask, dtype=bool).ravel()
    frac = sea.astype(np.float64)
    if gfs_landfrac is not None:
        lf = np.clip(np.asarray(gfs_landfrac, dtype=np.float64).ravel(), 0.0, 1.0)
        lkf = (np.clip(np.asarray(gfs_lakefrac, dtype=np.float64).ravel(), 0.0, 1.0)
               if gfs_lakefrac is not None else np.zeros_like(lf))
        frac = np.where(sea, np.clip(1.0 - lf - lkf, 0.0, 1.0), 0.0)
    return frac


def start_ice_cells(xice, fice, slmsk, threshold: float):
    """Cells the start calls sea ice: MPAS ``xice`` at or above ``threshold``, or (gfs_v17) the GFS start's ice
    fraction at or above it, or its slmsk not 0 (2 is sea ice, 1 land). Arrays of one module (NumPy or CuPy); any
    may be None.

    THE BREAKAGE THIS PREVENTS (120 km gfs_v17, 1 degree ocean, held ice, 6 Dec 2026): the start publish chose open
    water from the GFS fraction alone, so a cell the init's MPAS xice calls 0.81 ice and the GFS start calls open
    water (56.3 N 163.2 E) had the ocean's SST written over its ice skin in the 0 h frame: 277.03 K coupled against
    257.39 K uncoupled. A cell is open water at the start only when every field present says so."""
    thr = np.float32(threshold)
    ice = None
    for arr, test in ((xice, lambda a: a >= thr), (fice, lambda a: a >= thr), (slmsk, lambda a: a != 0)):
        if arr is None:
            continue
        m = test(arr.reshape(-1))
        ice = m if ice is None else (ice | m)
    if ice is None:
        raise ValueError("start_ice_cells needs at least one of xice, fice, slmsk")
    return ice


def _read_global_initial(service, name: str, dtype=np.float32) -> np.ndarray:
    """Read a whole-mesh initial 1D field directly from ``service.init_path`` in original cell order."""
    n_cells = int(service.reader.n_cells)
    if name in ("latCell", "lonCell"):
        from woof.netcdf_bridge import open_dataset
        with open_dataset(service.init_path) as dataset:
            host = np.asarray(dataset.variables[name][...], dtype=dtype).reshape(-1)
        if host.shape != (n_cells,):
            raise ValueError(f"invalid initial mesh coordinate {name}: {host.shape}, expected ({n_cells},)")
        return host
    rdtype = np.int32 if np.dtype(dtype) == np.int32 else np.float32
    host = np.empty((n_cells,), dtype=rdtype, order="F")
    status = service.reader.read_field(
        os.fsencode(service.init_path), name.encode(),
        4 if rdtype == np.int32 else 5, None,
        1, 0, n_cells, 0, host.ctypes.data, host.size,
    )
    if status:
        raise ValueError(f"Rust surface init {name} decoder failed: {status}")
    return np.asarray(host, dtype=dtype).reshape(-1)


def _read_mesh_sea_topology(service, *, whole_mesh: bool = False) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Read MPAS mesh connectivity (cellsOnCell, nEdgesOnCell) and optional lakemask from init_path."""
    init_path = getattr(service, "init_path", None)
    if not init_path or not os.path.isfile(init_path):
        return None, None, None
    try:
        from woof.netcdf_bridge import open_dataset
        with open_dataset(init_path) as ds:
            v = ds.variables
            coc = np.asarray(v["cellsOnCell"][...], dtype=np.int64) if "cellsOnCell" in v else None
            nec = np.asarray(v["nEdgesOnCell"][...], dtype=np.int64) if "nEdgesOnCell" in v else None
            lake = None
            for k in ("lakemask", "tc_lakemask"):
                if k in v:
                    lake = np.asarray(v[k][...]).reshape(-1)
                    break
        if not whole_mesh and service.order is not None:
            order = service.order
            # a device array on a run, a NumPy array in a host check: no CuPy import for the host case
            order = np.asarray(order.get() if hasattr(order, "get") else order).astype(np.int64)
            inv = np.empty_like(order)
            inv[order] = np.arange(order.size, dtype=np.int64)
            if coc is not None and nec is not None:
                coc_ord = coc[order]
                valid = (coc_ord >= 1) & (coc_ord <= order.size)
                coc = np.where(valid, inv[np.where(valid, coc_ord - 1, 0)] + 1, 0)
                nec = nec[order]
            if lake is not None:
                lake = lake[order]
        return coc, nec, lake
    except Exception:
        return None, None, None


def _read_gfs_surface_masks(service, *, whole_mesh: bool = False) -> dict[str, np.ndarray]:
    """Read GFS v17 land/lake/sea-ice masks from live host pool or companion .gfs_v17.nc init."""
    seam = getattr(getattr(service, "backend", None), "_seam", None)
    if not getattr(seam, "gfs_physics_group", False):
        return {}
    out: dict[str, np.ndarray] = {}
    if not whole_mesh:
        gfs_host = getattr(seam, "_gfs_host", None)
        gf = getattr(gfs_host, "f", None) if gfs_host is not None else None
        if isinstance(gf, dict):
            import cupy as cp
            for dst, key in (("landfrac", "land_area_fraction"),
                             ("lakefrac", "lake_area_fraction"),
                             ("slmsk", "sea_land_ice_mask"),
                             ("fice", "sea_ice_area_fraction_of_sea_area_fraction")):
                if key in gf:
                    out[dst] = cp.asnumpy(gf[key]).reshape(-1)
            if out:
                return out
    init_path = getattr(service, "init_path", None)
    gfs_path = f"{init_path}.gfs_v17.nc" if init_path else None
    if gfs_path and os.path.isfile(gfs_path):
        try:
            from woof.netcdf_bridge import open_dataset
            with open_dataset(gfs_path) as ds:
                v = ds.variables
                for dst, key in (("landfrac", "gfs_landfrac"),
                                 ("lakefrac", "gfs_lakefrac"),
                                 ("slmsk", "gfs_slmsk"),
                                 ("fice", "gfs_fice")):
                    if key in v:
                        arr = np.asarray(v[key][...]).reshape(-1)
                        if not whole_mesh and service.order is not None:
                            import cupy as cp
                            arr = arr[cp.asnumpy(service.order).astype(np.int64)]
                        out[dst] = arr
        except Exception:
            pass
    return out


def _clean_flux(x, xp, limit: float = 1.0e12):
    a = xp.asarray(x, dtype=xp.float64).reshape(-1)
    return xp.where(xp.isfinite(a) & (xp.abs(a) < limit), a, 0.0)


def extract_gfs_v17_step_fluxes(
    gf: dict,
    dt: float,
    rain,
    owned,
    xp,
    *,
    ocean_frac=None,
    threshold: float = 0.02,
    routed_runoff=None,
) -> dict:
    """Compute every atmosphere-to-ocean/ice flux increment over one GFS v17 physics step (SI units, float64).

    Sign conventions (strictly verified by sign-flip mutation tests):
      * ``acc_q_sw``  (J m-2): downward absorbed shortwave into ocean (> 0 warms ocean).
      * ``acc_q_ns``  (J m-2): downward net non-solar heat into ocean:
        ``semis_w * (dlw - sigma * tsfc_w^4) - sh_wat - lh_wat`` (includes reflected LW
        ``(1 - semis_w) * dlw`` matching ``dcyc2t3`` and Noah-MP/MPAS-PWP), less the heat that melts the snow
        falling on open water.
      * ``acc_taux``, ``acc_tauy`` (N m-2 s): geographic (east, north) wind stress ON ocean
        along relative wind ``(u1 - usfco, v1 - vsfco)`` when ocean currents are in ``gf``.
      * ``acc_fw``    (kg m-2): net freshwater INTO ocean ``open_frac * (precip - evap * dt) + routed_runoff``.
      * ``acc_heat_gross`` (J m-2), ``acc_water_gross`` (kg m-2): strictly non-negative gross flux
        integrals used by the conservation gate so diurnal zero-crossings never falsely trigger refusal.
    """
    dt = float(dt)
    owned_b = xp.asarray(owned, dtype=bool).reshape(-1)
    if ocean_frac is None:
        ofrac = owned_b.astype(xp.float64)
    else:
        ofrac = xp.where(owned_b, xp.clip(xp.asarray(ocean_frac, dtype=xp.float64).reshape(-1), 0.0, 1.0), 0.0)

    cover = xp.clip(_clean_flux(_gfs_pool_get(gf, "sea_ice_area_fraction_of_sea_area_fraction"), xp), 0.0, 1.0)
    iced = cover >= float(threshold)
    open_frac = ofrac * xp.where(iced, 1.0 - cover, 1.0)
    ice_frac = ofrac * xp.where(iced, cover, 0.0)

    t1 = xp.maximum(_clean_flux(_gfs_pool_get(gf, "air_temperature_at_surface_adjacent_layer"), xp), 150.0)
    p1 = xp.maximum(_clean_flux(_gfs_pool_get(gf, "air_pressure_at_surface_adjacent_layer"), xp), 1000.0)
    q1 = xp.maximum(_clean_flux(_gfs_pool_get(gf, "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer"), xp), 1.0e-8)
    rho_a = p1 / (CON_RD * t1 * (1.0 + CON_FVIRT * q1))

    u1 = _clean_flux(_gfs_pool_get(gf, "x_wind_at_surface_adjacent_layer"), xp)
    v1 = _clean_flux(_gfs_pool_get(gf, "y_wind_at_surface_adjacent_layer"), xp)
    u_ocn_p = _gfs_pool_get(gf, "x_ocean_current")
    v_ocn_p = _gfs_pool_get(gf, "y_ocean_current")
    if u_ocn_p is not None and v_ocn_p is not None:
        du = u1 - _clean_flux(u_ocn_p, xp)
        dv = v1 - _clean_flux(v_ocn_p, xp)
    else:
        du, dv = u1, v1
    wspd = xp.maximum(xp.sqrt(du * du + dv * dv), 1.0e-6)
    ux = du / wspd
    uy = dv / wspd

    # Open-water sensible heat, evaporation, latent heat, and wind stress
    sh_wat = rho_a * CON_CP * _clean_flux(_gfs_pool_get(gf, "kinematic_surface_upward_sensible_heat_flux_over_water"), xp)
    evap_wat = rho_a * _clean_flux(_gfs_pool_get(gf, "kinematic_surface_upward_latent_heat_flux_over_water"), xp)
    lh_wat = CON_HVAP * evap_wat
    tau_wat = rho_a * xp.maximum(_clean_flux(_gfs_pool_get(gf, "surface_wind_stress_over_water"), xp), 0.0)
    taux_wat = tau_wat * ux
    tauy_wat = tau_wat * uy

    # Radiation over open water: net LW = semis_w * (dlw - sigma * T^4) matching dcyc2t3 adjulw_wat
    tsfc_w = _clean_flux(_gfs_pool_get(gf, "surface_skin_temperature_over_water"), xp)
    tsfc_w = xp.where(tsfc_w > 200.0, xp.clip(tsfc_w, 268.0, 325.0), 273.15)
    semis_p = _gfs_pool_get(gf, "surface_longwave_emissivity_over_water")
    if semis_p is not None:
        semis_raw = _clean_flux(semis_p, xp)
        semis_w = xp.where(semis_raw > 0.5, xp.clip(semis_raw, 0.90, 1.00), GFS_WATER_EMISSIVITY_DEFAULT)
    else:
        semis_w = xp.full_like(tsfc_w, GFS_WATER_EMISSIVITY_DEFAULT)
    dlw = _clean_flux(_gfs_pool_get(gf, "surface_downwelling_longwave_flux"), xp)
    lw_net_wat = semis_w * (dlw - SIGMA * (tsfc_w ** 4))
    q_ns_wat = lw_net_wat - sh_wat - lh_wat

    dsw = xp.maximum(_clean_flux(_gfs_pool_get(gf, "surface_downwelling_shortwave_flux"), xp), 0.0)
    nsw = xp.maximum(_clean_flux(_gfs_pool_get(gf, "surface_net_downwelling_shortwave_flux"), xp), 0.0)
    q_sw_wat = xp.where(iced, dsw * (1.0 - WATER_ALBEDO), nsw)

    # Freshwater: P - E + routed land runoff
    precip = xp.maximum(_clean_flux(rain, xp), 0.0)   # kg m-2 over the step
    runoff_inc = (xp.zeros_like(precip) if routed_runoff is None
                  else xp.where(owned_b, xp.maximum(_clean_flux(routed_runoff, xp), 0.0), 0.0))
    fw_step = open_frac * (precip - evap_wat * dt) + runoff_inc

    # Over-ice fluxes (for mEVP sea ice and over-ice diagnostics)
    sh_ice_p = _gfs_pool_get(gf, "kinematic_surface_upward_sensible_heat_flux_over_ice")
    lh_ice_p = _gfs_pool_get(gf, "kinematic_surface_upward_latent_heat_flux_over_ice")
    sh_ice = rho_a * CON_CP * _clean_flux(sh_ice_p, xp) if sh_ice_p is not None else xp.zeros_like(sh_wat)
    lh_ice = CON_HVAP * rho_a * _clean_flux(lh_ice_p, xp) if lh_ice_p is not None else xp.zeros_like(lh_wat)
    q_sl_ice = sh_ice + lh_ice
    tau_ice_p = _gfs_pool_get(gf, "surface_wind_stress_over_ice")
    tau_ice = rho_a * xp.maximum(_clean_flux(tau_ice_p, xp), 0.0) if tau_ice_p is not None else tau_wat
    taux_ice = tau_ice * ux
    tauy_ice = tau_ice * uy
    sr_raw = _gfs_pool_get(gf, "precipitation_type")
    if sr_raw is None:
        sr_raw = _gfs_pool_get(gf, "flag_for_precipitation_type")
    srflag = xp.clip(_clean_flux(sr_raw, xp), 0.0, 1.0) if sr_raw is not None else xp.zeros_like(precip)
    snowfall_rate = (precip / dt) * srflag
    melt = CON_HFUS * snowfall_rate                  # W m-2 out of the open water the snow falls on
    q_ns_wat = q_ns_wat - melt

    heat_gross = open_frac * (xp.abs(q_sw_wat) + xp.abs(lw_net_wat) + xp.abs(sh_wat) + xp.abs(lh_wat) + melt) * dt
    water_gross = open_frac * (xp.abs(precip) + xp.abs(evap_wat * dt)) + xp.abs(runoff_inc)

    return {
        "acc_q_sw": open_frac * q_sw_wat * dt,
        "acc_q_ns": open_frac * q_ns_wat * dt,
        "acc_taux": open_frac * taux_wat * dt,
        "acc_tauy": open_frac * tauy_wat * dt,
        "acc_fw": fw_step,
        "acc_ice": ofrac * cover * dt,
        "acc_ice_heat": ice_frac * (dsw - q_sl_ice) * dt,
        "acc_ice_water": ice_frac * precip,
        "acc_heat_gross": heat_gross,
        "acc_water_gross": water_gross,
        "acc_f_sw_down": ofrac * dsw * dt,
        "acc_f_lw_down": ofrac * dlw * dt,
        "acc_t_air_c": ofrac * (t1 - KELVIN) * dt,
        "acc_q_sl_ice": ofrac * q_sl_ice * dt,
        "acc_taux_ice": ofrac * taux_ice * dt,
        "acc_tauy_ice": ofrac * tauy_ice * dt,
        "acc_snowfall": ofrac * snowfall_rate * dt,
    }


def extract_noahmp_step_fluxes(
    f: dict,
    atmosphere: dict,
    sst,
    dt: float,
    rain,
    owned,
    xp,
    *,
    ocean_frac=None,
    threshold: float = 0.02,
    seaice_prefix: str = "hex_seaice_",
    routed_runoff=None,
) -> dict:
    """Compute every atmosphere-to-ocean/ice flux increment over one WOOF-ArWen Noah-MP step (SI units, float64)."""
    dt = float(dt)
    flat = lambda x: xp.asarray(x, dtype=xp.float64).reshape(-1)  # noqa: E731
    owned_b = xp.asarray(owned, dtype=bool).reshape(-1)
    if ocean_frac is None:
        ofrac = owned_b.astype(xp.float64)
    else:
        ofrac = xp.where(owned_b, xp.clip(flat(ocean_frac), 0.0, 1.0), 0.0)

    cover = xp.clip(flat(f["xice"]), 0.0, 1.0)
    iced = cover >= float(threshold)
    open_frac = ofrac * xp.where(iced, 1.0 - cover, 1.0)
    ice_frac = ofrac * xp.where(iced, cover, 0.0)

    swdown, glw = xp.maximum(flat(f["swdown"]), 0.0), flat(f["glw"])
    sst_f = flat(sst)
    q_sw = xp.where(iced, swdown * (1.0 - WATER_ALBEDO), swdown * (1.0 - xp.clip(flat(f["albedo"]), 0.0, 1.0)))
    lw_open = flat(f["emiss"]) * (glw - SIGMA * flat(f["tsk"]) ** 4)
    lw_lead = WATER_EMISSIVITY * (glw - SIGMA * sst_f ** 4)
    lw_net = xp.where(iced, lw_lead, lw_open)
    hfx_w = xp.where(iced, flat(f[seaice_prefix + "hfx"]), flat(f["hfx"]))
    lh_w = xp.where(iced, flat(f[seaice_prefix + "lh"]), flat(f["lh"]))
    q_ns = lw_net - hfx_w - lh_w

    ust = xp.where(iced, flat(f[seaice_prefix + "ust"]), flat(f["ust"]))
    evap = xp.where(iced, flat(f[seaice_prefix + "qfx"]), flat(f["qfx"]))
    t1 = xp.maximum(flat(atmosphere["temperature"][0]), 150.0)
    q1 = xp.maximum(flat(atmosphere["qv"][0]), 1.0e-8)
    p1 = xp.maximum(flat(atmosphere["pressure"][0]), 1000.0)
    rho = p1 / (RD * t1 * (1.0 + 0.608 * q1))
    u10, v10 = flat(f["u10"]), flat(f["v10"])
    speed = xp.maximum(xp.sqrt(u10 * u10 + v10 * v10), 1.0e-3)
    tau = rho * ust * ust
    taux = tau * u10 / speed
    tauy = tau * v10 / speed

    precip = xp.maximum(flat(rain), 0.0)
    runoff_inc = (xp.zeros_like(precip) if routed_runoff is None
                  else xp.where(owned_b, xp.maximum(flat(routed_runoff), 0.0), 0.0))
    fw_step = open_frac * (precip - evap * dt) + runoff_inc

    q_sl_ice = flat(f["hfx"]) + flat(f["lh"])
    tau_ice = rho * flat(f["ust"]) ** 2
    frozen = precip * xp.clip(flat(f["sr"]), 0.0, 1.0) if f.get("sr") is not None else xp.zeros_like(precip)
    melt = CON_HFUS * frozen / dt                    # W m-2 out of the open water the snow falls on
    q_ns = q_ns - melt
    heat_gross = open_frac * (xp.abs(q_sw) + xp.abs(lw_net) + xp.abs(hfx_w) + xp.abs(lh_w) + melt) * dt
    water_gross = open_frac * (xp.abs(precip) + xp.abs(evap * dt)) + xp.abs(runoff_inc)

    return {
        "acc_q_sw": open_frac * q_sw * dt,
        "acc_q_ns": open_frac * q_ns * dt,
        "acc_taux": open_frac * taux * dt,
        "acc_tauy": open_frac * tauy * dt,
        "acc_fw": fw_step,
        "acc_ice": ofrac * cover * dt,
        "acc_ice_heat": ice_frac * (swdown - q_sl_ice) * dt,
        "acc_ice_water": ice_frac * precip,
        "acc_heat_gross": heat_gross,
        "acc_water_gross": water_gross,
        "acc_f_sw_down": ofrac * swdown * dt,
        "acc_f_lw_down": ofrac * glw * dt,
        "acc_t_air_c": ofrac * (t1 - KELVIN) * dt,
        "acc_q_sl_ice": ofrac * q_sl_ice * dt,
        "acc_taux_ice": ofrac * tau_ice * u10 / speed * dt,
        "acc_tauy_ice": ofrac * tau_ice * v10 / speed * dt,
        "acc_snowfall": ofrac * frozen,
    }


def assert_books_close(book: dict, tol: float, *, time_s: float) -> None:
    """Enforce conservation on the gross-flux scale (immune to diurnal zero-crossing, catches any leak)."""
    for key, gross_key in (("heat_rel", "heat_gross_rel"), ("water_rel", "water_gross_rel")):
        val = float(book.get(gross_key, book[key]))
        if not (math.isfinite(val) and val <= tol):
            raise FloatingPointError(
                f"coupled ocean books did not close: {gross_key} = {val:.3e} "
                f"({key} = {float(book[key]):.3e}, allowed {tol:g}) in the window ending at {time_s:.0f} s"
            )
    if "ocean_surface_vs_atm_gross_rel" in book:
        sval = float(book["ocean_surface_vs_atm_gross_rel"])
        if not (math.isfinite(sval) and sval <= tol):
            raise FloatingPointError(
                f"coupled ocean surface heat book did not close: ocean_surface_vs_atm_gross_rel = {sval:.3e} "
                f"(allowed {tol:g}) in the window ending at {time_s:.0f} s"
            )


def _raw_runoff_increment_gfs(service, gf, dt: float, cp):
    # Both: the water that drains at the bottom of the soil reaches the sea too (0.7.14 returned the first and dropped it).
    fluxes = [cp.maximum(_clean_flux(gf[key], cp), 0.0) for key in ("surface_runoff_flux", "subsurface_runoff_flux")
              if key in gf]
    if fluxes:
        return sum(fluxes) * float(dt)
    if "lwe_thickness_of_surface_runoff_amount" in gf:
        cur = cp.maximum(_clean_flux(gf["lwe_thickness_of_surface_runoff_amount"], cp), 0.0) * RHO_FW
        prev = service.owned[PREFIX + "runoff_prev"]
        inc = cp.maximum(cur - prev, 0.0)
        prev[...] = cur
        return inc
    return None


def runoff_above_highest(total, highest, cp):
    """What the land's runoff total gives the sea in this step; ``highest`` is moved in place.

    RUC's drainage total also falls, where its soil draws water up, so the sea gets what passes the highest total so far:
    water that went up and down again is not sent twice."""
    inc = cp.maximum(total - highest, 0.0)
    highest[...] = cp.maximum(total, highest)
    return inc


def _raw_runoff_increment_noahmp(service, f, cp):
    if "sfcrunoff" not in f:
        return None
    cur = cp.maximum(_clean_flux(f["sfcrunoff"], cp), 0.0)
    if "udrunoff" in f:
        cur = cur + cp.maximum(_clean_flux(f["udrunoff"], cp), 0.0)
    return runoff_above_highest(cur, service.owned[PREFIX + "runoff_prev"], cp)


#: The mEVP ice surface temperature (K) the atmosphere's sea ice reads (woof.hex.arwen_seaice, ``ocean.array("ice_temp")``),
#: kept where the coupled ocean owns its ice. THE BREAKAGE THIS PREVENTS (woof hex 0.7.7, ``--ocean-mode coupled
#: --coupled-ocean-sea-ice mevp``): the reader asked for ``coupled_ice_temp`` and the coupled ocean registered no such
#: field, so the run stopped with KeyError 'coupled_ice_temp' at its first surface-layer call. Registered only with mEVP
#: ice, so a restart of any other coupled run keeps its inventory.
ICE_TEMP_KEY = PREFIX + "ice_temp"
#: Sea water's freezing point, the ice temperature a cell holds until the ice model first reports one.
ICE_TEMP_START_K = 271.35


def register_ice_temp(service) -> None:
    """Give the surface service the coupled ice temperature (float64, one value a cell), starting at the freezing point."""

    service.owned[ICE_TEMP_KEY] = np.full_like(service.owned["sst"].reshape(-1), ICE_TEMP_START_K, dtype=np.float64)


def publish_ice_temp(service, ice_atm) -> None:
    """Copy the ice model's surface temperature into the registered field, held to 210-273.15 K as the GFS write-back is."""

    if ice_atm is None or service is None or ICE_TEMP_KEY not in getattr(service, "owned", {}):
        return
    service.owned[ICE_TEMP_KEY][...] = np.clip(ice_atm["ice_tsfc_k"], 210.0, 273.15)


class _IceAtmosphereState:
    """The ice state the atmosphere reads after each coupling (``_ice_atm``); setting it also publishes the ice
    temperature into the surface service, on every path that sets it (start, update, restart, every rank)."""

    @property
    def _ice_atm(self):
        return self.__dict__.get("_ice_atm_now")

    @_ice_atm.setter
    def _ice_atm(self, value):
        self.__dict__["_ice_atm_now"] = value
        publish_ice_temp(self.__dict__.get("service"), value)


class CoupledOcean(_IceAtmosphereState):
    """The dynamic ocean on the ArWen-route surface service (``service.ocean``).

    On a single-rank run, rank 0 owns the whole mesh directly. On a multi-rank same-host run,
    rank 0 holds this single global ``CoupledOcean`` instance and peers hold ``CoupledOceanRankPeer``;
    every coupling window the coordinator gathers each rank's 2D owned flux accumulators, steps the
    ocean once on rank 0 (or ``--coupled-ocean-device``), and scatters updated surface state back.
    """

    def __init__(self, service, options_=None, *, restoring=False, multi_rank=None):
        import cupy as cp

        self.service = service
        self.run_options = dict(options_ or options())
        X = _exchange_module()
        self.X = X
        self.n = service.n
        self.steps = 0
        self.couplings = 0
        self.acc_s = 0.0
        self.window_s = float(self.run_options["coupling_seconds"])
        self.sea_ice_opt = str(self.run_options.get("sea_ice", "held"))
        self.owns_ice = self.sea_ice_opt == "mevp"
        self._multi_rank = multi_rank is not None
        self._couple_due = False
        self._global_n = int(service.reader.n_cells)
        self._n_ranks = 1
        self._orig_local_by_rank = None
        self._orig_owned_by_rank = None
        self._global_owned = None
        self._global_ocean_frac = None
        self._global_sst_atm = None
        self._global_u_ocn_atm = None
        self._global_v_ocn_atm = None
        self._global_ice_atm = None
        self._gfs_fice_init_global = None
        self._gfs_slmsk_init_global = None
        self._gfs_fice_init = None
        self._gfs_slmsk_init = None
        seam = service.backend._seam
        driver = seam._driver
        is_gfs = bool(getattr(seam, "gfs_physics_group", False))
        self.route_label = "gfs_v17" if is_gfs else "arwen-noahmp"
        if not is_gfs:
            if service.noahmp is None:
                raise CoupledOceanRefusal("--ocean-mode coupled runs with Noah-MP's sea-ice hook (the WOOF-ArWen-physics "
                                          "route with sf_noahmp, e.g. --physics-suite tempo_edmf) or gfs_v17")
            if not getattr(type(driver), "hex_seaice_hook", False):
                raise CoupledOceanRefusal("--ocean-mode coupled needs the hex Noah-MP sea-ice hook on this physics route; "
                                          "without it the ocean would never be stepped")
        else:
            gfs_host = getattr(seam, "_gfs_host", None)
            if gfs_host is not None and getattr(gfs_host, "f", None) is not None:
                validate_gfs_v17_pool(gfs_host.f)
        if not self._multi_rank:
            if service.order is not None and service.n != service.reader.n_cells:
                raise CoupledOceanRefusal("--ocean-mode coupled runs the whole mesh on one rank (one card for the "
                                          f"atmosphere); this rank holds {service.n} of {service.reader.n_cells} cells")
        else:
            mr_rank, mr_layouts, mr_global_order = multi_rank
            if int(mr_rank) != 0:
                raise CoupledOceanRefusal(f"--ocean-mode coupled multi-rank owner must be rank 0, got {mr_rank}")
            self._n_ranks = len(mr_layouts)
            g_ord = None if mr_global_order is None else np.asarray(mr_global_order, dtype=np.int64)
            orig_local_by_rank = []
            orig_owned_by_rank = []
            for ly in mr_layouts:
                ids = np.asarray(ly.cell_l2g, dtype=np.int64)
                loc = ids if g_ord is None else g_ord[ids]
                orig_local_by_rank.append(loc)
                orig_owned_by_rank.append(loc[: int(ly.n_owned_cells)])
            if sum(int(a.size) for a in orig_owned_by_rank) != self._global_n:
                raise CoupledOceanRefusal(
                    f"--ocean-mode coupled multi-rank partition owns {sum(int(a.size) for a in orig_owned_by_rank)} "
                    f"cells, expected {self._global_n}"
                )
            if int(orig_local_by_rank[0].size) != int(self.n):
                raise CoupledOceanRefusal(
                    f"--ocean-mode coupled multi-rank requires a global mesh without regional garbage columns "
                    f"(rank 0 local {self.n} != layout {orig_local_by_rank[0].size})"
                )
            self._orig_local_by_rank = orig_local_by_rank
            self._orig_owned_by_rank = orig_owned_by_rank
        f = driver.fields
        self.threshold = float(service.threshold)
        dev = None if self.run_options["device"] is None else int(self.run_options["device"])
        self.atm_device = int(cp.cuda.Device().id)
        self.ocean_device = self.atm_device if dev is None else dev
        t0 = time.perf_counter()
        ocean_sea_ice = "mevp" if self.sea_ice_opt == "mevp" else "none"
        try:
            self.ocean = X.OceanStepper(self.run_options["grid"], self.run_options["init"], dt_s=self.window_s, xp=cp,
                                        device=self.ocean_device, sea_ice=ocean_sea_ice)
        except ValueError as err:
            raise CoupledOceanRefusal(f"--ocean-mode coupled: {err}") from err
        self.grid = self.ocean.grid
        self.options = {**{k: self.run_options.get(k) for k in IDENTITY_KEYS},
                        "grid_sha256": self.grid.sha256, "init_sha256": self.ocean.init.sha256}
        if self._multi_rank:
            lat = _read_global_initial(service, "latCell", dtype=np.float64)
            lon = _read_global_initial(service, "lonCell", dtype=np.float64)
            landmask_host = _read_global_initial(service, "landmask", dtype=np.int32).reshape(-1)
            coc_host, nec_host, lakemask_host = _read_mesh_sea_topology(service, whole_mesh=True)
            gfs_masks = _read_gfs_surface_masks(service, whole_mesh=True)
            loc0 = self._orig_local_by_rank[0]
            self._gfs_fice_init_global = cp.asarray(gfs_masks["fice"], dtype=cp.float32) if "fice" in gfs_masks else None
            self._gfs_slmsk_init_global = cp.asarray(gfs_masks["slmsk"], dtype=cp.float32) if "slmsk" in gfs_masks else None
            self._gfs_fice_init = cp.asarray(gfs_masks["fice"][loc0], dtype=cp.float32) if "fice" in gfs_masks else None
            self._gfs_slmsk_init = cp.asarray(gfs_masks["slmsk"][loc0], dtype=cp.float32) if "slmsk" in gfs_masks else None
            area_cell_host = _read_global_initial(service, "areaCell", dtype=np.float64)
        else:
            lat = cp.asnumpy(service._read_initial("latCell", dtype=np.float64)).astype(np.float64)
            lon = cp.asnumpy(service._read_initial("lonCell", dtype=np.float64)).astype(np.float64)
            landmask_host = cp.asnumpy(service.owned["landmask"].reshape(-1))
            lakemask_host = cp.asnumpy(f["lakemask"].reshape(-1)) if "lakemask" in f else None
            coc_host, nec_host, init_lake_host = _read_mesh_sea_topology(service)
            if init_lake_host is not None:
                lakemask_host = init_lake_host if lakemask_host is None else np.maximum(lakemask_host, init_lake_host)
            gfs_masks = _read_gfs_surface_masks(service)
            self._gfs_fice_init = cp.asarray(gfs_masks["fice"], dtype=cp.float32) if "fice" in gfs_masks else None
            self._gfs_slmsk_init = cp.asarray(gfs_masks["slmsk"], dtype=cp.float32) if "slmsk" in gfs_masks else None
            area_cell_host = cp.asnumpy(service._read_initial("areaCell"))
        if np.abs(lat).max() <= math.pi / 2 + 1e-6:
            lat, lon = np.degrees(lat), np.degrees(lon)
        raw_water = (landmask_host == 0)
        sea = open_ocean_sea_mask(
            landmask_host,
            lakemask=lakemask_host,
            cells_on_cell=coc_host,
            n_edges_on_cell=nec_host,
            gfs_landfrac=gfs_masks.get("landfrac"),
            gfs_lakefrac=gfs_masks.get("lakefrac"),
            gfs_slmsk=gfs_masks.get("slmsk"),
        )
        ofrac_host = cell_ocean_fraction(
            sea,
            gfs_landfrac=gfs_masks.get("landfrac"),
            gfs_lakefrac=gfs_masks.get("lakefrac"),
        )
        gen = X.unit_xyz(lat, lon)
        cache = self.run_options.get("cache_dir") or os.path.join(
            os.path.dirname(os.path.abspath(self.run_options["grid"])), "exchange-cache")
        try:
            self.weights = X.build_weights(self.grid, gen, sea, kind="mpas_voronoi",
                                           ns=int(self.run_options["subcells"]), cache_dir=cache, log=_log)
        except ValueError as err:
            raise CoupledOceanRefusal(f"--ocean-mode coupled: {err}") from err
        refusal = coverage_refusal(self.weights.stats)
        if refusal:
            raise CoupledOceanRefusal(refusal)
        from woof.globe.ocean_dyn.grid import RADIUS
        own_area = own_area_m2(area_cell_host, RADIUS)
        owned_host = np.asarray(self.weights.owned, dtype=bool)
        atm_sea_n = int(sea.sum())
        owned_n = int(owned_host.sum())
        unmapped_sea_n = int((sea & ~owned_host).sum())
        excluded_lakes_n = int((raw_water & ~sea).sum())
        self.cell_ownership = {
            "total_cells": int(self._global_n if self._multi_rank else self.n),
            "land_cells": int((~raw_water).sum()),
            "atm_water_cells": int(raw_water.sum()),
            "excluded_lake_cells": excluded_lakes_n,
            "atm_sea_cells": atm_sea_n,
            "owned_cells": owned_n,
            "unmapped_atm_sea_cells": unmapped_sea_n,
            "unmapped_atm_sea_fraction": float(unmapped_sea_n / max(atm_sea_n, 1)),
            "fractional_sea_cells": int(((ofrac_host > 0.0) & (ofrac_host < 1.0) & owned_host).sum()),
        }
        self.coastline = {"owned_own_area_m2": float(own_area[owned_host].sum()),
                          "exchange_area_m2": float(np.asarray(self.weights.s_area).sum())}
        self.coastline["own_over_exchange"] = self.coastline["owned_own_area_m2"] / self.coastline["exchange_area_m2"]
        import inspect
        ex_params = inspect.signature(X.Exchange).parameters
        if "atm_area_m2" not in ex_params:
            raise CoupledOceanRefusal("--ocean-mode coupled needs gpuwm-global's ocean exchange with the coastline "
                                      f"spread (Exchange(atm_area_m2=)); install it with: {INSTALL}")
        ex_kw = {"atm_area_m2": own_area}
        if "grid" in ex_params:
            ex_kw.update(grid=self.grid, atm_lat_deg=lat, atm_lon_deg=lon)
        with cp.cuda.Device(self.atm_device):
            self.ex_atm = X.Exchange(self.weights, cp, **ex_kw)
        if self.ocean_device != self.atm_device:
            with cp.cuda.Device(self.ocean_device):
                self.ex_ocn = X.Exchange(self.weights, cp, **ex_kw)
        else:
            self.ex_ocn = self.ex_atm
        self._global_owned = owned_host
        self._global_ocean_frac = np.where(owned_host, ofrac_host, 0.0).astype(np.float64)
        if self._multi_rank:
            loc0 = self._orig_local_by_rank[0]
            self.owned = cp.asarray(self._global_owned[loc0])
            self.ocean_frac = cp.asarray(self._global_ocean_frac[loc0], dtype=cp.float64)
        else:
            self.owned = cp.asarray(self.weights.owned)
            self.ocean_frac = cp.asarray(self._global_ocean_frac, dtype=cp.float64)
        self.setup_seconds = time.perf_counter() - t0
        for name in ACCUMULATORS:
            service.owned[PREFIX + name] = cp.zeros(self.n, dtype=cp.float64)
        if self._multi_rank:
            service.owned[PREFIX + "acc_runoff"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "acc_seconds"] = cp.zeros(1, dtype=cp.float64)
        service.owned[PREFIX + "sst_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "u_ocn_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "v_ocn_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "runoff_prev"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "initial_sst"] = service.owned["sst"].astype(cp.float32).copy()
        if self.owns_ice:
            register_ice_temp(service)
        self.books: list[dict] = []
        self._cum_books = {
            "heat_atm_j": 0.0, "heat_ocean_j": 0.0, "heat_gross_j": 0.0,
            "water_atm_kg": 0.0, "water_ocean_kg": 0.0, "water_gross_kg": 0.0,
            "worst_heat_gross_rel": 0.0, "worst_water_gross_rel": 0.0,
        }
        self._final_books_logged = False
        self.ocean_seconds = 0.0
        self.stepped_in_transaction = False
        self.sst_match = None
        self._gfs_started = bool(restoring)
        self._log_startup_banner()
        if not restoring:
            self._start_ocean()
            self._state_from_ocean()
            self.publish(convert=False)
            self._write_out(0.0, {})

    def _log_startup_banner(self) -> None:
        co = self.cell_ownership
        kind = "tripolar" if getattr(self.grid, "tripolar", False) else "regular"
        cells_label = f"{self._global_n} cells, {self._n_ranks} ranks" if self._multi_rank else f"{self.n} cells"
        _log(
            f"coupled ocean active: hex ({self.route_label}, {cells_label}) <-> "
            f"arwen_global.ocean_dyn ({self.grid.ny} x {self.grid.nx} x {self.grid.nz} {kind}, "
            f"sea_ice={self.sea_ice_opt}) every {self.window_s:g} s "
            f"[atm gpu={self.atm_device}, ocean gpu={self.ocean_device}]; "
            f"ownership: {co['owned_cells']}/{co['atm_sea_cells']} hex sea cells coupled, "
            f"{co['unmapped_atm_sea_cells']} unmapped hex sea cells kept uncoupled, "
            f"{co['excluded_lake_cells']} inland lake cells excluded, "
            f"{co['land_cells']} land cells untouched; setup {self.setup_seconds:.1f} s"
        )
        _log(sst_owner_line(self.window_s, co["owned_cells"]))

    # -- the ocean's start --------------------------------------------------------------
    def _start_ocean(self):
        import cupy as cp

        delta = None
        if self.run_options.get("sst_match", False):
            s = self.service
            if self._multi_rank:
                xice_g = cp.asarray(_read_global_initial(s, "xice", dtype=np.float32))
                sst = cp.asarray(_read_global_initial(s, "sst", dtype=np.float32), dtype=cp.float64)
                owned_g = cp.asarray(self._global_owned)
                fice_g, slmsk_g = self._gfs_fice_init_global, self._gfs_slmsk_init_global
            else:
                f = s.backend._seam._driver.fields
                xice_g = f["xice"].reshape(-1)
                sst = s.owned["sst"].reshape(-1).astype(cp.float64)
                owned_g = self.owned
                fice_g, slmsk_g = self._gfs_fice_init, self._gfs_slmsk_init
            # the cells either start calls ice (MPAS xice; under gfs_v17 also the GFS fraction and slmsk), as the
            # start publish uses: no ice cell's analysis SST enters the open-water match
            ice = start_ice_cells(xice_g, fice_g, slmsk_g, self.threshold)
            open_owned = owned_g & ~ice
            num = self.ex_atm.to_ocean(cp.where(open_owned, sst - 273.15, 0.0))
            den = self.ex_atm.to_ocean(cp.where(open_owned, 1.0, 0.0))
            theta0 = np.asarray(self.ocean.init.arrays["theta"][0], dtype=np.float64)
            num, den = cp.asnumpy(num), cp.asnumpy(den)
            ok = np.asarray(self.grid.wet) & (den > 0.5)
            delta = np.where(ok, num / np.where(ok, den, 1.0) - theta0, 0.0)
            area = np.broadcast_to(np.asarray(self.grid.area), ok.shape)
            self.sst_match = {"cells": int(ok.sum()),
                              "mean_k": float((delta * area * ok).sum() / max((area * ok).sum(), 1.0)),
                              "rms_k": float(np.sqrt((delta ** 2 * area * ok).sum() / max((area * ok).sum(), 1.0)))}
        ice_kw = {}
        if self.sea_ice_opt == "mevp":
            if self._multi_rank:
                fice = (self._gfs_fice_init_global if self._gfs_fice_init_global is not None
                        else cp.asarray(_read_global_initial(self.service, "xice", dtype=np.float32)))
            else:
                f = self.service.backend._seam._driver.fields
                fice = self._gfs_fice_init if self._gfs_fice_init is not None else f["xice"].reshape(-1)
            ice_o = cp.asnumpy(self.ex_atm.to_ocean(cp.clip(fice.astype(cp.float64), 0.0, 1.0), spread=False))
            ice_kw["ice_conc"] = ice_o
        self.start_currents = balance_start_currents(self.ocean, self.run_options)
        self.ocean.start(theta_delta_top=delta, **ice_kw)

    def _runoff_increment_gfs(self, gf, dt: float):
        import cupy as cp

        inc = _raw_runoff_increment_gfs(self.service, gf, dt, cp)
        if inc is None:
            return None
        if self._multi_rank:
            self.service.owned[PREFIX + "acc_runoff"] += inc
            return None
        return self.ex_atm.route_runoff(inc)

    def _runoff_increment_noahmp(self, f):
        import cupy as cp

        inc = _raw_runoff_increment_noahmp(self.service, f, cp)
        if inc is None:
            return None
        if self._multi_rank:
            self.service.owned[PREFIX + "acc_runoff"] += inc
            return None
        return self.ex_atm.route_runoff(inc)

    # -- every physics step -----------------------------------------------------------------
    def step(self, driver, atmosphere, dt, rain):
        """One physics step on the WOOF-ArWen Noah-MP route: sea-ice energy balance, then window sums."""
        import cupy as cp
        from .arwen_seaice import _PREFIX, _energy_balance

        dt = float(dt)
        self._check_window(dt)
        _energy_balance(driver, atmosphere, None, rain)
        s = self.service
        f = driver.fields
        routed_runoff = self._runoff_increment_noahmp(f)
        acc = extract_noahmp_step_fluxes(
            f, atmosphere, s.owned["sstsk"], dt, rain, self.owned, cp,
            ocean_frac=self.ocean_frac, threshold=self.threshold,
            seaice_prefix=_PREFIX, routed_runoff=routed_runoff,
        )
        self._accumulate(acc, dt)

    def step_gfs_v17(self, seam, dt, rain):
        """One physics step of the gfs_v17 suite."""
        import cupy as cp

        dt = float(dt)
        self._check_window(dt)
        s = self.service
        gf = seam._gfs_host.f
        if not getattr(self, "_gfs_pool_validated", False):
            validate_gfs_v17_pool(gf)
            self._gfs_pool_validated = True
        if self.steps == 0 and not getattr(self, "_gfs_started", False):
            self._publish_gfs_v17(gf, s.owned[PREFIX + "sst_atm"])
            self._gfs_started = True
        routed_runoff = self._runoff_increment_gfs(gf, dt)
        acc = extract_gfs_v17_step_fluxes(
            gf, dt, rain, self.owned, cp,
            ocean_frac=self.ocean_frac, threshold=self.threshold,
            routed_runoff=routed_runoff,
        )
        self._accumulate(acc, dt)

    def _check_window(self, dt: float) -> None:
        if self.steps == 0:
            ratio = self.window_s / dt
            if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
                raise CoupledOceanRefusal(f"--ocean-mode coupled: the physics step {dt:g} s does not divide the "
                                          f"coupling window {self.window_s:g} s")

    def _accumulate(self, acc: dict, dt: float) -> None:
        s = self.service
        for name in ACCUMULATORS:
            if name in acc:
                s.owned[PREFIX + name] += acc[name]
        s.owned[PREFIX + "acc_seconds"] += dt
        self.steps += 1
        self.acc_s += dt
        if self.acc_s >= self.window_s - 1.0e-6:
            if self._multi_rank:
                self._couple_due = True
            else:
                self._couple(self.acc_s)

    def resync(self):
        """After the service's words were restored (a restart or a rolled-back step)."""
        self.acc_s = float(self.service.owned[PREFIX + "acc_seconds"].get()[0])
        self._couple_due = False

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

    def _state_from_ocean(self):
        """Pull ocean top-level temperature, surface currents, and (if mevp) sea-ice fields to atmosphere cells."""
        import cupy as cp

        with self.ocean._on():
            top_k = self.ocean.top_c() + 273.15
        top_k_atm = self._from_ocean_card(top_k)
        sst_global = self.ex_atm.to_atmosphere(top_k_atm)

        u_global = v_global = None
        if getattr(self.ex_atm, "_vec_ready", False) and hasattr(self.ocean, "surface_currents_grid"):
            u_g, v_g = self.ocean.surface_currents_grid()
            u_g_a, v_g_a = self._from_ocean_card(u_g), self._from_ocean_card(v_g)
            u_global, v_global = self.ex_atm.to_atmosphere_vector(u_g_a, v_g_a, from_grid=True)

        ice_global = None
        if self.sea_ice_opt == "mevp" and hasattr(self.ocean, "sea_ice_fields"):
            ice_o = self.ocean.sea_ice_fields()
            if ice_o is not None:
                ice_global = {
                    k: self.ex_atm.to_atmosphere(self._from_ocean_card(v))
                    for k, v in ice_o.items()
                }

        if not self._multi_rank:
            self.service.owned[PREFIX + "sst_atm"][...] = sst_global
            if u_global is not None and v_global is not None:
                self.service.owned[PREFIX + "u_ocn_atm"][...] = u_global
                self.service.owned[PREFIX + "v_ocn_atm"][...] = v_global
            self._ice_atm = ice_global
            return

        self._global_sst_atm = cp.asnumpy(sst_global)
        self._global_u_ocn_atm = (cp.asnumpy(u_global) if u_global is not None
                                  else np.zeros(self._global_n, dtype=np.float64))
        self._global_v_ocn_atm = (cp.asnumpy(v_global) if v_global is not None
                                  else np.zeros(self._global_n, dtype=np.float64))
        self._global_ice_atm = (None if ice_global is None
                                else {k: cp.asnumpy(v) for k, v in ice_global.items()})
        loc0 = self._orig_local_by_rank[0]
        self.service.owned[PREFIX + "sst_atm"][...] = cp.asarray(self._global_sst_atm[loc0])
        self.service.owned[PREFIX + "u_ocn_atm"][...] = cp.asarray(self._global_u_ocn_atm[loc0])
        self.service.owned[PREFIX + "v_ocn_atm"][...] = cp.asarray(self._global_v_ocn_atm[loc0])
        self._ice_atm = (None if self._global_ice_atm is None
                         else {k: cp.asarray(v[loc0]) for k, v in self._global_ice_atm.items()})

    def _active_acc_keys(self) -> tuple[str, ...]:
        return ACCUMULATORS if self.sea_ice_opt == "mevp" else ACCUMULATORS[:10]

    def peer_initial_payloads(self, *, restoring: bool = False) -> list[dict]:
        """Rank 0: sliced ownership masks and initial ocean state for peer ranks 1..N-1."""
        if not self._multi_rank:
            return []
        payloads = []
        for r in range(1, self._n_ranks):
            loc_r = self._orig_local_by_rank[r]
            payloads.append({
                "owned": np.ascontiguousarray(self._global_owned[loc_r]),
                "ocean_frac": np.ascontiguousarray(self._global_ocean_frac[loc_r]),
                "sst_atm": (None if restoring else np.ascontiguousarray(self._global_sst_atm[loc_r])),
                "u_ocn_atm": (None if restoring else np.ascontiguousarray(self._global_u_ocn_atm[loc_r])),
                "v_ocn_atm": (None if restoring else np.ascontiguousarray(self._global_v_ocn_atm[loc_r])),
                "ice_atm": (None if self._global_ice_atm is None else
                            {k: np.ascontiguousarray(v[loc_r]) for k, v in self._global_ice_atm.items()}),
                "restoring": bool(restoring),
            })
        return payloads

    def couple_rank_group(self, peer_pending: list[dict]) -> list[dict]:
        """Rank 0: gather all ranks' owned flux accumulators, step ocean once, return sliced peer updates."""
        import cupy as cp

        s = self.service
        keys = self._active_acc_keys()
        acc_s = float(self.acc_s)
        n_global = self._global_n
        global_host = {k: np.zeros(n_global, dtype=np.float64) for k in keys}
        global_runoff = np.zeros(n_global, dtype=np.float64)

        idx0 = self._orig_owned_by_rank[0]
        n0 = int(idx0.size)
        for k in keys:
            global_host[k][idx0] = cp.asnumpy(s.owned[PREFIX + k][:n0])
        global_runoff[idx0] = cp.asnumpy(s.owned[PREFIX + "acc_runoff"][:n0])

        for r, item in enumerate(peer_pending, start=1):
            if item is None:
                raise CoupledOceanRefusal(f"coupled ocean multi-rank: rank {r} returned no accumulators")
            if abs(float(item["acc_s"]) - acc_s) > 1.0e-6:
                raise CoupledOceanRefusal(
                    f"coupled ocean multi-rank: rank {r} accumulated {item['acc_s']} s vs rank 0 {acc_s} s"
                )
            idx_r = self._orig_owned_by_rank[r]
            arrays_r = item["arrays"]
            for k in keys:
                global_host[k][idx_r] = arrays_r[k]
            global_runoff[idx_r] = item["acc_runoff"]

        global_gpu = {k: cp.asarray(v) for k, v in global_host.items()}
        if np.any(global_runoff > 0.0):
            routed = self.ex_atm.route_runoff(cp.asarray(global_runoff))
            routed = cp.where(cp.asarray(self._global_owned), cp.maximum(routed, 0.0), 0.0)
            global_gpu["acc_fw"] = global_gpu["acc_fw"] + routed
            global_gpu["acc_water_gross"] = global_gpu["acc_water_gross"] + routed

        self._couple_global(global_gpu, acc_s)
        s.owned[PREFIX + "acc_runoff"][...] = 0.0
        self._couple_due = False

        updates = []
        for r in range(1, self._n_ranks):
            loc_r = self._orig_local_by_rank[r]
            updates.append({
                "sst_atm": np.ascontiguousarray(self._global_sst_atm[loc_r]),
                "u_ocn_atm": np.ascontiguousarray(self._global_u_ocn_atm[loc_r]),
                "v_ocn_atm": np.ascontiguousarray(self._global_v_ocn_atm[loc_r]),
                "ice_atm": (None if self._global_ice_atm is None else
                            {k: np.ascontiguousarray(v[loc_r]) for k, v in self._global_ice_atm.items()}),
            })
        return updates

    # -- one coupling window -------------------------------------------------------------------
    def _couple(self, acc_s: float):
        s = self.service
        global_gpu = {k: s.owned[PREFIX + k] for k in self._active_acc_keys()}
        self._couple_global(global_gpu, acc_s)

    def _couple_global(self, acc_map: dict, acc_s: float):
        import cupy as cp

        t0 = time.perf_counter()
        s = self.service
        X = self.X
        if abs(acc_s - self.window_s) > 1.0e-6:
            raise CoupledOceanRefusal(f"coupled ocean: the window summed {acc_s:g} s for a {self.window_s:g} s step")
        mean = {k: acc_map[k] / acc_s for k in ("acc_q_sw", "acc_q_ns", "acc_taux", "acc_tauy", "acc_fw",
                                                "acc_ice")}
        on_ocean = {k: self.ex_atm.to_ocean(v, spread=k in SPREAD)
                    for k, v in mean.items() if k not in ("acc_taux", "acc_tauy")}
        if getattr(self.ex_atm, "_vec_ready", False):
            taux_o, tauy_o = self.ex_atm.to_ocean_vector(mean["acc_taux"], mean["acc_tauy"], to_grid=True)
            stress_rotated = True
        else:
            taux_o = self.ex_atm.to_ocean(mean["acc_taux"], spread=False)
            tauy_o = self.ex_atm.to_ocean(mean["acc_tauy"], spread=False)
            stress_rotated = False

        fc_atm = {
            "q_sw": on_ocean["acc_q_sw"],
            "q_ns": on_ocean["acc_q_ns"],
            "taux": taux_o,
            "tauy": tauy_o,
            "fw": on_ocean["acc_fw"],
            "ice": cp.clip(on_ocean["acc_ice"], 0.0, 1.0),
            "time_s": float(self.couplings + 0.5) * self.window_s,
            "_stress_rotated": stress_rotated,
        }
        if self.sea_ice_opt == "mevp":
            if getattr(self.ex_atm, "_vec_ready", False):
                ti_x, ti_y = self.ex_atm.to_ocean_vector(
                    acc_map["acc_taux_ice"] / acc_s,
                    acc_map["acc_tauy_ice"] / acc_s,
                    to_grid=True,
                )
            else:
                ti_x = self.ex_atm.to_ocean(acc_map["acc_taux_ice"] / acc_s, spread=False)
                ti_y = self.ex_atm.to_ocean(acc_map["acc_tauy_ice"] / acc_s, spread=False)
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
        diag = self.ocean.step(fc)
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
        self._cum_books["worst_heat_gross_rel"] = max(
            self._cum_books["worst_heat_gross_rel"], float(book["heat_gross_rel"])
        )
        self._cum_books["worst_water_gross_rel"] = max(
            self._cum_books["worst_water_gross_rel"], float(book["water_gross_rel"])
        )
        line = (f"coupled ocean window {self.couplings + 1} (t={t_end:.0f} s): heat atm {book['heat_atm_j']:.6e} J "
                f"ocean {book['heat_ocean_j']:.6e} J gross_rel {book['heat_gross_rel']:.2e}; "
                f"water atm {book['water_atm_kg']:.6e} kg ocean {book['water_ocean_kg']:.6e} kg "
                f"gross_rel {book['water_gross_rel']:.2e}; ocean surface heat in its own books gross_rel "
                f"{book.get('ocean_surface_vs_atm_gross_rel', float('nan')):.2e}; frazil "
                f"{book.get('ocean_frazil_j', 0.0):.3e} J; SST {book['sst_min_c']:.2f}..{book['sst_max_c']:.2f} C; "
                f"coastline spread heat {book['coastline_heat_rel']:+.2e} water {book['coastline_water_rel']:+.2e}")
        _log(line)
        path = self.run_options.get("books")
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(book, sort_keys=True) + "\n")
        assert_books_close(book, X.BOOKS_REL_TOL, time_s=t_end)
        self._state_from_ocean()
        self._write_out(t_end, fc_atm)
        for name in ACCUMULATORS:
            s.owned[PREFIX + name][...] = 0.0
        s.owned[PREFIX + "acc_seconds"][...] = 0.0
        self.acc_s = 0.0
        self.couplings += 1
        self.stepped_in_transaction = True
        self.publish(convert=True)
        self.ocean_seconds += time.perf_counter() - t0
        del diag

    def log_final_books(self) -> None:
        """Print final cumulative heat and freshwater conservation books at run end."""
        if self._final_books_logged:
            return
        self._final_books_logged = True
        cb = self._cum_books
        h_scale = max(cb["heat_gross_j"], abs(cb["heat_atm_j"]), abs(cb["heat_ocean_j"]), 1.0e-300)
        w_scale = max(cb["water_gross_kg"], abs(cb["water_atm_kg"]), abs(cb["water_ocean_kg"]), 1.0e-300)
        h_cum_rel = abs(cb["heat_atm_j"] - cb["heat_ocean_j"]) / h_scale
        w_cum_rel = abs(cb["water_atm_kg"] - cb["water_ocean_kg"]) / w_scale
        _log(
            f"coupled ocean final books ({self.couplings} couplings, {self.steps} steps, "
            f"ocean {self.ocean_seconds:.2f} s): "
            f"cum_heat atm {cb['heat_atm_j']:.6e} J ocean {cb['heat_ocean_j']:.6e} J "
            f"gross_rel {h_cum_rel:.2e} (worst window {cb['worst_heat_gross_rel']:.2e}); "
            f"cum_water atm {cb['water_atm_kg']:.6e} kg ocean {cb['water_ocean_kg']:.6e} kg "
            f"gross_rel {w_cum_rel:.2e} (worst window {cb['worst_water_gross_rel']:.2e})"
        )

    def _write_out(self, t_end: float, fc_atm: dict) -> None:
        """With an ``out`` folder: 6-hourly forcing and daily ocean state snapshots."""
        import cupy as cp
        from datetime import timedelta

        out = self.run_options.get("out")
        if not out:
            return
        os.makedirs(out, exist_ok=True)
        valid = (self.service.start + timedelta(seconds=float(t_end))).strftime("%Y-%m-%dT%H:%MZ")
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
                # the grid's cell centres and wet mask, once, for the products stage's ocean maps
                from .coupled_ocean_products import write_geometry
                write_geometry(out, self.run_options["grid"])

    # -- back to the atmosphere ------------------------------------------------------------------
    def publish(self, *, convert):
        """Write ocean top-level temperature (and currents/sea-ice) strictly on owned sea cells,
        weighted by cell ocean fraction. Land, inland lakes, and unmapped Hex sea cells are untouched."""
        import cupy as cp

        s = self.service
        seam = s.backend._seam
        f = seam._driver.fields
        sst = s.owned[PREFIX + "sst_atm"]
        owned = self.owned
        ofrac = self.ocean_frac
        is_gfs = bool(getattr(seam, "gfs_physics_group", False))

        # Weighted blend on fractional coastal sea cells; pure replace where ofrac == 1; untouched where ~owned
        for key in ("sst", "sstsk"):
            old = s.owned[key].reshape(-1).astype(cp.float64)
            blended = cp.where(owned, ofrac * sst + (1.0 - ofrac) * old, old)
            s.owned[key][...] = blended.reshape(s.owned[key].shape).astype(s.owned[key].dtype)

        if is_gfs:
            # Under gfs_v17, GFS owns its own land, lake, and sea-ice surface state.
            # Never call MPAS physics_update_sst (convert_surface), which clobbers unowned lakes and GFS sea ice.
            gfs_host = getattr(seam, "_gfs_host", None)
            gf = getattr(gfs_host, "f", None) if gfs_host is not None else None
            if gf is not None:
                new_skin = self._publish_gfs_v17(gf, sst)
                fice = cp.asarray(gf["sea_ice_area_fraction_of_sea_area_fraction"]).reshape(-1)
                slmsk = cp.asarray(gf["sea_land_ice_mask"]).reshape(-1) if "sea_land_ice_mask" in gf else None
                open_water = owned & (fice < np.float32(self.threshold))
                if slmsk is not None:
                    open_water = open_water & (slmsk == np.float32(0.0))
                tsk = f["tsk"].reshape(-1)
                old_tsk = tsk.astype(cp.float64)
                tsk[...] = cp.where(open_water, ofrac * new_skin + (1.0 - ofrac) * old_tsk, old_tsk).astype(tsk.dtype)
            else:
                # The start publish (the GFS host is built at the first step): ``tsk`` here is still the init's skin,
                # which on a cell the init's MPAS ``xice`` calls ice is an ice skin, and the 0 h frame shows it.
                # The ocean's SST goes only where the GFS start (fraction and slmsk) and MPAS xice both say open
                # water; from the first step the GFS composite skin is published on every cell, coupled or not.
                open_water = owned & ~start_ice_cells(
                    f["xice"].reshape(-1) if "xice" in f else None,
                    getattr(self, "_gfs_fice_init", None),
                    getattr(self, "_gfs_slmsk_init", None),
                    self.threshold,
                )
                tsk = f["tsk"].reshape(-1)
                old_tsk = tsk.astype(cp.float64)
                sst_c = cp.clip(sst, 271.2, 325.0)
                tsk[...] = cp.where(open_water, ofrac * sst_c + (1.0 - ofrac) * old_tsk, old_tsk).astype(tsk.dtype)
        else:
            # Preserve tsk on every non-owned cell (land, inland lakes, unmapped sea cells) across convert_surface()
            tsk_before = f["tsk"].reshape(-1).copy()
            if convert:
                s.convert_surface()
            if self._ice_atm is not None:
                ice_c = cp.clip(self._ice_atm["ice_conc"], 0.0, 1.0)
                f["xice"][...] = cp.where(owned, ice_c, f["xice"].reshape(-1)).reshape(f["xice"].shape).astype(f["xice"].dtype)
                if "albedo" in f and "albbck" in f:
                    has_i = owned & (ice_c >= np.float32(self.threshold))
                    alb_i = cp.clip(f["albbck"].reshape(-1).astype(cp.float64), 0.50, 0.85)
                    mixed_alb = ice_c * alb_i + (1.0 - ice_c) * WATER_ALBEDO
                    f["albedo"][...] = cp.where(has_i, mixed_alb, f["albedo"].reshape(-1)).reshape(f["albedo"].shape).astype(f["albedo"].dtype)
            ice = f["xice"].reshape(-1) >= np.float32(self.threshold)
            tsk = f["tsk"].reshape(-1)
            old_tsk = tsk_before.astype(cp.float64)
            new_tsk = cp.where(owned & ~ice, ofrac * sst + (1.0 - ofrac) * old_tsk, old_tsk)
            if self._ice_atm is not None:
                ice_t = cp.clip(self._ice_atm["ice_tsfc_k"], 210.0, 273.15)
                new_tsk = cp.where(owned & ice, ofrac * ice_t + (1.0 - ofrac) * old_tsk, new_tsk)
            tsk[...] = new_tsk.astype(tsk.dtype)
        s.refresh_classification()

    def _publish_gfs_v17(self, gf, sst):
        """Write ocean SST (foundation), ocean surface currents, and optional mEVP sea ice into the GFS pool
        strictly on owned sea cells, weighted by cell ocean fraction."""
        import cupy as cp

        owned = self.owned
        ofrac = getattr(self, "ocean_frac", owned.astype(cp.float64))
        tref = gf["reference_sea_surface_temperature"]
        tsfco = gf["sea_surface_temperature"]
        sst_k = cp.clip(sst.reshape(-1).astype(cp.float64), 271.2, 320.0)
        old_ref = tref.reshape(-1).astype(cp.float64)
        old_skin = tsfco.reshape(-1).astype(cp.float64)
        skin = cp.clip(old_skin - old_ref, -3.0, 5.0)
        blended_ref = ofrac * sst_k + (1.0 - ofrac) * old_ref
        new_ref = cp.where(owned, blended_ref, old_ref)
        new_skin = cp.where(owned, cp.clip(new_ref + skin, 271.2, 325.0), old_skin)
        tref[...] = new_ref.reshape(tref.shape).astype(tref.dtype)
        tsfco[...] = new_skin.reshape(tsfco.shape).astype(tsfco.dtype)
        for key in ("surface_skin_temperature_over_water", "surface_skin_temperature_after_iteration_over_water"):
            if key in gf:
                old = gf[key].reshape(-1).astype(cp.float64)
                gf[key][...] = cp.where(owned, new_skin, old).reshape(gf[key].shape).astype(gf[key].dtype)

        # Surface currents (for relative wind stress in sfc_diff / satmedmf)
        s = getattr(self, "service", None)
        if s is not None and (PREFIX + "u_ocn_atm") in getattr(s, "owned", {}):
            u_ocn = s.owned[PREFIX + "u_ocn_atm"]
            v_ocn = s.owned[PREFIX + "v_ocn_atm"]
            if "x_ocean_current" in gf:
                old_u = gf["x_ocean_current"].reshape(-1).astype(cp.float64)
                gf["x_ocean_current"][...] = cp.where(owned, ofrac * u_ocn, old_u).reshape(gf["x_ocean_current"].shape).astype(gf["x_ocean_current"].dtype)
            if "y_ocean_current" in gf:
                old_v = gf["y_ocean_current"].reshape(-1).astype(cp.float64)
                gf["y_ocean_current"][...] = cp.where(owned, ofrac * v_ocn, old_v).reshape(gf["y_ocean_current"].shape).astype(gf["y_ocean_current"].dtype)

        # Optional 5-category mEVP sea-ice write-back on owned sea cells only
        ice_atm = getattr(self, "_ice_atm", None)
        if ice_atm is not None:
            min_ice = float(gf.get("min_sea_ice_area_fraction", 0.15))
            fice_a = cp.clip(ice_atm["ice_conc"], 0.0, 1.0)
            has_ice = fice_a >= min_ice
            fice_out = cp.where(has_ice, fice_a, 0.0)
            hice_out = cp.where(has_ice, cp.clip(ice_atm["ice_thickness_m"], 0.05, 10.0), 0.0)
            tisfc_out = cp.where(has_ice, cp.clip(ice_atm["ice_tsfc_k"], 210.0, 273.15), 271.35)
            snow_out = cp.where(has_ice, cp.clip(ice_atm["snow_weasd_kg_m2"], 0.0, 500.0), 0.0)
            for key, val, mask in (
                ("sea_ice_area_fraction_of_sea_area_fraction", fice_out, owned),
                ("sea_ice_thickness", hice_out, owned),
                ("surface_skin_temperature_over_ice", tisfc_out, owned & has_ice),
                ("surface_skin_temperature_after_iteration_over_ice", tisfc_out, owned & has_ice),
                ("water_equivalent_accumulated_snow_depth_over_ice", snow_out, owned),
            ):
                if key in gf:
                    old = gf[key].reshape(-1).astype(cp.float64)
                    gf[key][...] = cp.where(mask, val, old).reshape(gf[key].shape).astype(gf[key].dtype)

            # Synchronize GFS sea/land/ice masks and ice-layer temperatures whenever mEVP updates ice
            # cover (prevents SiceCompactF32 divide-by-zero when islmsk==2 with fice==0, and avoids
            # 0 K tiice on newly-iced columns).
            lf_arr = gf.get("land_area_fraction")
            pure_ocn = (owned & (lf_arr.reshape(-1).astype(cp.float64) < 0.5)) if lf_arr is not None else owned
            if "area_type" in gf:
                old_at = gf["area_type"].reshape(-1).astype(cp.float64)
                new_at = cp.where(pure_ocn, cp.where(has_ice, 2.0, 0.0), old_at)
                gf["area_type"][...] = new_at.reshape(gf["area_type"].shape).astype(gf["area_type"].dtype)
            mask_changed = False
            if "sea_land_ice_mask" in gf:
                old_im = gf["sea_land_ice_mask"].reshape(-1).astype(cp.int32)
                new_im = cp.where(pure_ocn, cp.where(has_ice, cp.int32(2), cp.int32(0)), old_im)
                mask_changed = bool(cp.any(new_im != old_im))
                gf["sea_land_ice_mask"][...] = new_im.reshape(gf["sea_land_ice_mask"].shape).astype(
                    gf["sea_land_ice_mask"].dtype
                )
            if "temperature_in_ice_layer" in gf:
                ti = gf["temperature_in_ice_layer"]
                t_init = cp.clip(tisfc_out, 240.0, 271.35)
                need_cell = pure_ocn & has_ice
                if ti.ndim == 2 and ti.shape[1] == owned.size:
                    old_ti = ti.astype(cp.float64)
                    fill = need_cell[None, :] & (old_ti < 100.0)
                    ti[...] = cp.where(fill, t_init[None, :], old_ti).astype(ti.dtype)
                elif ti.ndim == 2 and ti.shape[0] == owned.size:
                    old_ti = ti.astype(cp.float64)
                    fill = need_cell[:, None] & (old_ti < 100.0)
                    ti[...] = cp.where(fill, t_init[:, None], old_ti).astype(ti.dtype)
            if mask_changed and s is not None:
                gfs_host = getattr(getattr(getattr(s, "backend", None), "_seam", None), "_gfs_host", None)
                if gfs_host is not None and hasattr(gfs_host, "invalidate_masks"):
                    gfs_host.invalidate_masks("coupled_ocean")
            # The gfs-sfcf stream's icec / icetk rows read the ice the physics runs on (gfs_history
            # COUPLED_ICE_SOURCES), not the history frame's start-of-run xice.  The mapping lives on hex's
            # seam, never on woof's PhysicsDriver: woof's restart manifest requires every driver attribute
            # to be classified, and the history capture builds that manifest at the first step.
            # THE BREAKAGE THIS PREVENTS (published woof hex 0.7.8 with gpuwm 3.0.16, 120 km gfs_v17 globe,
            # --ocean-mode=coupled --coupled-ocean-sea-ice=mevp): the run stopped at its first step with
            # "PhysicsDriver attribute 'gfs_diagnostics' is not classified in the restart manifest".
            seam = getattr(getattr(s, "backend", None), "_seam", None)
            if seam is not None:
                published = getattr(seam, "gfs_diagnostics", None)
                if published is None:
                    published = {}
                    seam.gfs_diagnostics = published
                published["coupled_sea_ice_fraction"] = gf["sea_ice_area_fraction_of_sea_area_fraction"]
                if "sea_ice_thickness" in gf:
                    published["coupled_sea_ice_thickness"] = gf["sea_ice_thickness"]
            # The history frame's ``xice`` is the same ice at the same moment.  woof copies the pool's fraction into
            # the driver's ``xice`` during the physics step (mpas_column_suite ``_GFS_SURFACE_PUBLISH``), before this
            # coupling writes mEVP's new ice, so a frame taken after a coupling step showed the ice that step ran on
            # in ``xice`` and the ice after the coupling in gfs-sfcf ``icec``.  The values go into the driver's own
            # ``xice`` array (no new attribute); woof's next publish writes the same values.
            # THE BREAKAGE THIS PREVENTS (published 0.7.8 with this branch's manifest fix, 120 km gfs_v17 globe,
            # 1 degree ocean, mEVP, 1 h): at 01Z the two files of one frame differed in 1,902 cells (by up to 0.003),
            # with 1,932 cells of ice.
            drv = getattr(seam, "_driver", None) if seam is not None else None
            xice = (getattr(drv, "fields", None) or {}).get("xice") if drv is not None else None
            if xice is not None:
                frac = gf["sea_ice_area_fraction_of_sea_area_fraction"]
                xice[...] = frac.reshape(xice.shape).astype(xice.dtype)
        return new_skin

    def array(self, key):
        return self.service.owned[PREFIX + key]

    def history(self) -> dict:
        return {"ocean_initial_sst": self.service.owned[PREFIX + "initial_sst"].copy()}

    def commit(self):
        self.stepped_in_transaction = False

    def rollback(self):
        if self.stepped_in_transaction:
            raise CoupledOceanRefusal("coupled ocean: a step that ran a coupling window was rolled back; the ocean "
                                      "state is not in the step snapshot, so the run stops here")

    # -- restart ---------------------------------------------------------------------------------
    def restart_arrays(self) -> dict:
        import cupy as cp

        with cp.cuda.Device(self.ocean_device):
            return {k: cp.asnumpy(v) for k, v in self.ocean.flat_state().items()}

    def restore_arrays(self, arrays: dict, saved: dict | None = None) -> None:
        self.ocean.restore(arrays)
        self._state_from_ocean()
        if saved:
            self.couplings = int(saved.get("couplings", 0))
            self.ocean.steps = self.couplings
            self._gfs_started = bool(int(saved.get("steps", 0)) > 0)
            if isinstance(saved.get("cum_books"), dict):
                self._cum_books.update({k: float(v) for k, v in saved["cum_books"].items() if k in self._cum_books})

    def receipt(self) -> dict:
        w = self.weights
        return dict(
            mode=MODE, experimental=True, route=self.route_label,
            options=dict(self.options),
            run_options={k: self.run_options.get(k) for k in OPTION_KEYS},
            steps=self.steps, couplings=self.couplings, ocean=self.ocean.identity(),
            exchange={**w.stats, "atmosphere": "mpas_voronoi"},
            cell_ownership=dict(self.cell_ownership),
            coastline=dict(self.coastline),
            sst_match=self.sst_match,
            ocean_seconds=self.ocean_seconds, setup_seconds=self.setup_seconds,
            ocean_device=self.ocean_device, atmosphere_device=self.atm_device,
            atmosphere_ranks=self._n_ranks,
            books_last=self.books[-1] if self.books else None,
            cum_books=dict(self._cum_books),
            books_worst={
                "heat_rel": max((b["heat_rel"] for b in self.books), default=None),
                "water_rel": max((b["water_rel"] for b in self.books), default=None),
                "heat_gross_rel": self._cum_books["worst_heat_gross_rel"] if self.couplings else None,
                "water_gross_rel": self._cum_books["worst_water_gross_rel"] if self.couplings else None,
            },
            sea_ice=("5-category mEVP coupled sea ice (arwen_global.ocean_dyn.sea_ice_mevp)"
                     if self.sea_ice_opt == "mevp"
                     else "hex's own (held ice cover); the ocean takes the leads' fluxes under ice"),
            scope="experimental: hex on its MPAS mesh coupled every window to gpuwm-global's dynamic ocean; "
                  "3D tangent-vector wind-stress rotation into Murray tripolar coordinates; conservative coastal "
                  "runoff routing; gross-flux conservation gate; restoring off in the ocean",
        )



class CoupledOceanRankPeer(_IceAtmosphereState):
    """Peer rank (rank > 0) side of multi-rank coupled ocean on the ArWen-physics route.

    Holds zero ocean state or exchange weights; accumulates local 2D surface fluxes on its card
    and hands owned slices to rank 0 once per coupling window, then publishes the updated SST,
    currents, and optional mEVP sea-ice fields back onto its local columns.
    """

    def __init__(self, service, *, rank: int, n_owned: int, options_=None, restoring: bool = False):
        import cupy as cp

        self.service = service
        self.rank = int(rank)
        self.n_owned = int(n_owned)
        self.n = int(service.n)
        self.run_options = dict(options_ or options())
        self.window_s = float(self.run_options["coupling_seconds"])
        self.sea_ice_opt = str(self.run_options.get("sea_ice", "held"))
        self.owns_ice = self.sea_ice_opt == "mevp"
        self.threshold = float(service.threshold)
        self.options = {k: self.run_options.get(k) for k in IDENTITY_KEYS}
        self.steps = 0
        self.couplings = 0
        self.acc_s = 0.0
        self.stepped_in_transaction = False
        self._gfs_started = bool(restoring)
        self._initial_received = False
        self._ice_atm = None
        seam = service.backend._seam
        is_gfs = bool(getattr(seam, "gfs_physics_group", False))
        self.route_label = "gfs_v17" if is_gfs else "arwen-noahmp"
        gfs_masks = _read_gfs_surface_masks(service)
        self._gfs_fice_init = cp.asarray(gfs_masks["fice"], dtype=cp.float32) if "fice" in gfs_masks else None
        self._gfs_slmsk_init = cp.asarray(gfs_masks["slmsk"], dtype=cp.float32) if "slmsk" in gfs_masks else None
        self.owned = cp.zeros(self.n, dtype=bool)
        self.ocean_frac = cp.zeros(self.n, dtype=cp.float64)
        for name in ACCUMULATORS:
            service.owned[PREFIX + name] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "acc_runoff"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "acc_seconds"] = cp.zeros(1, dtype=cp.float64)
        service.owned[PREFIX + "sst_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "u_ocn_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "v_ocn_atm"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "runoff_prev"] = cp.zeros(self.n, dtype=cp.float64)
        service.owned[PREFIX + "initial_sst"] = service.owned["sst"].astype(cp.float32).copy()
        if self.owns_ice:
            register_ice_temp(service)

    def _active_acc_keys(self) -> tuple[str, ...]:
        return ACCUMULATORS if self.sea_ice_opt == "mevp" else ACCUMULATORS[:10]

    def receive_initial(self, payload: dict) -> None:
        import cupy as cp

        self.owned = cp.asarray(payload["owned"], dtype=bool)
        self.ocean_frac = cp.asarray(payload["ocean_frac"], dtype=cp.float64)
        ice_p = payload.get("ice_atm")
        self._ice_atm = None if ice_p is None else {k: cp.asarray(v) for k, v in ice_p.items()}
        self._initial_received = True
        if not payload.get("restoring", False):
            self.service.owned[PREFIX + "sst_atm"][...] = cp.asarray(payload["sst_atm"])
            self.service.owned[PREFIX + "u_ocn_atm"][...] = cp.asarray(payload["u_ocn_atm"])
            self.service.owned[PREFIX + "v_ocn_atm"][...] = cp.asarray(payload["v_ocn_atm"])
            self.publish(convert=False)

    def receive_update(self, payload: dict) -> None:
        import cupy as cp

        self.service.owned[PREFIX + "sst_atm"][...] = cp.asarray(payload["sst_atm"])
        self.service.owned[PREFIX + "u_ocn_atm"][...] = cp.asarray(payload["u_ocn_atm"])
        self.service.owned[PREFIX + "v_ocn_atm"][...] = cp.asarray(payload["v_ocn_atm"])
        ice_p = payload.get("ice_atm")
        self._ice_atm = None if ice_p is None else {k: cp.asarray(v) for k, v in ice_p.items()}
        self.couplings += 1
        self.stepped_in_transaction = True
        self.publish(convert=True)

    def take_pending(self) -> dict:
        import cupy as cp

        s = self.service
        n0 = self.n_owned
        keys = self._active_acc_keys()
        out = {
            "acc_s": float(self.acc_s),
            "arrays": {k: cp.asnumpy(s.owned[PREFIX + k][:n0]) for k in keys},
            "acc_runoff": cp.asnumpy(s.owned[PREFIX + "acc_runoff"][:n0]),
        }
        for name in ACCUMULATORS:
            s.owned[PREFIX + name][...] = 0.0
        s.owned[PREFIX + "acc_runoff"][...] = 0.0
        s.owned[PREFIX + "acc_seconds"][...] = 0.0
        self.acc_s = 0.0
        return out

    def step(self, driver, atmosphere, dt, rain):
        import cupy as cp
        from .arwen_seaice import _PREFIX, _energy_balance

        dt = float(dt)
        _energy_balance(driver, atmosphere, None, rain)
        s = self.service
        f = driver.fields
        inc = _raw_runoff_increment_noahmp(s, f, cp)
        if inc is not None:
            s.owned[PREFIX + "acc_runoff"] += inc
        acc = extract_noahmp_step_fluxes(
            f, atmosphere, s.owned["sstsk"], dt, rain, self.owned, cp,
            ocean_frac=self.ocean_frac, threshold=self.threshold,
            seaice_prefix=_PREFIX, routed_runoff=None,
        )
        for name in ACCUMULATORS:
            if name in acc:
                s.owned[PREFIX + name] += acc[name]
        s.owned[PREFIX + "acc_seconds"] += dt
        self.steps += 1
        self.acc_s += dt

    def step_gfs_v17(self, seam, dt, rain):
        import cupy as cp

        dt = float(dt)
        s = self.service
        gf = seam._gfs_host.f
        if not getattr(self, "_gfs_pool_validated", False):
            validate_gfs_v17_pool(gf)
            self._gfs_pool_validated = True
        if self.steps == 0 and not getattr(self, "_gfs_started", False):
            self._publish_gfs_v17(gf, s.owned[PREFIX + "sst_atm"])
            self._gfs_started = True
        inc = _raw_runoff_increment_gfs(s, gf, dt, cp)
        if inc is not None:
            s.owned[PREFIX + "acc_runoff"] += inc
        acc = extract_gfs_v17_step_fluxes(
            gf, dt, rain, self.owned, cp,
            ocean_frac=self.ocean_frac, threshold=self.threshold,
            routed_runoff=None,
        )
        for name in ACCUMULATORS:
            if name in acc:
                s.owned[PREFIX + name] += acc[name]
        s.owned[PREFIX + "acc_seconds"] += dt
        self.steps += 1
        self.acc_s += dt

    def publish(self, *, convert: bool):
        if not self._initial_received:
            return
        CoupledOcean.publish(self, convert=convert)

    def _publish_gfs_v17(self, gf, sst):
        return CoupledOcean._publish_gfs_v17(self, gf, sst)

    def resync(self):
        self.acc_s = float(self.service.owned[PREFIX + "acc_seconds"].get()[0])
        self._gfs_started = bool(self.steps > 0)

    def array(self, key):
        return self.service.owned[PREFIX + key]

    def history(self) -> dict:
        return {"ocean_initial_sst": self.service.owned[PREFIX + "initial_sst"].copy()}

    def commit(self):
        self.stepped_in_transaction = False

    def rollback(self):
        if self.stepped_in_transaction:
            raise CoupledOceanRefusal("coupled ocean: a step that ran a coupling window was rolled back")

    def receipt(self) -> dict:
        return dict(
            mode=MODE, experimental=True, route=self.route_label,
            remote_rank=self.rank, owner_rank=0,
            options=dict(self.options), steps=self.steps, couplings=self.couplings,
        )

def _log(text: str) -> None:
    print(f"woof hex: {text}", file=sys.stderr, flush=True)


def sst_owner_line(window_s: float, owned_cells: int) -> str:
    """The line a coupled run prints after its banner, naming the coupled ocean as the SST's owner.

    The engine states its own ocean option on every run from sf_ocean_physics, which the hex coupled ocean leaves at
    0, so a coupled run's log read "no ocean model (sf_ocean_physics = 0) ... SST as the input gives it" just before
    "coupled ocean active" (0.7.6 walk); this line says which of the two holds for the coupled cells."""
    return (f"ocean: the coupled ocean sets the SST of the {int(owned_cells)} coupled hex sea cells every "
            f"{float(window_s):g} s; the engine's 'note: ocean: no ocean model (sf_ocean_physics = 0)' line above "
            f"names its own ocean option, which a coupled run leaves off, and does not describe these cells")


# -- the front door (Python) -------------------------------------------------------------------
def forecast(forecast_args: Sequence[str], *, ocean_grid, ocean_init, coupling_seconds: float = 900.0,
             ocean_device: int | None = None, sst_match: bool = False, books=None, sea_ice: str | None = None) -> int:
    """Run ``woof hex forecast FORECAST_ARGS`` coupled to the dynamic ocean."""
    from .cli import main

    argv = ["forecast", *[str(a) for a in forecast_args], "--ocean-mode", MODE,
            "--coupled-ocean-grid", str(ocean_grid), "--coupled-ocean-init", str(ocean_init),
            "--coupled-ocean-seconds", f"{float(coupling_seconds):g}"]
    if ocean_device is not None:
        argv += ["--coupled-ocean-device", str(int(ocean_device))]
    if sst_match:
        argv += ["--coupled-ocean-sst-match"]
    if books is not None:
        argv += ["--coupled-ocean-books", str(books)]
    if sea_ice is not None:
        argv += ["--coupled-ocean-sea-ice", str(sea_ice)]
    return int(main(argv) or 0)


__all__ = [
    "ACCUMULATORS", "CoupledOcean", "CoupledOceanRefusal", "ENV", "MAX_NEAREST_FED_SHARE",
    "MODE", "REQUIRED_GFS_V17_POOL_KEYS", "SPREAD", "assert_books_close", "cell_ocean_fraction",
    "coastline_terms", "coverage_refusal", "door_preflight", "extract_gfs_v17_step_fluxes",
    "extract_noahmp_step_fluxes", "forecast", "open_ocean_sea_mask", "options", "own_area_m2",
    "validate_gfs_v17_pool",
]

