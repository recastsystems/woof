"""Real columns for the boundary-layer budget tests, and the heat and water one driver step gives them.

``data/pbl_budget_columns.npz`` holds columns cut from 3 km runs (tools and cases named in its ``source``): each keeps
the run's own heights, potential temperature, vapour, cloud, wind, ground temperature and sunshine.  ``column_state``
puts one on the model's levels in discrete hydrostatic balance; ``budget`` runs the driver's own steps on it.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

CP, G, KAPPA = 1004.5, 9.81, 2.0 / 7.0
DATA = Path(__file__).with_name("data") / "pbl_budget_columns.npz"
ETA = (1.0, 0.9978, 0.99519, 0.99212, 0.98849, 0.98422, 0.97918, 0.97325, 0.96627, 0.95808, 0.94846, 0.93719, 0.92402,
       0.90866, 0.89079, 0.87006, 0.84612, 0.81857, 0.78706, 0.75124, 0.7108, 0.66556, 0.61547, 0.56067, 0.50519,
       0.45474, 0.40886, 0.36713, 0.32918, 0.29466, 0.26328, 0.23473, 0.20877, 0.18516, 0.16369, 0.14417, 0.12641,
       0.11026, 0.09557, 0.08222, 0.07007, 0.05902, 0.04898, 0.03984, 0.03153, 0.02398, 0.0171, 0.01085, 0.00517, 0.0)


def columns():
    z = np.load(DATA)
    return {str(n): {k: z[k][i] for k in z.files if k not in ("name", "source")} for i, n in enumerate(z["name"])}


def column_state(col, *, tsk_step=0.0, height=0.0, lake=False, **settings):
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics
    zc = np.asarray(col["z"], np.float64)
    ztop = min(18000.0, float(zc[-1]))
    values = dict(nx=3, ny=2, nz=len(ETA) - 1, dx=3000.0, dy=3000.0, ztop=ztop, dt=60.0, run_seconds=0.0,
                  time_step_sound=4, moist=True, mp_physics=6, sf_sfclay_physics=1, sf_surface_physics=2,
                  hybrid_opt=2, p_surf=float(col["psfc"]))
    values.update(settings)
    layers = {1: 5, 3: 9, 7: 2}.get(values["sf_surface_physics"], 4)
    cfg = RunConfig(num_soil_layers=layers, **values)
    on = lambda name: (lambda z: np.interp(np.asarray(z, np.float64), zc, np.asarray(col[name], np.float64)))
    coord = make_vertical_coord(cfg.nz, hybrid_opt=2, eta_levels=np.asarray(ETA))
    base = make_base_state(coord, on("theta"), p_surf=cfg.p_surf, ztop=ztop)
    state = init_moist_balanced(cfg, coord, base, on("qv"))
    state.ht[...] = height
    z = state.height_half()
    for name in ("u", "v", "qc", "qi"):
        field = getattr(state, name, None)
        if field is not None:
            field[...] = cp.asarray(on(name)(z), cp.float32)[:, None, None]
    land = float(col["xland"]) < 1.5
    tsk = float(col["tsk"]) + tsk_step
    soil = np.array([tsk, tsk + float(col["soil_dt"]), tsk + 1.5 * float(col["soil_dt"]), tsk + 2 * float(col["soil_dt"])])
    soil = np.interp(np.linspace(0, 3, layers), np.arange(4), soil)
    wide = lambda a: np.broadcast_to(np.asarray(a)[:, None, None], (layers, cfg.ny, cfg.nx)).copy()
    moisture = wide(np.full(layers, float(col["smois"]) if land else 1.0))
    driver = initialize_physics(
        state, cfg, landmask=float(land), tsk=tsk, soil_temperature=wide(soil), soil_moisture=moisture,
        liquid_moisture=moisture * (0.0 if land and tsk < 268.0 else 1.0), ivgtyp=int(col["veg"]), isltyp=int(col["soil"]),
        vegfra=float(col["vegfra"]), tmn=float(soil[-1]), snow=float(col["snow"]), snow_depth=float(col["snow"]) * 0.004,
        swdown=float(col["swdown"]), glw=float(col["glw"]), pblh=700.0, **({"lakemask": 1.0} if lake else {}),
        **_land_start(cfg, col))
    if cfg.sf_surface_physics in (1, 3, 7):                 # they read the net sunshine
        driver.fields["gsw"][...] = 0.8 * float(col["swdown"])
        driver.carriers.declare("gsw", source="declared_constant")
    return state, cfg, driver


def _land_start(cfg, col):
    if cfg.sf_surface_physics == 1:
        return {"thermal_inertia": 0.04}
    if cfg.sf_surface_physics == 4:
        return dict(noahmp_start_time=datetime(2025, 7, 15, 18), noahmp_latitude=39.0, noahmp_longitude=-104.0)
    if cfg.sf_surface_physics == 7:
        whole = lambda n, one: np.broadcast_to((np.arange(1, n + 1) == one)[:, None, None], (n, cfg.ny, cfg.nx)).astype(np.float32)
        soil = whole(16, int(col["soil"]))
        return dict(landusef=whole(21, int(col["veg"])), soilctop=soil, soilcbot=soil)
    return {}


LV, LS = 2.5e6, 2.85e6


def _rates(state, cfg, driver):
    """The column tendencies (heat, vapour, cloud, ice), coupled with the dry mass: the boundary-layer scheme's, or with no
    scheme what the vertical mixing makes of the surface fluxes."""
    import cupy as cp
    if cfg.bl_pbl_physics:
        r = driver.pbl_tendencies
        return r.rtheta, r.rqv, r.rqc, r.rqi
    from woof.core import dycore
    nz, ny, nx = state.p.shape
    held = {"ru": (nz, ny, nx + 1), "rv": (nz, ny + 1, nx), "rw": (nz + 1, ny, nx), "rth": state.p.shape}
    held.update({"r" + n: state.p.shape for n in ("qv", "qc", "qr", "qi", "qs", "qg")})
    for slot, shape in held.items():
        state.scratch(shape, "smag_" + slot)[...] = 0.0     # the held rates of a step, which there is none of here
    dycore.add_smag2d_tendencies(state, cfg, True)
    return tuple(None if getattr(state, n, None) is None else state.scratch(state.p.shape, "smag_r" + s)
                 for n, s in (("thp", "th"), ("qv", "qv"), ("qc", "qc"), ("qi", "qi")))


def budget(state, cfg, driver, steps=2):
    """HFX, QFX and what the column receives (W/m2 and kg/m2/s), from the tendencies the dynamics is handed.

    ``heat`` counts potential temperature at the ground's Exner function (what a scheme that diffuses theta conserves) and
    ``static`` each layer's temperature (what one that diffuses dry static energy conserves), both with the latent heat of
    cloud that formed or evaporated taken out.  ``heat_dry`` counts the dry air (the mixing of a run without a scheme).
    ``friction`` is the heat the scheme itself makes of the wind it slows."""
    import cupy as cp
    from woof.core.physics import _prepare_atmosphere
    for n in range(steps):
        state.elapsed_seconds = n * float(cfg.dt)
        driver.compute(state, cfg)
    f = driver.fields
    wide = lambda a: 0.0 if a is None else cp.asnumpy(a).astype(np.float64)
    rth, rqv, rqc, rqi = map(wide, _rates(state, cfg, driver))
    atmosphere = _prepare_atmosphere(state)
    dnw = np.abs(wide(state.dnw))[:, None, None] / G
    p8w, pi = wide(atmosphere["p_interface"]), wide(atmosphere["exner"])
    dry = (wide(state.c1h)[:, None, None] * wide(state.total_mu())[None] + wide(state.c2h)[:, None, None]) * dnw
    air = (p8w[:-1] - p8w[1:]) / G / dry * dnw
    pi_s = (p8w[0] / 1.0e5) ** KAPPA
    latent = LV * rqc + LS * rqi
    friction = _friction(state, cfg, driver, dry * air / dnw, dry / dnw, wide(atmosphere["pressure"]), pi, pi_s, wide)
    out = dict(friction=friction, heat_dry=pi_s * (CP * rth * dnw).sum(0), hfx=wide(f["hfx"]), qfx=wide(f["qfx"]),
               heat=pi_s * (CP * rth * air - latent / pi * dnw).sum(0),
               static=(CP * rth * pi * air - latent * dnw).sum(0), theta_heat=(CP * rth * air).sum(0) * pi_s,
               p_ratio=p8w[0] / wide(atmosphere["pressure"])[0],
               water=((rqv + rqc + rqi) * dnw).sum(0), pi_s=pi_s, ust=wide(f["ust"]), pblh=wide(f["pblh"]),
               qv1=wide(state.qv)[0], cloud=((np.abs(rqc) + np.abs(rqi)) * dnw * np.ones_like(rth)).sum(0))
    return {k: float(v[0, 0]) for k, v in out.items()}


def _friction(state, cfg, driver, moist, couple, p, pi, pi_s, wide):
    """W/m2 of heat a scheme makes of turbulence: EEPS and MYNN from their dissipation rate, UW from the wind it slows."""
    f, scheme, none = driver.fields, cfg.bl_pbl_physics, np.zeros(moist.shape[1:])
    if scheme == 16:                                        # module_bl_eepsilon.F:975-985
        rate = np.where(wide(f["pep_pbl"]) > 1e-6, wide(f["pep_pbl"]), 0.0)
        rate = 0.5 * (rate + np.concatenate((rate[1:], 0.0 * rate[:1])))
        return pi_s * (moist * rate / pi / (1.0 + 0.85 * wide(state.qv))).sum(0)
    if scheme == 5:                                         # module_bl_mynn.F:1223-1233, added to thetal
        el, qke = wide(f["el_pbl"]), wide(state.qke if getattr(state, "qke", None) is not None else f["qke"])
        length = np.maximum(0.5 * (el[:-1] + el[1:]), 1.0)
        rate = np.clip(qke[:-1] ** 1.5 / (24.0 * length) / CP, 0.0, 0.002) * np.exp(-1.0e4 / p[:-1])
        return pi_s * CP * (moist[:-1] * rate).sum(0)
    if scheme == 9:
        lost, dt = none, float(cfg.dt)
        for wind, rate in ((state.u, driver.pbl_tendencies.ru), (state.v, driver.pbl_tendencies.rv)):
            wind, rate = (wide(a)[:, :moist.shape[1], :moist.shape[2]] for a in (wind, rate))
            rate = rate / couple
            lost = lost - (moist * (wind * rate + 0.5 * dt * rate ** 2)).sum(0)
        return lost
    return none
