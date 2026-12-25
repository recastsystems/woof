"""Every ready-made suite's land, surface layer, boundary layer and convection, fast against ordinary, through the
forecast's own driver on 3,072 built columns (tests/fast_form_columns.py).

THE BREAKAGE THIS PREVENTS (3.0.20): a hand-written fast form that leaves out part of the scheme it replaces, tested only
on columns that never take that part.  The suites come from the registry, so a new one is run here without being added."""
from __future__ import annotations

import datetime
import os

import numpy as np
import pytest

from conftest import requires_gpu
from fast_form_columns import ETA, NX, NY, NZ, columns, corrections, faults, forget_compiled, ground, nudge, surface

pytestmark = [requires_gpu, pytest.mark.gpu]

START = datetime.datetime(2026, 5, 20, 18)
STEPS = 3


def suites():
    """``{options: name}`` of the physics that differs between ready-made suites, microphysics and radiation aside."""
    from dataclasses import fields
    from woof.config import RunConfig
    from woof.physics_registry import physics_registry
    registry, known, out = physics_registry(), {f.name for f in fields(RunConfig)}, {}
    for name, template in registry["templates"].items():
        options = {}
        for part, choice in template["components"].items():
            chosen = registry["components"][part]["options"][choice]
            options.update(chosen.get("selectors") or chosen.get("settings") or {})
        options.update(template["parameters"])
        options = {k: v for k, v in options.items() if k in known}
        if not options.get("bl_pbl_physics") and not options.get("cu_physics") and not options.get("sf_surface_physics"):
            continue
        key = tuple(sorted((k, v) for k, v in options.items()
                           if not k.startswith(("ra_", "mp_", "morr_", "thompson_", "wsm6_", "diff_", "wif_", "aer_"))
                           and k not in ("km_opt", "epssm", "top_lid", "moist", "wrf_rrtmg_compatibility")))
        out.setdefault(key, (name, options))
    return {name: options for name, options in out.values()}


def configuration(options):
    from woof.config import RunConfig, validate_run_config, validated_soil_layer_count
    options = dict(options)
    land = int(options.get("sf_surface_physics", 0))
    options.setdefault("num_soil_layers", validated_soil_layer_count(land))
    options["terrain_opt"] = 0             # flat ground: the columns share one base state
    if options.get("cu_physics") not in (0, 1, None):
        options.setdefault("cudt_minutes", 0.0)
    # Radiation has columns of its own (test_rrtmg*_fast_columns_gpu.py); here the ground's sun and sky are given, except to
    # the schemes that take their albedo or fluxes from a radiation call and to a caller that asks for it.
    # RUC and the slab stop without a net shortwave, which only a radiation call makes.
    if not options.pop("with_radiation", False) and land not in (1, 3, 7, 8) and not options.get("alb_sol"):
        options.update(ra_lw_physics=0, ra_sw_physics=0)
        for name in ("wrf_rrtmg_compatibility", "ra_rrtmg_variant"):
            options.pop(name, None)
    elif land in (1, 3) and not options.get("ra_sw_physics"):
        options.update(ra_lw_physics=4, ra_sw_physics=4)
    options.setdefault("km_opt", 4)
    return validate_run_config(RunConfig(
        nx=NX, ny=NY, nz=NZ, dx=3000.0, dy=3000.0, ztop=20000.0, dt=18.0, run_seconds=3600.0, time_step_sound=4,
        **{"moist": True, **options}))


def _tiles(start, of="ivgtyp", kinds=21, whole=(15, 17), others=(1, 5, 7, 10, 12, 16)):
    """The share of each land use (or soil) in a column: its own category's 40 to 100 percent, the rest another's."""
    rng, own = np.random.default_rng(6), np.asarray(start[of], int)
    share, other = rng.uniform(0.4, 1.0, own.shape), rng.choice(others, own.shape)
    share = np.where(np.isin(own, whole) | (rng.random(own.shape) < 0.2), 1.0, share)
    tiles, (j, i) = np.zeros((kinds, *own.shape), np.float32), np.indices(own.shape)
    tiles[own - 1, j, i] += share
    tiles[other - 1, j, i] += 1 - share
    return tiles


def _shares(cfg, start):
    """What Pleim-Xiu weighs its ground by."""
    if cfg.sf_surface_physics != 7:
        return {}
    known = {"isltyp": np.where(np.asarray(start["isltyp"]) > 16, 9, start["isltyp"])}
    soil = _tiles(known, "isltyp", 16, (14, 16), (1, 3, 6, 9, 12))
    return dict(landusef=_tiles(start), soilctop=soil, soilcbot=soil)


def _relief(cfg):
    """The terrain statistics the topographic wind reads: plains, valleys and summits."""
    if not cfg.topo_wind:
        return {}
    from woof.static.orographic import required_static_fields
    rng, shape = np.random.default_rng(12), (NY, NX)
    fields = {name: np.float32(10 ** rng.uniform(-1, 2.7, shape)) for name in required_static_fields(cfg.topo_wind, cfg.gwd_opt)}
    return {"terrain_drag_static": {"HGT_M": np.float32(10 ** rng.uniform(0, 3, shape)), **fields}}


def run(options, seed=None):
    """``STEPS`` calls of the driver on the built columns: every tendency and surface field, in float64."""
    import cupy as cp
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics
    cfg = configuration(options)
    eta = ETA
    if cfg.sf_urban_physics:                # the canopy stops where its roofs reach the lowest level: one 26 to 34 m up
        eta = np.r_[1.0, np.interp(np.linspace(0, 1, NZ), np.linspace(0, 1, NZ - 1), ETA[2:])]
    coord = make_vertical_coord(NZ, eta_levels=eta)
    base = make_base_state(coord, lambda z: 288.0 + 0.0045 * np.asarray(z), p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base, lambda z: 1e-6 * np.ones_like(z))
    top = float(state.p_top)
    made = columns(near_ground=True, top=top, eta=eta)
    under = ground(made)
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    column = lambda a: cp.asnumpy(a).astype(np.float64).reshape(-1, 1, 1)
    qv = np.minimum(made["qv"], 0.03)
    state.mup[...] = f32(made["ps"] - top) - state.mub2d
    state.thp[...], state.qv[...], state.p[...] = f32(made["theta"] - column(state.thb)), f32(qv), f32(made["p"])
    state.php[...] = f32(made["z_interface"] * 9.81 - column(state.phb))
    state.alt[...] = f32(287.0 * made["t"] * (1 + 1.608 * qv) / made["p"])
    state.w[...] = f32(made["w"] * 0.1)
    for name, wind, axis in (("u", under["u"], 2), ("v", under["v"], 1)):
        face = np.concatenate([wind, np.take(wind, [-1], axis)], axis)
        getattr(state, name)[...] = f32(0.5 * (face + np.concatenate([np.take(wind, [0], axis), wind], axis)))
    for name in ("qc", "qr", "qi", "qs", "qg"):
        if getattr(state, name, None) is not None:
            getattr(state, name)[...] = f32(made[name])
    if seed is not None:
        rng = np.random.default_rng(seed)
        for name in ("thp", "qv", "qc", "qi", "u", "v", "p", "alt"):
            if getattr(state, name, None) is not None:
                nudge(getattr(state, name), rng)
    latitude = np.broadcast_to(np.linspace(-60, 75, NY)[:, None], (NY, NX)).copy()
    start = surface(made, under, cfg.num_soil_layers)
    if cfg.sf_surface_physics in (7, 8) or not cfg.sf_surface_physics:
        start = {k: v for k, v in start.items() if k not in ("swdown",)}
    driver = initialize_physics(
        state, cfg, **start, radiation_start_time=START, radiation_latitude=latitude, radiation_longitude=latitude * 0 - 95.0,
        noahmp_start_time=START, noahmp_latitude=latitude, noahmp_longitude=latitude * 0 - 95.0,
        thermal_inertia=0.04 if cfg.sf_surface_physics == 1 else None, **_relief(cfg), **_shares(cfg, start))
    if getattr(cfg, "rdlai2d", False):      # the month's leaf area, which a run reads from its geography
        driver.fields["lai"][...] = f32(np.random.default_rng(6).uniform(0.3, 5.5, (NY, NX)))
    if cfg.sf_surface_mosaic:
        from woof.core.noah_mosaic_door import attach_noah_mosaic_to_driver
        attach_noah_mosaic_to_driver(driver, cfg, landusef=_tiles(start), processed=True, fractional_seaice=False, landuse_attrs={
            "MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISURBAN": 13, "ISWATER": 17, "ISICE": 15})
    out = {}
    for step in range(STEPS):
        rates = driver.compute(state, cfg)
        driver.finish_step()
        state.elapsed_seconds = (step + 1) * cfg.dt
    for name in ("ru", "rv", "rtheta", "rqv", "rqc", "rqi", "rqs", "rw"):
        array = getattr(rates, name, None)
        if array is not None:
            out["rate " + name] = array
    for name, array in driver.fields.items():
        if isinstance(array, cp.ndarray) and array.dtype == cp.float32 and array.shape[-2:] == (NY, NX):
            out[name] = array
    return {name: cp.asnumpy(array).astype(np.float64) for name, array in out.items()}


def others():
    """What no ready-made suite has but a run configured by hand may: the other units with a fast form."""
    dry = dict(cu_physics=0, cudt_minutes=0.0, kfeta_trigger=1)
    changes = {f"cumulus {cu}": dict(dry, cu_physics=cu) for cu in (2, 5, 6, 14, 94, 99)}
    # the suites with Grell-Freitas run GFL of WRF 4.8.0; WRF 4.6.1's is gf.cu, which has the fast form
    changes.update({f"Grell-Freitas of WRF 4.6.1, shallow {s}": dict(dry, cu_physics=3, cu_gf_version="wrf_461", ishallow=s) for s in (0, 1)})
    changes.update({
        "Pleim-Xiu": dict(dry, sf_sfclay_physics=7, sf_surface_physics=7, bl_pbl_physics=7, num_soil_layers=2),
        "Noah mosaic": dict(dry, sf_surface_mosaic=1), "Noah UA snow": dict(dry, ua_phys=True),
        "Noah mosaic and UA snow": dict(dry, sf_surface_mosaic=1, ua_phys=True), "fractional sea ice": dict(dry, fractional_seaice=1),
        "sea-ice albedo": dict(dry, fractional_seaice=1, seaice_albedo_opt=1), "orographic form drag": dict(dry, kim_tofd=True),
        "topographic wind 1": dict(dry, topo_wind=1), "topographic wind 2": dict(dry, topo_wind=2)})
    base = suites()["thompson-mp8-ysu-mm5-noah-kf-trigger2-rte-rrtmgp-v1"]
    return {name: {**base, **change} for name, change in changes.items()}


#: Pleim-Xiu's surface moisture goes through soil-moisture powers that the fast library rounds otherwise: 5 parts in a
#: million of the moisture flux either way, 0.014 W/m2 of latent heat, with no shift in the mean (which is still judged).
SIZE = {"Pleim-Xiu": 1e-5}
#: Legacy RRTMG, W/m2.  Its fast shortwave multiplies cloud optics in another order and takes the direct beam as one
#: exponential: 0.0016 W/m2 on average and 0.008 rms against the ordinary form, which against 64 bits is the further of
#: the two (0.0012 low, the fast form 0.0003).  Its longwave adds the 140 g-points without a carry: 0.0004 on average.
_FLUXES = ("swdown", "gsw", "glw", "olr", *(way + at + sky for way in ("swup", "swdn", "lwup", "lwdn") for at in "tb" for sky in ("", "c")),
           "swddir", "swddif", "swddni")


def floors(suite, seconds=60.0):
    """By field, the difference a fast form may have whatever a nudge does (a tenth of it in the mean over the columns)."""
    if suite.startswith("Grell-Freitas of WRF 4.6.1"):
        # The mass flux is divided by xk, a small difference of two large numbers, so a last bit scales a whole column (gf.cu, near
        # line 61).  Measured: 7e-7 rms of 0.0036 in the ice tendency and 8e-7 mm of rain on sea ice, without a shift.
        return {"rate rqi": 4e-7, "ice_rain": 2e-6}
    if suite in ("GFS boundary layer", "Pleim-Xiu"):
        # A 32-bit temperature of 290 K moves in steps of 3e-5 K, 0.15 K a day over one 18 s step.  Measured: 0.065 rms, and
        # 0.003 and 0.007 on average; the ice moves in steps of the same kind.
        return {"rate rtheta": 0.15, "rate rqi": 2e-7}
    if suite == "cumulus 7":
        # The wind inside Zhang-McFarlane's downdraft is a quotient of two sums that both end where the downdraft does.  It is
        # written out and read by nothing; the wind tendencies weigh it by that mass flux and are judged as every field is.
        # In the 241 of 153,600 cells that differ, by up to 11 m/s, that flux is 2e-13 or less, of 0.9 at its largest.
        return {"zmicud": 0.01, "zmicvd": 0.01}
    if suite == "Goddard radiation":
        # Its bands are added up in 32 bits, fused or not: 0.002 W/m2 rms, and 0.0009 on average in the longwave.
        return {**{name: 0.02 for name in _FLUXES}, "hfx": 0.01, "achfx": 0.01 * seconds, "mol": 5e-5, "sfcrunoff": 3e-8, "acsnom": 1e-7,
                "snopcx": 2e-3}
    if "rrtmg-legacy" not in suite:
        return {"ice_ocean_exchange": 1e-20}               # kg/m2: nothing, which the exact process rounds otherwise
    # with old SAS the runoff is what little rain the soil does not take: 8e-9 mm apart of 0.0023, without a shift
    return {**({"sfcrunoff": 2e-8} if "-osas-" in suite else {}), **{name: 0.02 for name in _FLUXES}, **{"ac" + name: 0.02 * seconds for name in _FLUXES},
            "ice_energy": 0.01, "ice_energy_error": 0.01, "ice_ocean_heat": 0.01, "ice_thickness_change": 1e-10,
            "ice_growth": 1e-11,     # m: 0.0051, 0.0074 and 0.0082 W/m2 on the ice gave 3.7e-12, 4.0e-12 and 4.2e-12, no watts gave none
            "cldfra_bl": 1e-4}                                                         # what those watts do in a step


@pytest.mark.parametrize("suite", [*suites(), *others()] if os.environ.get("WOOF_COLLECT_SUITES", "1") == "1" else ())
def test_the_fast_physics_is_the_ordinary_physics(monkeypatch, suite):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    options = {**suites(), **others()}[suite]
    if options.get("cu_physics") == 99:
        from woof.core import cu99_launch
        try:
            cu99_launch.resolve()
        except FileNotFoundError as missing:
            pytest.skip(str(missing))
    monkeypatch.setenv("WOOF_BINARY32", "0")          # the converter of whole units (woof/fp32.py) is no hand-written form
    for name, word in corrections("1").items():       # as a plain run has them, in both forms
        monkeypatch.setenv(name, word)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    monkeypatch.setenv("ARWEN_PLUS", "0")
    forget_compiled()
    ordinary, nudged = run(options), run(options, seed=11)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    forget_compiled()
    fast = run(options)
    if options.get("sf_surface_physics"):
        assert np.ptp(ordinary["tsk"]) > 60 and (ordinary["snow"] > 0).mean() > 0.1
    said = faults(ordinary, fast, nudged, size=SIZE.get(suite, 2e-6), absolute=floors(suite))
    assert not said, f"{suite}: {len(said)} fields: " + "; ".join(said)
