"""The joints between the surface, the boundary layer and the state where WRF loses or makes heat and water.

Strict numerics and ``physics.mode = "exact"`` keep each of them word for word.  In a fast run that entered one of
WOOF-ArWen's doors each is closed by default; ``0`` in its variable keeps WRF's.

``WOOF_PBL_LAND_HEAT`` (:func:`land_heat_flux`)
    Noah, Noah-MP, SSiB and the lake model publish HFX as energy: the W/m2 their own surface balance closes with, rho*cp*CH times a
    difference of temperature referred to the ground pressure (module_sf_noahdrv.F:841-845, module_sf_noahlsm.F:807).
    With pi_s = (psfc/1e5)**(R/cp) that is pi_s times rho*cp*CH times the difference of potential temperature.  The
    schemes of :data:`THETA_FLUX_SCHEMES` diffuse potential temperature and take HFX/(rho*cp) as its flux, so the
    column warms by pi_s*HFX: 5% of the heat is lost at 840 hPa, 14% at 590 hPa.  WRF's schemes that diffuse
    temperature (GBM, which multiplies by the inverse Exner function, and UW) and MYJ (which forms the flux from
    THS - THETA) lose nothing on the same input, and RUC hands its HFX over already divided by pi_s
    (module_sf_ruclsm.F:2757).  Closed, those schemes take HFX/pi_s on land.  HFX itself, its history and every other
    reader keep the energy flux.  The MM5 and MYNN surface layers' water fluxes are formed from potential temperature
    and stay as they are.  The slab (module_sf_slab.F) and Pleim-Xiu (module_sf_pxlsm.F) form HFX from potential
    temperature too, and then take HFX itself, in W/m2, out of their ground: the ground loses HFX and the air gains
    pi_s*HFX.  They are closed like Noah, so that the air receives what the ground gave.

    With no boundary-layer scheme and diff_opt = 2 the vertical mixing itself takes HFX/cpm as the flux of potential
    temperature (module_diffusion_em.F:4307-4325, and :6362 in the TKE equation; km_opt = 5's implicit solve :8119), so
    :func:`mixing_heat_flux` hands it the same plane.  QNSE, MYJ (which take the published flux once
    ``GPUWM_PBL_SURFACE_FLUX`` closes their lowest layer) and TEMF (module_bl_temf.F:1012) are the same reading.  TEMF's
    own surface layer forms energy over water too (module_sf_temfsfclay.F:358), so TEMF is corrected everywhere.

    RUC is the other way round: its ground gives up HFT, and it publishes HFT/pi_s (module_sf_ruclsm.F:2756-2758 beside the
    balance at :2826).  GFS, UW, GBM, MRF and SA-TKE-EDMF, which take HFX as energy, warmed the air by 1/pi_s too much
    over RUC land: 13% at 650 hPa.  Closed, they take pi_s*HFX there.  Over water every surface layer but TEMF's publishes a
    flux of potential temperature too (module_sf_sfclay.F, module_sf_gfs.F: FLHC*(THGB - THX)), so a lake at 780 hPa warmed
    their air by 7% too much.  Closed, they take pi_s*HFX over lakes and over water higher than :data:`SEA_TOP`.  The open sea
    keeps HFX to the bit: its factor is 1.004 at 1013 hPa, and what a coupled ocean gives up is HFX as published.  The
    mixed-layer ocean runs on lakes as well; there it gives up the same pi_s*HFX (:func:`ocean_heat_flux`).

``GPUWM_PBL_SURFACE_FLUX`` (:func:`surface_flux_applies`)
    MYJ and QNSE do not take the surface flux: their lowest row exchanges AKHS*rho*(skin - new value of the layer)
    (module_bl_myjpbl.F:1489-1501, module_bl_qnsepbl.F:1217-1229).  The skin value over land is worked back from the flux
    with another density (QNSE: psfc/(R*T1), module_bl_qnsepbl.F:448) or is the ground temperature itself (MYJ), and the
    layer's new value has already warmed, so what enters the air is not what left the ground.  Closed, the lowest
    row takes HFX and QFX as published, as every other scheme's does.  The skin values both schemes publish stay.

``WOOF_GFS_SFCLAY_MAVAIL`` (:func:`gfs_moisture_exchange`)
    The GFS surface layer publishes FLQC = rho*CHS (module_sf_gfs.F:253); every other surface layer publishes it times the
    moisture availability of the ground.  RUC divides it by MAVAIL again (module_sf_ruclsm.F:685) and the slab takes it as it
    is (module_sf_slab.F:411), so under this surface layer dry ground evaporated like open water or faster: RUC's nearly dry
    sand gave 890 W/m2 of latent heat after 20 minutes of noon sun, against 4 under the MM5 layer and 10 under MYNN's.
    Closed, FLQC carries MAVAIL over land for those two.

``GPUWM_PBL_COLUMN_WATER`` (:func:`dry_mass_rates`)
    The schemes of :data:`MOIST_MASS_SCHEMES` conserve water with the mass of the moist air in each layer, and
    calculate_phy_tend multiplies their mixing-ratio rates by the mass of its dry air, so the column gains
    sum(dry*rate) where the scheme moved sum(moist*rate): 0.8% of the evaporation (median) and up to 3% on warm
    afternoon columns of the plains, 2.6% of the dew at night.  New Tiedtke's WB4 is the same defect
    (woof/correct_mode.py).  Closed, the rates of vapour, cloud water and cloud ice carry the ratio of the two
    masses, and the column's water changes by the surface flux to rounding.

    SA-TKE-EDMF solves for contents of the moist air, s = q/(1 + qv), and its increments went back to mixing ratios
    through s/(1 - s): dq = (1 + qv)*(1 + qv_new)*ds, where a layer whose dry air stays gains (1 + qv)*ds.  The column
    gained 1.4% more water than the ground gave it (median of 1,600 plains columns), up to 5% at night.  Closed, every
    species' rate is (1 + qv)*ds/dt.  UW does the same to its vapour (multFrc twice, module_bl_camuwpbl_driver.F: +0.9%),
    and MYJ, QNSE and GFS return dq/(1 - q)**2, which closes nothing: the same rate closes them.  GFS's layer masses leave
    the vapour out of the density and its surface fluxes enter with the ground's density, not the layer's
    (module_bl_gfs.F:383 and :280): closed, both are the layer's own.

``GPUWM_PBL_AIR_DENSITY`` (:func:`air_density_applies`)
    EEPS and ACM2 mix with the thickness of a layer in metres and leave the density of the air out
    (module_bl_eepsilon.F:931-1010, module_bl_acm.F): they conserve sum(dz*c), not sum(rho*dz*c), so what an updraft
    carries from dense air to thin air loses mass on the way.  Mixing a 1.5 km deep layer creates or destroys heat and
    water by up to the 14% its density changes.  Closed, each flux carries the density of its face and each layer its
    own mass, as in YSU, MYNN and BouLac's diffusion, and EEPS returns its water on the dry air (its q/(1 - q) counted
    the moist mass twice).  TEMF has no density either, and gives each layer the thickness of the layer below
    (module_bl_temf.F:512-516 and the calls at :1056-1076: 0.75 of the first layer's own), so a column took up a third more
    heat and water than the ground gave; closed, its four solves run on each layer's mass, and the change of
    theta follows from the changes of theta_l and cloud (WRF's way back, :1181-1218, is not the inverse of its way in,
    :487-490: 35 W/m2 on a cloudy column).  MRF (module_bl_mrf.F:1046-1201) and SASE are two more such schemes; in SASE
    (woof.core.sase, ``air``) a column lost 4% to 10% less wind than the stress at the ground takes, and gained some
    under a low jet.

``GPUWM_BOULAC_COLUMN_HEAT`` (:func:`boulac_heat_applies`)
    BouLac adds the divergence of its counter-gradient heat flux K*gamma from the second level up
    (module_bl_boulac.F:403-407): the flux enters level 2 from below and never leaves level 1, so every convective
    column is heated by rho*cp*K*gamma of that face, a tenth to a fifth of the surface heat flux.  Closed, the flux
    leaves the lowest layer and carries the air density, as the diffusive flux does.  The scheme also holds the top level
    of the model and lets the flux under it leave the column (:716-744); closed, that face carries nothing.

``GPUWM_KEPS_COLUMN_HEAT`` (:func:`keps_heat_applies`)
    k-epsilon does the same with the counter-gradient flux of its potential-energy equation (module_bl_keps.F:1165-1171
    sets the divergence of the lowest layer to zero) and with the top level (:547-624: 74 W/m2 left a night column at a 300 s
    step).  Closed in the same way.

``WOOF_TKE_VAPOUR_FLUX`` (:func:`tke_buoyancy_flux`)
    The prognostic subgrid energy of ``km_opt = 2`` takes its buoyancy from the virtual temperature at every face (BN2)
    but at the ground, where WRF counts the heat flux alone (module_diffusion_em.F:6340-6365).  Water vapour is light:
    evaporation adds 0.61*theta*QFX/rho to the flux of virtual temperature, which over a warm sea is as much as the heat
    flux gives.  Closed, the ground's flux counts both.  The constant-flux arms (``isfflx`` 0 and 2) stay WRF's.

``WOOF_WIND_AIR_DENSITY`` (:func:`wind_air_density_applies`)
    WRF's Fitch wind farm gives each turbine the power of its table, drawn at 1.225 kg/m3, in any air
    (module_wind_fitch.F, dragcof): 20% too much below the rated wind where the air is 1.02 kg/m3.  Closed, the table is
    read at the wind of equal power in the model's air (IEC 61400-12-1), as the inventory's curves are.
"""
from __future__ import annotations

import os

LAND_HEAT_ENV = "WOOF_PBL_LAND_HEAT"
COLUMN_WATER_ENV = "GPUWM_PBL_COLUMN_WATER"
AIR_DENSITY_ENV = "GPUWM_PBL_AIR_DENSITY"
BOULAC_HEAT_ENV = "GPUWM_BOULAC_COLUMN_HEAT"
TKE_VAPOUR_ENV = "WOOF_TKE_VAPOUR_FLUX"
WIND_AIR_ENV = "WOOF_WIND_AIR_DENSITY"
KEPS_HEAT_ENV = "GPUWM_KEPS_COLUMN_HEAT"
SURFACE_FLUX_ENV = "GPUWM_PBL_SURFACE_FLUX"
GFS_MAVAIL_ENV = "WOOF_GFS_SFCLAY_MAVAIL"
#: Every variable of the boundary-layer schemes' budgets.
ENVS = (LAND_HEAT_ENV, COLUMN_WATER_ENV, AIR_DENSITY_ENV, BOULAC_HEAT_ENV, KEPS_HEAT_ENV, SURFACE_FLUX_ENV,
        GFS_MAVAIL_ENV)
LAND_HEAT_SLOT = "pbl_land_heat_flux"

#: ``sf_surface_physics`` whose own surface balance gives up HFX in W/m2: the slab, Noah, Noah-MP, Pleim-Xiu and SSiB.
ENERGY_FLUX_LAND = (1, 2, 4, 7, 8)

#: ``bl_pbl_physics`` that take HFX/(rho*cp) as a flux of potential temperature: YSU, QNSE, MYNN, ACM2, BouLac, TEMF,
#: Shin-Hong, EEPS, k-epsilon, SASE.
THETA_FLUX_SCHEMES = (1, 4, 5, 7, 8, 10, 11, 16, 17, 900)

#: Water above this height (m) is no sea, whatever the lake mask says.
SEA_TOP = 50.0

#: The land scheme that publishes HFX as a flux of potential temperature: RUC.
THETA_FLUX_LAND = (3,)

#: ``bl_pbl_physics`` that take HFX as energy: GFS, UW, GBM, MRF and SA-TKE-EDMF.
ENERGY_FLUX_SCHEMES = (3, 9, 12, 99, 901)

#: MYJ, GFS and QNSE return their water on the dry air inside their kernels.
KERNEL_WATER_SCHEMES = (2, 3, 4)

#: MYJ and QNSE, whose lowest row takes the published flux only once ``GPUWM_PBL_SURFACE_FLUX`` gives it.
SKIN_VALUE_SCHEMES = (2, 4)
TEMF = 10

#: ``bl_pbl_physics`` -> the layer mass its water solve conserves: ``"p8w"`` the difference of the interface pressures
#: (YSU, Shin-Hong), ``"rho"`` the density (1 + qv)/alt times the depth (BouLac, k-epsilon, and ACM2 once it has a
#: density), ``"loaded"`` the density with the weight of the cloud water in it (GBM, module_bl_gbmpbl.F's tvx).
#: ``"content"`` (SA-TKE-EDMF, GFS v17's scheme) mixes contents of the moist air and comes back through s/(1 - s).
#: ``"twice"`` (UW) multiplies its vapour rate by 1 + qv twice.
MOIST_MASS_SCHEMES = {1: "p8w", 11: "p8w", 8: "rho", 12: "loaded", 901: "content", 7: "rho", 17: "rho", 9: "twice", 99: "p8w"}

#: ACM2, TEMF, EEPS, MRF and SASE (its wind and subgrid energy too), which conserve with no mass at all until ``GPUWM_PBL_AIR_DENSITY`` gives them the
#: density.
NO_DENSITY_SCHEMES = (7, 10, 16, 99, 900)


def _on(env: str, cfg) -> bool:
    """On in a fast run through one of WOOF-ArWen's doors, off in strict and exact runs and on the adjoint's tape."""
    from woof import correct_mode
    from woof.core import regional_speed

    raw = os.environ.get(env, "").strip()
    exact = regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
    if raw not in ("", "0", "1"):
        raise ValueError(f"{env} takes 1 or 0, got {raw!r}")
    if raw == "1" and exact:
        raise ValueError(f"{env}=1 is refused under strict numerics and WRF-exact: those runs are WRF word for word")
    if raw:
        return raw == "1"
    if not os.environ.get(regional_speed.FAST_DEFAULTS_ENV, "").strip("0 "):
        return False
    return not (exact or regional_speed._adjoint_attached()
                or correct_mode.resolution_of(cfg).mode == correct_mode.PHYSICS_MODE_EXACT)


def _mixing_takes_hfx(cfg) -> bool:
    """No boundary-layer scheme and WRF's vertical_diffusion_2 (or km_opt = 5's implicit solve) reading HFX."""
    return (int(cfg.bl_pbl_physics) == 0 and int(getattr(cfg, "diff_opt", 0)) == 2
            and int(getattr(cfg, "isfflx", 1)) == 1)


def land_heat_applies(cfg) -> bool:
    scheme = int(cfg.bl_pbl_physics)
    energy = int(cfg.sf_surface_physics) in ENERGY_FLUX_LAND or _lake_model(cfg)
    if scheme in SKIN_VALUE_SCHEMES:
        reads = energy and surface_flux_applies(cfg)
    else:
        reads = (scheme == TEMF or scheme in ENERGY_FLUX_SCHEMES
                 or energy and (scheme in THETA_FLUX_SCHEMES or _mixing_takes_hfx(cfg)))
    return reads and _on(LAND_HEAT_ENV, cfg)


def _land_gives_theta(cfg) -> bool:
    """RUC's flux of potential temperature under a scheme that takes energy."""
    return int(cfg.sf_surface_physics) in THETA_FLUX_LAND and int(cfg.bl_pbl_physics) in ENERGY_FLUX_SCHEMES


def _lake_model(cfg) -> bool:
    """The lake model writes W/m2 on its columns beside any land scheme (rho*cp*(tground - thm)/rah)."""
    return int(getattr(cfg, "sf_lake_physics", 0) or 0) == 1


def ocean_heat_applies(cfg) -> bool:
    """An ocean model under a surface layer whose flux over water is one of potential temperature."""
    return (int(getattr(cfg, "sf_ocean_physics", 0) or 0) != 0 and int(cfg.bl_pbl_physics) != TEMF
            and _on(LAND_HEAT_ENV, cfg))


def surface_flux_applies(cfg) -> bool:
    return int(cfg.bl_pbl_physics) in SKIN_VALUE_SCHEMES and _on(SURFACE_FLUX_ENV, cfg)


def gfs_mavail_applies(cfg) -> bool:
    """The slab or RUC, which read FLQC, under the GFS surface layer."""
    return (int(cfg.sf_sfclay_physics) == 3 and int(cfg.sf_surface_physics) in (1, 3)) and _on(GFS_MAVAIL_ENV, cfg)


def gfs_moisture_exchange(cfg, fields) -> None:
    """FLQC times MAVAIL over land, in place, as the other surface layers publish it."""
    if gfs_mavail_applies(cfg):
        _AVAILABLE(fields["mavail"], fields["xland"], fields["flqc"])


def column_water_in_kernel(cfg) -> bool:
    """MYJ, GFS and QNSE return their water on the dry air themselves (QNSE's mass flux already does)."""
    return int(cfg.bl_pbl_physics) in KERNEL_WATER_SCHEMES and _on(COLUMN_WATER_ENV, cfg)


def column_water_applies(cfg) -> bool:
    scheme = int(cfg.bl_pbl_physics)
    return (scheme in MOIST_MASS_SCHEMES and _on(COLUMN_WATER_ENV, cfg)
            and (scheme not in NO_DENSITY_SCHEMES or air_density_applies(cfg)))


def air_density_applies(cfg) -> bool:
    return int(cfg.bl_pbl_physics) in NO_DENSITY_SCHEMES and _on(AIR_DENSITY_ENV, cfg)


def wind_air_density_applies(cfg) -> bool:
    return _on(WIND_AIR_ENV, cfg)


def boulac_heat_applies(cfg) -> bool:
    return int(cfg.bl_pbl_physics) == 8 and _on(BOULAC_HEAT_ENV, cfg)


def keps_heat_applies(cfg) -> bool:
    return int(cfg.bl_pbl_physics) == 17 and _on(KEPS_HEAT_ENV, cfg)


class _Elementwise:
    """An elementwise kernel made at its first call, so that planning reads this module without CuPy."""

    def __init__(self, *spec):
        self._spec, self._kernel = spec, None

    def __call__(self, *args):
        if self._kernel is None:
            import cupy as cp
            self._kernel = cp.ElementwiseKernel(*self._spec)
        return self._kernel(*args)


_LAND_HEAT = _Elementwise(
    "float32 hfx, float32 xland, float32 psfc, float32 lakemask, float32 ht, "
    "int32 modelled, int32 land, int32 water, int32 inland, int32 lakes, float32 sea_top", "float32 out",
    """const bool lake = lakemask > 0.5f;
       const int power = modelled && lake ? lakes : (xland < 1.5f ? land : (lake || ht > sea_top ? inland : water));
       out = power == 0 ? hfx : hfx * powf(1.0e5f / psfc, power * (2.0f / 7.0f));""",
    "gpuwm_pbl_land_heat_flux")

_AVAILABLE = _Elementwise("float32 mavail, float32 xland", "float32 flqc", "if (xland < 1.5f) flqc *= mavail;",
                                  "gpuwm_gfs_sfclay_mavail")

_DRY_P8W = _Elementwise(
    "float32 below, float32 above, float32 c1h, float32 mut, float32 c2h, float32 dnw",
    "float32 dqv, float32 dqc, float32 dqi",
    """const float moist_over_dry = (below - above) / (-dnw * (c1h * mut + c2h));
       dqv *= moist_over_dry; dqc *= moist_over_dry; dqi *= moist_over_dry;""", "gpuwm_pbl_dry_mass_p8w")

_DRY_RHO = _Elementwise(
    "float32 qv", "float32 dqv, float32 dqc, float32 dqi",
    "const float moist_over_dry = 1.0f + qv; dqv *= moist_over_dry; dqc *= moist_over_dry; dqi *= moist_over_dry;",
    "gpuwm_pbl_dry_mass_rho")

# GBM's air has the density p/(R*T*(1 + 0.608 qv - qc)), its dry part p/(R*T*(1 + 1.608 qv)).
_DRY_LOADED = _Elementwise(
    "float32 qv, float32 qc", "float32 dqv, float32 dqc, float32 dqi",
    """const float moist_over_dry = (1.0f + 1.60779f * qv) / (1.0f + 0.60779f * qv - qc);
       dqv *= moist_over_dry; dqc *= moist_over_dry; dqi *= moist_over_dry;""", "gpuwm_pbl_dry_mass_loaded")

_VAPOUR_TWICE = _Elementwise("float32 qv", "float32 dqv", "dqv /= 1.0f + qv;", "gpuwm_pbl_vapour_twice")

_CONTENT_VAPOUR = _Elementwise(
    "float32 qv, float32 dt", "float32 rate", "rate /= 1.0f + (qv + dt * rate);", "gpuwm_pbl_content_vapour")

# With r = (1 + qv)/(1 + qv_new) and q_new the returned ratio, r*q_new - q = dt*(rate*r - q*vapour), and
# r = 1 - dt*vapour with vapour the corrected rate.
_CONTENT_OTHER = _Elementwise(
    "float32 q, float32 vapour, float32 dt", "float32 rate",
    "rate = rate * (1.0f - dt * vapour) - q * vapour;", "gpuwm_pbl_content_other")


_TKE_BUOYANCY = _Elementwise(
    "float32 hfx, float32 qfx, float32 theta, float32 qv", "float32 out",
    # The kernel divides by cp_moist*rho.
    "out = hfx + 0.61f * theta * (1004.5f * (1.0f + 0.8f * qv)) * qfx;",
    "gpuwm_tke_surface_buoyancy")


def tke_buoyancy_flux(state, cfg, fields, hfx, *, time_t: bool):
    """The HFX wrf_tke_rhs makes its surface buoyancy from, with the vapour's part in a fast run."""
    if ("qfx" not in fields or getattr(state, "qv", None) is None or int(cfg.isfflx) != 1
            or not _on(TKE_VAPOUR_ENV, cfg)):
        return hfx
    theta = (state.thp0 if time_t else state.thp)[0] + state.thb[0]
    return _TKE_BUOYANCY(hfx, fields["qfx"], theta, (state.qv0 if time_t else state.qv)[0])


_MASS_COORDINATES = _Elementwise(
    "float32 kv, float32 dz, float32 rho, float32 qv, float32 rho1",
    "float32 k_heat, float32 thick_heat, float32 k_water, float32 thick_water",
    """const float moist = rho / rho1, dry = moist / (1.0f + qv);
       k_heat = kv * moist * moist; thick_heat = dz * moist; k_water = kv * moist * dry; thick_water = dz * dry;""",
    "gpuwm_pbl_mass_coordinates")


def mass_coordinates(kv, dz, rho, qv, rho1):
    """(K, thickness) for heat and for water that make a solve in metres with one density rho1 conserve mass.

    A layer is as thick as its air at the density rho1 (its dry air, for water), and K carries the square of the density
    ratio, so that rho1*K*dc/dz over those thicknesses is the flux rho*K*dc/dz."""
    return _MASS_COORDINATES(kv, dz, rho, qv, rho1[None])


def land_heat_plane(state, hfx):
    """The plane the corrected flux is written to: one per state, the same array every step."""
    return state.scratch(hfx.shape, "pbl_land_heat_flux")      # LAND_HEAT_SLOT, spelled for the scratch census


def land_heat_flux(cfg, hfx, xland, lakemask, psfc, out, ht=None):
    """HFX as the scheme reads it.  One that diffuses potential temperature needs HFX/pi_s where HFX was written in W/m2 (by
    the land scheme, by the lake model, and over water by TEMF's surface layer); one that takes energy needs pi_s*HFX
    over RUC land, over lakes and over water above SEA_TOP (``ht``, m); HFX elsewhere.

    ``xland`` and ``lakemask`` may be one member's plane under several members' stacked rows (woof.ensemble.batch_physics)."""
    # The power of 1/pi_s over land, over the sea, over water inland and over the lake model's columns.
    if int(cfg.bl_pbl_physics) in ENERGY_FLUX_SCHEMES:
        powers = (-int(_land_gives_theta(cfg)), 0, -1, 0)
    else:
        water = int(int(cfg.bl_pbl_physics) == TEMF)
        powers = (int(int(cfg.sf_surface_physics) in ENERGY_FLUX_LAND), water, water, 1)
    return _scaled_flux(cfg, hfx, xland, lakemask, psfc, ht, powers, out)


def _scaled_flux(cfg, hfx, xland, lakemask, psfc, ht, powers, out):
    lake, ht = (0.0 if a is None else a for a in (lakemask, ht))
    masks = [mask for mask in (xland, lake, ht) if hasattr(mask, "shape")]
    if any(mask.shape != hfx.shape for mask in masks):
        members = (-1, *next(mask.shape for mask in masks if mask.shape != hfx.shape))
        xland, lake, ht = (mask.reshape(members) if hasattr(mask, "shape") else mask for mask in (xland, lake, ht))
        _LAND_HEAT(hfx.reshape(members), xland, psfc.reshape(members), lake, ht, int(_lake_model(cfg)), *powers, SEA_TOP,
                   out.reshape(members))
        return out
    return _LAND_HEAT(hfx, xland, psfc, lake, ht, int(_lake_model(cfg)), *powers, SEA_TOP, out)


def ocean_heat_flux(state, cfg, fields, psfc):
    """The heat an ocean model gives up: what the air takes, pi_s*HFX, on lakes and on water above SEA_TOP; HFX on the sea and
    where the lake model wrote W/m2.  The plane is the boundary layer's, which writes it anew after the ocean's step."""
    hfx = fields["hfx"]
    if not ocean_heat_applies(cfg):
        return hfx
    return _scaled_flux(cfg, hfx, fields["xland"], fields.get("lakemask"), psfc, getattr(state, "ht", None),
                        (0, 0, -1, 0), land_heat_plane(state, hfx))


def mixing_heat_flux(state, cfg, fields):
    """The surface heat flux of a run with no boundary-layer scheme, as the vertical mixing reads it each step."""
    hfx = fields["hfx"]
    if not (_mixing_takes_hfx(cfg) and land_heat_applies(cfg)):
        return hfx
    return land_heat_flux(cfg, hfx, fields["xland"], fields["lakemask"], fields["psfc"], land_heat_plane(state, hfx))


def dry_mass_rates(cfg, state, atmosphere, rates, dt: float) -> None:
    """Scale the scheme's water rates in place, so that coupling with the dry mass moves the water the scheme moved."""
    import cupy as cp
    mass = MOIST_MASS_SCHEMES[int(cfg.bl_pbl_physics)]
    if mass == "twice":
        _VAPOUR_TWICE(atmosphere["qv"], rates["dqv"])
        return
    if mass == "content":
        step, vapour = cp.float32(dt), rates["dqv"]
        _CONTENT_VAPOUR(atmosphere["qv"], step, vapour)
        for key, rate in rates.items():
            name = key[2:] if key.startswith("d_") else key[1:]
            held = getattr(state, name, None) if key.startswith("d_") or key in ("dqc", "dqr", "dqi") else None
            if held is not None:
                _CONTENT_OTHER(held, vapour, step, rate)
        return
    ice = rates.get("dqi")
    water = (rates["dqv"], rates["dqc"], cp.zeros_like(rates["dqc"]) if ice is None else ice)
    # The MPAS column seam couples over rho_dry*dz and has no dnw; there the moist layer over the dry one is 1 + qv.
    if mass == "loaded":
        _DRY_LOADED(atmosphere["qv"], atmosphere["qc"], *water)
    elif mass == "p8w" and getattr(state, "dnw", None) is not None:
        p8w = atmosphere["p_interface"]
        _DRY_P8W(p8w[:-1], p8w[1:], state.c1h[:, None, None], state.total_mu()[None], state.c2h[:, None, None],
                 state.dnw[:, None, None], *water)
    else:
        _DRY_RHO(atmosphere["qv"], *water)
