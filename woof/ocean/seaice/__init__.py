"""GPU thermodynamic sea ice with a prescribed ocean heat boundary.

Original implementation of the zero-heat-capacity ice/snow column equations.
No Icepack code is included. See README.md for equations and scope.
"""
from pathlib import Path
import numpy as np
from woof.core.device_cache import cuda_cache
from contextvars import ContextVar

#: True while a caller builds a domain holding ocean ice in row slabs
#: (woof.ingest.prepared_store): :func:`initialize` then activates on every
#: slab, as it activates on every column of a domain built whole.  Breakage it
#: prevents: the HiresW Alaska row (1385 x 1133, 19 preparation slabs) died in
#: preparation with "slab 12 produced carrier 'fields/ice_concentration_change'
#: that slab 0 did not; the manifest is not slab-invariant" (2.9.12, 2026-11-06):
#: slab 0 (no ice) left the model off, the Arctic slabs turned it on.
DOMAIN_OCEAN_ICE = ContextVar("seaice_domain_ocean_ice", default=False)
#: A list while a prepared store is built with DOMAIN_OCEAN_ICE set from its
#: pre-scan (woof.ingest.prepared_store.store_from_prepared_cache): each
#: initialize() that finds ocean ice in its own columns appends True, so the
#: build can tell a pre-scan that saw ice no slab holds.
OCEAN_ICE_SEEN = ContextVar("seaice_ocean_ice_seen", default=None)

STATE = ("ice_volume", "ice_snow_mass", "ice_skin", "ice_ocean_mask",
         "ice_rain", "ice_snowfall", "ice_growth", "ice_melt",
         "ice_energy", "ice_energy_error", "ice_ocean_exchange", "ice_ocean_heat", "ice_thickness_change",
         "ice_concentration_change", "ice_ocean_owed", "ice_ocean_coupled")
OUTPUT = {"ice_thickness_change": ("ICETHICKCHANGE", "m"),
          "ice_concentration_change": ("ICECONCCHANGE", "1"),
          "ice_volume": ("ICEVOLUME", "m"),
          "ice_snow_mass": ("ICESNOWMASS", "kg m-2"),
          "ice_skin": ("ICETSK", "K"),
          "ice_growth": ("ICEGROWTH", "m"),
          "ice_melt": ("ICEMELT", "m"),
          "ice_energy": ("ICEENERGY", "J m-2"),
          "ice_energy_error": ("ICEENERGYERROR", "J m-2"),
          "ice_ocean_exchange": ("ICEOCEANEXCHANGE", "J m-2"),
          "ice_thickness": ("ICETHICK", "m"),
          "ice_snow_depth": ("ICESNOWDEPTH", "m")}

@cuda_cache(maxsize=8)
def _module():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    source = Path(__file__).with_name("thermodynamics.cu").read_text(encoding="utf-8")
    from woof.core.landuse import WATER_ALBEDO
    options = ("-std=c++17", f"-DWATER_ALBEDO={WATER_ALBEDO}f")
    mod = cp.RawModule(code=source, options=options)
    record_module("seaice_thermodynamics", source=source, options=options, module=mod)
    return mod

def validate(cfg):
    from woof.config import validate_seaice_parameters
    validate_seaice_parameters(cfg)

def _launch(name, fields, names, scalars=(), integers=()):
    shape = fields["tsk"].shape
    arrays = []
    for key in names:
        a = fields[key]
        if a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"sea ice {key} requires contiguous float32 {shape}")
        arrays.append(a)
    n = fields["tsk"].size
    _module().get_function(name)(((n+127)//128,), (128,),
        (*arrays, *(np.float32(x) for x in scalars), *(np.int32(x) for x in integers), np.int32(n)))

_SAID = set()


def activation_line(columns: int, cfg, *, thickness_given: bool, mean=None, without: int = 0) -> str:
    """The one line a forecast prints when the sea-ice model switches itself on.

    ``mean`` is the mean of the source's own thickness, ``without`` the columns where the source has none.
    """
    if mean is not None:
        start = f"at the source's own thickness, {mean:.2f} m on average"
        if without:
            start += f" ({without:,} columns without one at {cfg.seaice_initial_thickness:g} m)"
    else:
        start = ("their thickness from the start" if thickness_given else
                 f"{cfg.seaice_initial_thickness:g} m thick everywhere "
                 "(seaice_initial_thickness; the start holds no thickness)")
    return (f"sea ice: {columns:,} ocean-ice columns grow and melt in woof's "
            f"sea-ice model, which WRF does not have, starting {start}; "
            "seaice_prognostic = false keeps the ice as the start gives it, "
            "as WRF does (an imported WRF setup has it off)")


#: m.  A source's thickness starts the ice between these, the bounds GFS's own ice model keeps its ice in (himin and
#: himax of woof/core/kernels/gfs_sice_ocean.cu).  At the edge of the pack a file on a latitude-longitude grid holds
#: means of ice and open water down to 1 cm, which is not the thickness of the ice there.
THICKNESS_BOUNDS_M = (0.1, 8.0)
#: The start thickness a run that names none has, and the only one that gives way to the source's own.
DEFAULT_THICKNESS_M = 1.0


def start_thickness(source, shape, cfg):
    """``(thickness, has)`` on the device: the source's own where it has one, ``seaice_initial_thickness`` elsewhere.

    None with nothing to take: no source thickness, or a run that sets ``seaice_initial_thickness`` itself.
    """
    import cupy as cp
    if source is None or float(cfg.seaice_initial_thickness) != DEFAULT_THICKNESS_M:
        return None
    source = cp.broadcast_to(cp.asarray(source, dtype=cp.float32), shape)
    has = cp.isfinite(source) & (source > 0)
    low, high = (cp.float32(bound) for bound in THICKNESS_BOUNDS_M)
    return cp.ascontiguousarray(cp.where(has, cp.clip(source, low, high),
                                         cp.float32(cfg.seaice_initial_thickness))), has


def initialize(fields, cfg, source_thickness=None):
    """Activate by default only on a domain containing ocean ice.

    ``source_thickness`` (m, 0 where there is none) is the start's own sea-ice thickness (:func:`start_thickness`).
    THE BREAKAGE THIS PREVENTS: every run started its ice 1 m thick, so the new ice of Hudson Bay (0.27 m in GFS on 22
    December 2025) had a surface 1.5 K colder than in GFS's own forecast over 12 h; from GFS's thickness, 0.3 K.

    All state is in the existing restart field dictionary. A checkpoint restore
    overwrites this cold seed before any integration. Thickness is a declared
    prior unless supplied in fields['ice_thickness']; it is never called an
    observed thickness. Lake columns retain their existing lake owner.
    """
    import cupy as cp
    validate(cfg)
    from woof.core.noah_fractional_seaice import prescribed
    if prescribed(cfg):
        return
    if not cfg.seaice_prognostic or not cfg.sf_surface_physics:
        return
    mask = ((fields["xice"] > 0) & (fields["lakemask"] < .5))
    has_ocean_ice = bool(cp.any(mask))
    seen = OCEAN_ICE_SEEN.get()
    if seen is not None and has_ocean_ice:
        seen.append(True)
    if not has_ocean_ice and not DOMAIN_OCEAN_ICE.get():
        return
    taken = (None if "ice_thickness" in fields else
             start_thickness(source_thickness, fields["tsk"].shape, cfg))
    if has_ocean_ice and seen is None:
        key = (fields["tsk"].shape, float(cfg.seaice_initial_thickness))
        if key not in _SAID:
            _SAID.add(key)
            columns, mean, without = int(cp.count_nonzero(mask)), None, 0
            if taken is not None and bool(cp.any(mask & taken[1])):
                without = columns - int(cp.count_nonzero(mask & taken[1]))
                mean = float(taken[0][mask & taken[1]].mean())
            print(activation_line(columns, cfg, thickness_given="ice_thickness" in fields,
                                  mean=mean, without=without), flush=True)
    for key in STATE:
        fields[key] = cp.zeros_like(fields["tsk"])
    if taken is not None:
        fields["ice_thickness"] = taken[0]
    for key, prior in (("ice_thickness", cfg.seaice_initial_thickness),
                       ("ice_snow_depth", 0)):
        if key not in fields:
            fields[key] = cp.full_like(fields["tsk"], prior)
    invalid = (~cp.isfinite(fields["ice_thickness"]) | (fields["ice_thickness"] <= 0)) & mask
    if bool(cp.any(invalid)):
        raise ValueError("sea ice thickness must be finite and positive over initial ocean ice")
    _launch("ice_initialize", fields,
        ("xice", "xland", "lakemask", "snow", "tsk", "sst", "ice_thickness",
         "ice_snow_depth", "ice_volume", "ice_snow_mass", "ice_skin",
         "ice_ocean_mask"))

COLD_SEEDED = frozenset(STATE) | {"ice_thickness", "ice_snow_depth"}


def prime_like(fields, domain_fields):
    """Give a tile buffer the ice carriers its domain holds; returns their names.

    :func:`initialize` activates the model only on a domain containing ocean
    ice, so the carriers are a property of the DOMAIN's data.  A tile buffer
    is built on neutral geography with no ice, so it never activated, and a
    streamed domain whose state holds them was refused at attach ("missing
    on tile ['fields/ice_concentration_change', ...]"; X12: the 5 km CONUS
    WRF-input door, whose namelist import leaves ``seaice_prognostic`` on,
    with ocean ice in the domain).  Zeros are enough: every carrier is
    gathered from the store before the buffer serves a tile, and every kernel
    here is column-local, so a tile steps its columns exactly as the domain.
    """
    import cupy as cp
    if "ice_volume" not in domain_fields or "ice_volume" in fields:
        return ()
    primed = []
    for key in sorted(COLD_SEEDED):
        if key in domain_fields and key not in fields:
            fields[key] = cp.zeros_like(fields["tsk"])
            primed.append(f"fields/{key}")
    return tuple(primed)


def cold_seed_in_place(fields, cfg, absent):
    """Seed an existing ice column in place, as :func:`initialize` seeds it.

    For a warm start from a WRF restart, which carries no state of this
    model: ``absent`` names the carriers the restart could not fill.  The
    arrays are the driver's own (bound into its checkpoint manifest), so
    they are written in place, never replaced.
    """
    if "ice_volume" not in fields:
        return
    for key in STATE:
        if key in absent:
            fields[key][...] = 0
    if "ice_thickness" in absent:
        fields["ice_thickness"][...] = cfg.seaice_initial_thickness
    if "ice_snow_depth" in absent:
        fields["ice_snow_depth"][...] = 0
    _launch("ice_initialize", fields,
        ("xice", "xland", "lakemask", "snow", "tsk", "sst", "ice_thickness",
         "ice_snow_depth", "ice_volume", "ice_snow_mass", "ice_skin",
         "ice_ocean_mask"))


def capture_precipitation(driver, atmosphere):
    f = driver.fields
    if "ice_volume" not in f:
        return
    from woof.core.physics import microphysics_scheme_sr_available
    ratio = driver.microphysics.sr if microphysics_scheme_sr_available(driver.mp_physics) else f["sr"]
    forcing = dict(f, ice_pending=driver._pending_rainbl,
                   ice_air=atmosphere["temperature"][0], ice_ratio=ratio)
    _launch("ice_precipitation", forcing,
        ("rainbl", "ice_pending", "ice_air", "ice_ratio", "ice_rain", "ice_snowfall"))

#: ISWATER of each land-use dataset (WRF LANDUSE.TBL / VEGPARM.TBL), for the
#: Noah land surface, whose parameters name the dataset but not the category.
LANDUSE_ISWATER = {"USGS": 16, "USGS-RUC": 16, "MODIFIED_IGBP_MODIS_NOAH": 17,
                   "MODI-RUC": 17, "NLCD40": 17}


def class_identity(driver, cfg):
    """``(xice_threshold, iswater)`` of the land surface that classifies XICE.

    The threshold is the one the land surface's own classification uses, so a
    column this model takes below it is the column that surface would
    otherwise call land. ``None`` for a land surface with no ISICE land-ice
    branch to misroute (slab, PX, SSiB): nothing reads the category there.
    """
    nmp = getattr(driver, "noahmp_params", None)
    if nmp is not None:
        return float(nmp.xice_threshold), int(nmp.land_use.iswater)
    ruc = getattr(driver, "ruc_params", None)
    if ruc is not None:
        iswater = (ruc.iswater if ruc.iswater is not None
                   else LANDUSE_ISWATER[ruc.vegetation.name])
        return float(ruc.xice_threshold), int(iswater)
    noah = getattr(driver, "noah_params", None)
    if noah is not None and getattr(noah, "lutype", None) in LANDUSE_ISWATER:
        return (0.02 if cfg.fractional_seaice else 0.5), LANDUSE_ISWATER[noah.lutype]
    return None


_CROSSING_2D = ("xland", "vegfra", "tmn", "snow", "snowc", "snowh",
                "albedo", "albbck", "emiss", "embck")


def convert_melt_crossings(driver, identity, before):
    """WRF's class change for every column ice_step just melted across the threshold.

    module_surface_driver.F:1761-1781 (WRF v4.6.1): a sea-ice point
    (XLAND < 1.5) whose XICE falls below XICE_THRESHOLD turns into a water
    point (XLAND 2, ISWATER, soil 14, no snow, water albedo and emissivity,
    TMN and soil temperature from SST, saturated soil). WRF meets the
    crossing only when its sea-ice analysis updates; this model moves XICE
    every step, so the same rule runs after each step. Native never runs the
    land-ice column on a former sea-ice point.

    THE BREAKAGE THIS PREVENTS: the land surface classifies by XICE first, so
    a melted column that kept its sea-ice categories (XLAND 1, ISICE) became
    a glacier column and ran NOAHMP_GLACIER from a sea-ice column's state
    (SH2O 1, no glacier snow) while this model went on writing the same
    column's SNOW and SNOWH over the glacier's own snow layers; the column's
    water balance failed (GlacierBalanceError code 4) and stopped the
    forecast (global 30 km L127 tempo_edmf, step 428 of 720).

    ``identity`` is :func:`class_identity`'s pair; ``before`` is XICE as
    ice_step found it. One launch, no host read. A step with no crossing
    writes nothing.
    """
    threshold, iswater = identity
    f = driver.fields
    shape = f["tsk"].shape
    spare = None
    planes = []
    for key in _CROSSING_2D:
        a = f.get(key)
        if a is None and key in ("snowc", "albbck", "embck", "vegfra"):
            if spare is None:
                spare = _crossing_spare(driver, f["tsk"])
            a = spare
        if a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"sea ice crossing {key} requires contiguous float32 {shape}")
        planes.append(a)
    categories = []
    for key in ("ivgtyp", "isltyp"):
        a = f[key]
        if a.shape != shape or a.dtype != np.int32 or not a.flags.c_contiguous:
            raise ValueError(f"sea ice crossing {key} requires contiguous int32 {shape}")
        categories.append(a)
    soil = []
    nsoil = int(f["tslb"].shape[0])
    for key in ("tslb", "smois", "sh2o"):
        a = f[key]
        if (a.shape != (nsoil, *shape) or a.dtype != np.float32
                or not a.flags.c_contiguous):
            raise ValueError(f"sea ice crossing {key} requires contiguous float32 {(nsoil, *shape)}")
        soil.append(a)
    xland, vegfra, tmn, snow, snowc, snowh, albedo, albbck, emiss, embck = planes
    n = f["tsk"].size
    _module().get_function("ice_class_crossing")(((n+127)//128,), (128,),
        (before, f["xice"], xland, *categories, vegfra, tmn, snow, snowc, snowh,
         albedo, albbck, emiss, embck, *soil, f["sst"],
         np.float32(threshold), np.int32(iswater), np.int32(nsoil), np.int32(n)))


def _crossing_spare(driver, like):
    """A write-only plane for a carrier this field dictionary does not hold."""
    import cupy as cp
    spare = getattr(driver, "_seaice_crossing_spare", None)
    if spare is None or spare.shape != like.shape:
        spare = cp.empty_like(like)
        driver._seaice_crossing_spare = spare
    return spare


def _xice_before(driver, xice):
    """XICE as ice_step finds it, in a buffer held by the driver (not a field)."""
    import cupy as cp
    held = getattr(driver, "_seaice_xice_before", None)
    if held is None or held.shape != xice.shape:
        held = cp.empty_like(xice)
        driver._seaice_xice_before = held
    held[...] = xice
    return held


#: The sign of GRDFLX over ice, as each land surface writes it over land: Noah and RUC (the default here) count heat
#: that comes up to the surface as positive, Noah-MP (4), Pleim-Xiu (7) and SSiB (8) heat that goes down into the ground.
GROUND_FLUX_SIGN = {4: -1.0, 7: -1.0, 8: -1.0}


def step(driver, atmosphere, cfg):
    """After the LSM and before its energy ledger and PBL consume fluxes."""
    f = driver.fields
    if "ice_volume" not in f:
        return
    identity = class_identity(driver, cfg)
    before = _xice_before(driver, f["xice"]) if identity is not None else None
    # The surface meets the lowest level's air as it arrives there, g/cp warmer for each metre it comes down: the
    # surface layer's CHS is for that difference (Noah's TH2 = SFCTMP + 0.0098*ZLVL).  Without it a neutral layer drew
    # 0.4 to 1.3 W/m2 out of the ice and held the skin 0.06 to 0.13 K too cold.
    air = atmosphere["temperature"][0]
    if "dz" in atmosphere:
        air = air + np.float32(0.5 * 9.81 / 1004.5) * atmosphere["dz"][0]
    forcing = dict(f, ice_air=air, ice_qair=atmosphere["qv"][0])
    _launch("ice_step", forcing,
        ("xice", "ice_volume", "ice_snow_mass", "ice_skin", "ice_ocean_mask",
         "ice_rain", "ice_snowfall", "ice_growth", "ice_melt", "ice_energy",
         "ice_energy_error", "ice_ocean_exchange", "ice_ocean_heat", "ice_ocean_coupled",
         "ice_thickness_change", "ice_concentration_change", "ice_thickness", "ice_snow_depth",
         "tsk", "sst", "ice_air", "ice_qair", "psfc", "chs", "swdown", "glw",
         "hfx", "lh", "qfx", "qsfc", "albedo", "emiss", "snow", "snowh", "znt",
         "grdflx"),
        (driver.bldt_seconds, cfg.seaice_ocean_heat_flux,
         cfg.seaice_new_ice_thickness, GROUND_FLUX_SIGN.get(int(cfg.sf_surface_physics), 1.0)))
    if identity is not None:
        convert_melt_crossings(driver, identity, before)

def history(fields):
    return {external: fields[key] for key, (external, _) in OUTPUT.items()
            if key in fields}

def blend_after_ocean(fields, cfg):
    """TSK after the ocean step, which with sea ice on works on SST: the blend under ice, SST on open water.

    Lakes are the slab ocean's own (as in WRF) where no lake model runs.
    """
    if "ice_volume" in fields:
        lakes = cfg.sf_ocean_physics == 1 and not cfg.sf_lake_physics
        _launch("ice_blend_ocean", fields, ("ice_ocean_mask", "xice", "ice_skin", "sst", "xland", "tsk"), (), (lakes,))


_FREEZE_COLUMN = ("ice_ocean_mask", "xice", "ice_volume", "ice_skin",
                  "ice_thickness", "ice_snow_mass", "ice_snow_depth", "ice_growth",
                  "ice_energy", "ice_energy_error", "ice_ocean_exchange",
                  "ice_thickness_change", "ice_concentration_change", "snow", "snowh",
                  "albedo", "znt", "sst")


def _freeze_pwp(fields, new_ice_thickness, water_capacity, dt):
    """Apply the ice step's ocean heat to the 3D PWP mixed layer and freeze it.

    The 3D PWP owner (sf_ocean_physics=2; the multi-day default through 3.0.1) carries no
    OML ``tml``/``hml`` slab: its mixed layer is the level-major ``om_tmp``
    profile over the layer bottoms ``om_depth`` down to ``om_ml``. Reading the
    OML slab here was KeyError 'tml' at the first surface step of every run of
    48 h or longer with ice on any water the sea-ice model owns.

    Where the ice step set the surface fluxes (``ice_ocean_coupled``: ice
    present before or after it), ``ice_ocean_heat`` (W m-2, into the ocean)
    replaces the atmospheric surface heat, as on the OML route, so the
    ocean-to-ice heat flux leaves the PWP column; the PWP step skips its
    surface heat there. Ice-free water keeps the atmosphere's own fluxes.
    """
    shape = fields["tsk"].shape
    levels = fields["om_tmp"].shape[0]
    arrays = []
    for key in _FREEZE_COLUMN:
        a = fields[key]
        if a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"sea ice {key} requires contiguous float32 {shape}")
        arrays.append(a)
    for key, want in (("om_tmp", (levels, *shape)), ("om_depth", (levels, *shape)),
                      ("om_ml", shape), ("_pwp_land", shape),
                      ("ice_ocean_heat", shape), ("ice_ocean_coupled", shape),
                      ("ice_ocean_owed", shape)):
        a = fields[key]
        if a.shape != want or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"3D PWP {key} requires contiguous float32 {want}")
        arrays.append(a)
    n = fields["tsk"].size
    _module().get_function("ice_ocean_freeze_pwp")(((n+127)//128,), (128,),
        (*arrays, np.float32(new_ice_thickness), np.float32(water_capacity),
         np.float32(dt), np.int32(levels), np.int32(n)))


def seed_pwp_profile(fields):
    """Raise a cold-started 3D PWP profile to Tf where the ice model owns water.

    ``fields`` is the ocean's own view (``tsk`` is the water SST under ice).
    Called by the PWP initialiser only on a cold start and only when this
    model is active; a checkpoint restore brings back the seeded profile.
    """
    if "ice_volume" not in fields or "om_tmp" not in fields:
        return
    shape = fields["tsk"].shape
    levels = fields["om_tmp"].shape[0]
    arrays = []
    for key, want in (("ice_ocean_mask", shape), ("_pwp_land", shape),
                      ("om_tmp", (levels, *shape)), ("om_tini", (levels, *shape)),
                      ("tsk", shape)):
        a = fields[key]
        if a.shape != want or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"3D PWP {key} requires contiguous float32 {want}")
        arrays.append(a)
    n = fields["tsk"].size
    _module().get_function("ice_seed_pwp_profile")(((n+127)//128,), (128,),
        (*arrays, np.int32(levels), np.int32(n)))


def reconcile_ocean(fields, cfg, *, dt=None):
    """After the ocean step: freeze supercooled water into the ice.

    ``dt`` (s) is the surface step the ocean just took. The 3D PWP route needs
    it: there the ice step's ``ice_ocean_heat`` rate is applied here.
    """
    from woof.surface_ocean import ocean_option
    constants = ocean_option(cfg.sf_ocean_physics)["constants"]
    if "ice_volume" in fields:
        capacity = constants["rhowater"]*constants["cwater"]
        if "om_tmp" in fields:
            if dt is None or not dt > 0:
                raise ValueError("reconcile_ocean needs the surface step dt on the 3D PWP route: "
                                 "without it the ice-ocean heat flux would never leave the ocean column")
            _freeze_pwp(fields, cfg.seaice_new_ice_thickness, capacity, dt)
        else:
            _launch("ice_ocean_freeze", fields, (*_FREEZE_COLUMN, "tml", "hml"),
                    (cfg.seaice_new_ice_thickness, capacity))
        blend_after_ocean(fields, cfg)
