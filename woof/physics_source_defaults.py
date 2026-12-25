"""Explicit scheme-generation defaults at named configuration doors."""
from __future__ import annotations

import copy
import functools
import json
from fnmatch import fnmatchcase
from pathlib import Path
import re
import tomllib

REQUEST_DEFAULTS = Path(__file__).with_name("data") / "physics_sources" / "request-defaults.v1.toml"

# Only runtime selectors with no stock-WRF namelist spelling belong
# here. A comment carries their explicit values without adding a WRF key.
PHYSICS_SELECTOR_VALUES = {
    "solar_generation": ("almanac", "wrf_480", "wrf_461"),
    "ysu_version": ("wrf_480", "wrf_461"),
    "shinhong_version": ("wrf_480", "wrf_461"),
    "tempo_version": ("v3.2.5", "v3.0.3"),
    "noahmp_snow_age": ("wrf_470", "wrf_461"),
    "urban_water_balance": ("wrf_480", "wrf_471"),
    "ntu_version": ("wrf_480", "wrf_471"),
    "udm_version": ("wrf_480", "wrf_471"),
    "thompson_version": ("wrf_461", "wrf_39_noaa"),
    "thompson_fork_snow_fall": ("blend", "wrf_39_noaa"),
    "mynn_sfclay_variant": ("wrf_461", "gsl_wrf39"),
    "terrain_clock": ("measured", "pinned", "local_face"),
    "diff_6th_form": ("wrf_461", "noaa_wrf39", "wrf_461_whole_step"),
    "upper_wind_limiter_form": ("wrf_461", "noaa_wrf39"),
    "rrtmg_cloud_optics_form": ("wrf_461", "noaa_wrf39"),
    "bl_mynn_version": ("wrf_461", "wrf_471", "wrf_480", "gsd_41"),
    "bl_mynn_cloud_tendency_form": ("wrf_461", "gsd_41"),

    # ruc_soilprop has no stock-WRF key either. Without an entry here an
    # explicit wrf_461 had no carrier and the route read back the recipe's
    # wrf_45.
    "ruc_soilprop": ("wrf_45", "wrf_461"),
    "ruc_irrigation": ("wrf_461", "wrf_45"),
    "ruc_snow": ("wrf_461", "wrf_45"),
    "ruc_qvg_cold_start": ("wrf", "air"),
    "ruc_2m_diagnostic": ("flux", "log_profile"),
    # The aer_opt = 3 form: the operational fork's (RunConfig default) or
    # WRF 4.6.1's.  No WRF key spells it; a stock namelist imports the
    # stock form and a fork namelist the fork's (woof.namelist_import).
    "rrtmg_aer3_source": ("operational_fork", "wrf_461"),
}
#: Settings the comment also carries, only where WRF's own keys read back as another value.
#: THE BREAKAGE THIS PREVENTS: mp28_aerosol_source = "analysis" alone (without use_rap_aero_icbc, which adds WRF's
#: monthly surface emission) has no WRF spelling, so the HRRR route refused to write its files and advised "auto".
CARRIED_SETTING_VALUES = {
    "mp28_aerosol_source": ("auto", "climatology", "synthetic", "analysis"),
}
_SELECTOR_MARKER = "! gpuwm-physics-selectors-v1:"


def _correction_keys() -> tuple[str, ...]:
    """The correct-mode keys (woof/correct_mode.py) the same comment
    carries, as JSON booleans.  A stock WRF namelist has no spelling for
    them, and from 2.9.0 they default on (correct mode), so without this an
    imported namelist could not select exact mode: a WRF parity arm would
    have compared corrected WSM6/WDM6/New Tiedtke water budgets with WRF's."""
    from woof.correct_mode import CORRECTION_KEYS
    return CORRECTION_KEYS


def exact_mode_selectors() -> dict:
    """The selector settings that name exact mode (every correction key
    false), for a namelist an identity or parity proof writes."""
    return {key: False for key in _correction_keys()}


def _validate_physics_selectors(settings: dict) -> dict:
    if not isinstance(settings, dict):
        raise ValueError("physics selector comment must carry a JSON object")
    corrections = _correction_keys()
    for key, value in settings.items():
        if key in corrections:
            if type(value) is not bool:
                raise ValueError(
                    f"invalid physics selector comment value for {key}: "
                    f"{value!r} (a correct-mode key takes true or false)")
            continue
        allowed = PHYSICS_SELECTOR_VALUES.get(key) or CARRIED_SETTING_VALUES.get(key)
        if allowed is None:
            raise ValueError(f"unknown physics selector comment key {key!r}")
        if type(value) is not str or value not in allowed:
            raise ValueError(f"invalid physics selector comment value for {key}: {value!r}")
    return settings


def read_physics_selector_comment(text: str) -> dict:
    """Read one strictly typed generation comment; ordinary WRF stays empty."""
    markers = [line.strip() for line in text.splitlines()
               if line.strip().startswith("! gpuwm-physics-selectors")]
    if not markers:
        return {}
    if len(markers) != 1:
        raise ValueError("duplicate physics selector comments")
    if not markers[0].startswith(_SELECTOR_MARKER):
        raise ValueError("invalid physics selector comment marker")

    def unique_keys(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"duplicate physics selector comment key {key!r}")
            values[key] = value
        return values

    try:
        settings = json.loads(markers[0][len(_SELECTOR_MARKER):],
                              object_pairs_hook=unique_keys)
    except json.JSONDecodeError as error:
        raise ValueError("invalid JSON in physics selector comment") from error
    if not settings:
        raise ValueError("physics selector comment must carry at least one selector")
    return _validate_physics_selectors(settings)


def with_physics_selector_comment(text: str, settings: dict) -> str:
    """Carry explicit generation values, retaining unmarked default bytes."""
    _validate_physics_selectors(settings)
    if not settings:
        return text
    carried = read_physics_selector_comment(text)
    if carried:
        if carried != settings:
            raise ValueError("conflicting physics selector comment values")
        return text
    return (_SELECTOR_MARKER + " "
            + json.dumps(settings, sort_keys=True, separators=(",", ":"))
            + "\n" + text)


@functools.lru_cache(maxsize=4)
def _request_document(path: str, mtime_ns: int, size: int) -> dict:
    """The request-default table, parsed once per version of the file.

    A plan review asked it about 15,000 times (every suite against every
    source for the help notes and the route blockers), and the parse was
    15 of the 34 s the fit page waited for one HRRR draft.  Keyed on the
    file's modification time and size, so an edited table is read again.
    """
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def _request_defaults(selector: str, value: str | None, *, scope="defaults") -> dict:
    if value is None:
        return {}
    stat = REQUEST_DEFAULTS.stat()
    document = _request_document(str(REQUEST_DEFAULTS), stat.st_mtime_ns, stat.st_size)
    if document.get("schema") != "gpuwm-physics-request-defaults-v1":
        raise ValueError("unknown physics request-default schema")
    selected = {}
    for row in document.get("request", ()):
        if not any(fnmatchcase(value.lower(), pattern)
                   for pattern in row.get(selector, ())):
            continue
        for key, setting in row.get(scope, {}).items():
            if key in selected and selected[key] != setting:
                raise ValueError(f"conflicting physics request default for {key}")
            selected[key] = setting
    # A copy: the parsed table is shared by every later call.
    return copy.deepcopy(selected)


def namelist_physics_defaults(path) -> dict:
    """A named source namelist declares its generation in the table."""
    return _request_defaults("namelist_names", Path(path).name)


def recipe_load_generations(source: str | None) -> dict:
    """The generations a source declares for the load-time fill alone
    (``[request.load_generations]``; see :data:`GENERATION_SELECTORS`)."""
    if source is None:
        return {}
    from woof.source_adapters import get_source_adapter
    return _request_defaults("recipe_sources", get_source_adapter(source).source_id,
                             scope="load_generations")


def recipe_physics_defaults(source: str | None) -> dict:
    """An authored recipe declares its generation; ordinary loads do not."""
    if source is None:
        return {}
    from woof.source_adapters import get_source_adapter
    return _request_defaults("recipe_sources", get_source_adapter(source).source_id)


def suite_physics_defaults(profile: str | None) -> dict:
    """The settings an authoring door writes for a named suite from any
    source (``physics_profiles`` in the request table), else nothing.

    The suite's template keeps its own switches: a file that omits these
    still loads as the suite, and one that states another value keeps it.
    """
    if profile is None:
        return {}
    from woof.physics_registry import canonical_template_id
    return _request_defaults("physics_profiles", str(canonical_template_id(profile)))


def _suite_setting_readers() -> dict:
    """Which schemes read each suite setting the loader refuses under others,
    asked of a run's resolved schemes (``validate_radiation_driver_options``
    and its neighbours give the same answers as refusals)."""
    from woof.config import (KEPS_PBL_SCHEME, RRTMG_VARIANT_LEGACY,
                              carries_aerosol_numbers, radiation_scheme_ids)

    def rrtmg_shortwave(run):
        return int(radiation_scheme_ids(run)[1]) == 4

    def pbl_top_level(run):
        return int(run.bl_pbl_physics) not in (0, KEPS_PBL_SCHEME)

    def thompson_aerosol_optics(run):
        # Chemistry's own aerosol feedback and a prescribed smoke file replace it.
        return (rrtmg_shortwave(run) and run.ra_rrtmg_variant == RRTMG_VARIANT_LEGACY
                and carries_aerosol_numbers(run.mp_physics)
                and not run.aer_ra_feedback and not run.rrtmg_smoke_manifest)

    def legacy_rrtmg(run):
        # The fork's cloud wrapper exists only on the legacy RRTMG path.
        return (4 in tuple(int(x) for x in radiation_scheme_ids(run))
                and run.ra_rrtmg_variant == RRTMG_VARIANT_LEGACY)

    return {"swint_opt": rrtmg_shortwave, "gwd_opt": pbl_top_level,
            "alb_sol": lambda run: int(radiation_scheme_ids(run)[1]) != 0,
            "rrtmg_cloud_optics_form": legacy_rrtmg,
            "aer_opt": thompson_aerosol_optics,
            "sf_lake_physics": lambda run: int(run.sf_surface_physics) in (1, 2, 3, 4),
            "fractional_seaice": lambda run: int(run.sf_surface_physics) == 3,
            "seaice_threshold": lambda run: int(run.sf_surface_physics) == 3,
            "mosaic_lu": lambda run: int(run.sf_surface_physics) == 3,
            "mosaic_soil": lambda run: int(run.sf_surface_physics) == 3,
            # Judged on Grell-Freitas; Grell 3D, which reads it too, keeps its mean.
            "clos_choice": lambda run: int(run.cu_physics) == 3}


def suite_setting_is_read(key: str, settings: dict) -> bool:
    """Whether the schemes ``settings`` resolves to read the suite setting
    ``key``.  A suite default follows the schemes: the HRRR suite with another
    shortwave named on it kept ``swint_opt = 1``, which only RRTMG's direct
    beam can feed, and the loader refused the mix."""
    reader = _suite_setting_readers().get(key)
    if reader is None:
        return True
    from types import SimpleNamespace
    from woof.config import RunConfig
    values = {name: field.default for name, field in RunConfig.__dataclass_fields__.items()}
    values.update({name: value for name, value in settings.items() if value is not None})
    return bool(reader(SimpleNamespace(**values)))


def suite_settings_with_readers() -> tuple[str, ...]:
    """The suite settings a mix can put out of use."""
    return tuple(_suite_setting_readers())


def suite_snow_note(profile: str | None, source: str | None, *, ruc_snow,
                    sf_surface_physics) -> str:
    """What ``woof domain`` says where the suite, not the source's recipe,
    chose RUC's snow scheme; empty where it did not.  It names no table in
    brackets: the note goes into the file's header, and an edit that looks
    for the shared table's line must not find it there."""
    chosen = suite_physics_defaults(profile).get("ruc_snow")
    if (chosen is None or ruc_snow != chosen or int(sf_surface_physics or 0) != 3
            or recipe_physics_defaults(source).get("ruc_snow") == chosen):
        return ""
    return (f'snow on land runs HRRR\'s scheme (ruc_snow = "{chosen}"), every '
            "RUC suite's default from every start; "
            'ruc_snow = "wrf_461" in the file brings back WRF 4.6.1\'s')


#: Recipe settings only some land-surface schemes read, with those schemes.
#: The prescribed-monthly request is read by Noah (2) and RUC (3) alone,
#: and woof.config refuses it under any other scheme, so filling it
#: there made every Noah-MP suite on an hrrr recipe refuse its own
#: emission ("usemonalb/rdlai2d are implemented by the Noah LSM ...").
#: The RUC land settings a source states (HRRR's snow, irrigation, soil and
#: 2 m diagnostic, the air cold start) are read by RUC (3) alone
#: (woof.written_settings' readers), so a Noah, Noah-MP or slab suite on an
#: hrrr start was handed them and told they were not used.
RUC_LAND_SETTINGS = ("ruc_2m_diagnostic", "ruc_irrigation", "ruc_qvg_cold_start",
                     "ruc_snow", "ruc_snow_closure", "ruc_soilprop")
LAND_SCOPED_RECIPE_SETTINGS = {"rdlai2d": (2, 3), "usemonalb": (2, 3),
                               **dict.fromkeys(RUC_LAND_SETTINGS, (3,))}

#: Recipe settings only some microphysics schemes read, with those schemes.
#: The operational fork's Thompson generation exists for the aerosol-aware
#: scheme (mp_physics = 28) alone, and woof.config refuses
#: thompson_version = "wrf_39_noaa" under any other scheme, so filling it
#: there would make every non-mp28 suite on an hrrr recipe refuse its own
#: emission.  A caller that does not know the scheme gets none of these.
#: The fork's melting-snow fall is read by that generation alone and is
#: scoped exactly like it.
MP_SCOPED_RECIPE_SETTINGS = {"thompson_version": (28,),
                             "thompson_fork_snow_fall": (28,)}

#: The RUC ground-vapour cold start the authoring doors write for a RUC
#: land surface (``sf_surface_physics = 3``) that states none.
#:
#: No woof start carries the ground vapour QVG: GRIB sources (HRRR on
#: pressure levels, GFS, ECMWF, ERA5, RAP) have none, and the wrfinput
#: reader initializes it rather than continuing it
#: (woof.ingest.wrfinput, "scheme state this reader does not restore"),
#: so every RUC forecast cold-starts it.  Under the RunConfig default
#: (``wrf``, public WRF: saturation at the skin times moisture
#: availability) dry soil starts QVG far below the air (about 0.7 g/kg
#: against 6-8 g/kg over the Los Angeles basin), and the first RUC call
#: drops the land skin 3.5-4 K, 2 m temperature about 2 K with it, then
#: crawls back for hours.  Origin: every WOOF LA 750 m run, f01 2 m T
#: -2.00 F against 28 ASOS stations (2026-10-28 12Z replay, production
#: -2.01 F), -0.09 F with ``air``, the operational RAP/HRRR form
#: (the HRRR-versus-WOOF replay study, 'First hour').  The HRRR
#: recipes already wrote it (request-defaults ``gsl_wrf39_ruc``); a RUC
#: suite authored from any other source, or put on a file by the physics
#: catalog, did not.
#:
#: Authoring doors only (``woof domain``'s emission and the catalog's
#: mix, which every Create, sensitivity and preset request passes).  The
#: RunConfig default and every load path stay ``wrf``: an imported WRF
#: namelist is the WRF parity path, and a file that states the key, or a
#: RUC file the mix does not move off its own land model, keeps what it
#: runs.  An omitted key therefore always reads ``wrf`` at load, which is
#: what the run document's serialization (woof.experiment, which drops
#: ``ruc_qvg_cold_start = "wrf"``) relies on through a round trip.
AUTHORED_RUC_DEFAULTS = {"ruc_qvg_cold_start": "air"}


def authored_ruc_defaults(sf_surface_physics) -> dict:
    """The RUC settings an authoring door writes when its land is RUC
    (:data:`AUTHORED_RUC_DEFAULTS`), else nothing."""
    try:
        land = int(sf_surface_physics)
    except (TypeError, ValueError):
        return {}
    return dict(AUTHORED_RUC_DEFAULTS) if land == 3 else {}


def land_scoped_defaults(defaults: dict, sf_surface_physics,
                         mp_physics=None) -> dict:
    """``defaults`` without the settings the selected land and microphysics
    schemes never read."""
    mp = None if mp_physics is None else int(mp_physics)
    return {key: value for key, value in defaults.items()
            if (key not in LAND_SCOPED_RECIPE_SETTINGS
                or sf_surface_physics in LAND_SCOPED_RECIPE_SETTINGS[key])
            and (key not in MP_SCOPED_RECIPE_SETTINGS
                 or mp in MP_SCOPED_RECIPE_SETTINGS[key])}


def gsd41_admitted(settings) -> bool:
    """Whether one resolved domain can run ``bl_mynn_version = "gsd_41"``.

    ``settings`` is the domain's resolved map (its own table over
    ``[shared]``); a missing key reads its RunConfig default.  The answer
    is no unless the domain runs the MYNN boundary layer
    (``bl_pbl_physics = 5``, the only reader of the key), and no wherever
    :func:`woof.config.validate_run_config` refuses the generation.
    The stochastic kernels require the WRF source. The fork also lacks
    the full and partial number mixing solves. A key that mixes no
    species on this microphysics scheme remains a no-op. The loader
    leaves the generation unset when filling it would prevent the run.
    tests/test_mynn_generation_door.py binds this rule to
    the validator.
    """
    from types import SimpleNamespace
    from woof.config import (
        MYNN_QN_MIX_KEYS, RunConfig, mynn_mixscalars_active,
        mynn_mixscalars_unported_species)

    def value(name):
        found = settings.get(name)
        return getattr(RunConfig, name) if found is None else found

    if int(value("bl_pbl_physics")) != 5 or int(value("spp_pbl")) == 1:
        return False
    # Judge the proposed generation. A partial number solve can promote
    # the default to WRF 4.7.1, but GSD cannot supply that solve.
    proposed = SimpleNamespace(
        bl_mynn_version="gsd_41", bl_pbl_physics=5, mp_physics=value("mp_physics"),
        **{name: value(name) for name in MYNN_QN_MIX_KEYS})
    if mynn_mixscalars_active(proposed) or mynn_mixscalars_unported_species(proposed):
        return False
    # Radiation no longer decides it: every radiation coupling merges the
    # fork's in-cloud QC_BL (U-E4 retired the legacy-RRTMG-only refusal in
    # validate_run_config, and this restatement with it).
    return True


#: The scheme generations a loaded configuration takes from its declared
#: ``[fetch] source`` when it omits them.  These pick WHICH surface layer,
#: WHICH Thompson code and WHICH snow fall run; every other row of the
#: request table (clock, diffusion, zero-out, albedo) stays an
#: authoring-time default,
#: because filling a numeric namelist setting or the clock into an
#: explicitly authored configuration at load would change runs the
#: table was never asked about.  Origin: the WOOF-HRRR door's carried
#: experiment.toml (authored before mynn_sfclay_variant and
#: thompson_version existed, fetch source rap-native) ran WRF v4.6.1's
#: MYNN surface layer and Thompson against HRRR's own analysis, and no
#: door said so.  Found while tracing the Plains 2025-03-14 crop's
#: 0.11-0.26 K 2 m temperature gap to HRRR at f03-f06
#: (WOOF-FIX-PROGRAM-2026-10-06, plains-t2-bias); the generations were
#: not that gap's cause (together they moved T2 RMSE by at most 0.04 K
#: on the box; the gap was the crop's boundary cycle age and 3 h
#: boundary cadence).  An explicit value, including ``"wrf_461"``, is
#: kept.
#: The fork's melting-snow fall rides WITH the fork Thompson: the two
#: keys are one physics (the operational model integrates both), and the
#: generation with the v4.6.1 snow fall kept three quarters of the Iowa
#: 2024-05-21 first-hour gap to HRRR that the pair closes (f01 FSS35 at
#: 27 km 0.30 -> 0.34 -> 0.42, HRRR 0.42; WOOF-FIX-PROGRAM-2026-10-06,
#: woof-hour1-spinup).  It is filled only where the fork generation
#: resolves, written or filled here, because woof.config refuses it
#: under ``wrf_461``.
#: The MYNN boundary layer generation joined them in development branch:
#: the WOOF-HRRR door's carried experiment.toml and the shipped HRRR demo
#: configurations name MYNN and the legacy RRTMG pair but no
#: ``bl_mynn_version``, so they ran WRF v4.6.1's MYNN against HRRR's own
#: analysis while every authored HRRR door ran the GSD MYNN v4.1 the
#: operational fork runs.  It is filled only on trees whose every domain
#: admits it (:func:`gsd41_admitted`).  The row declares it under
#: ``[request.load_generations]``, a scope only this fill reads: the
#: authoring and import doors (:func:`recipe_physics_defaults`) cannot ask
#: the per-domain admission question of one shared table, and they already
#: state the generation where they mean it (the HRRR route's named suite,
#: the HRRR recipes, the hrrr_wrf.nl namelist row).
#: RUC's snow scheme (``ruc_snow``) is one too, on trees whose every
#: domain runs RUC: an HRRR start hands over HRRR's snow depth, snow water
#: and the soil temperatures under them, which HRRR's own snow scheme made
#: (conductivity 0.265 W/m/K, depth-based cover), and a hand-written file
#: that omitted the key ran WRF v4.6.1's density-dependent snow on them.
#: On the Arctic front of 18 Dec 2025 (2.5 km, 480 x 480, 6 h, about 445
#: stations) that one key warmed the 2 m air behind the front by about 1 F:
#: station RMSE 2.85 2.90 2.89 2.82 2.80 2.75 F at +1..+6 h against 2.48
#: 2.37 2.35 2.20 2.19 2.24 with HRRR's snow and 2.41 2.29 2.31 2.14 2.16
#: 2.22 in HRRR's own forecast.  Every door that authors an HRRR
#: configuration already wrote it.
#: RUC's 2 m diagnostic (``ruc_2m_diagnostic``) is deliberately not one,
#: though the request table's gsl_wrf39_ruc row names log_profile for the
#: HRRR sources and HRRR's own T2 is that form (woof.core.ruc_tier): with
#: the same state, stations scored the flux default as well or better
#: (3.0.16 contents 13), so a data source alone keeps public WRF's form.
GENERATION_SELECTORS = ("mynn_sfclay_variant", "thompson_version",
                        "thompson_fork_snow_fall", "bl_mynn_version",
                        "ruc_snow")


def _resolved_per_domain(key, shared, domain_tables, chosen) -> set:
    """The value of ``key`` on every domain: the domain's own, else
    ``[shared]``'s, else what this fill chose.  A tree with no domain
    table resolves as ``[shared]`` alone.  Seeding the set with the
    ``[shared]`` value would read a tree that writes the key on every
    ``[[domain]]`` and nowhere else as {None, value} and silently skip
    the fill."""
    fallback = shared.get(key, chosen.get(key))
    tables = [table for table in (domain_tables or ()) if isinstance(table, dict)]
    return ({table.get(key, fallback) for table in tables} if tables
            else {fallback})


def omitted_generation_selectors(shared: dict, domain_tables, source) -> dict:
    """The generation selectors ``source`` declares that ``shared`` omits.

    ``bl_mynn_version`` is returned only when every domain admits the
    declared generation (:func:`gsd41_admitted`).
    ``thompson_version`` is returned only when every domain resolves
    ``mp_physics = 28`` (woof.config refuses the fork name under any other
    scheme), and ``thompson_fork_snow_fall`` only when, in addition, every
    domain resolves ``thompson_version = "wrf_39_noaa"`` (written, or
    filled here; woof.config refuses the fork snow fall under
    ``wrf_461``).  ``ruc_snow`` is returned only when every domain resolves
    ``sf_surface_physics = 3``, the one land surface that reads it.  Unknown
    or absent sources, and sources with no table row, give an empty dict;
    the caller writes nothing then.
    """
    if not isinstance(shared, dict) or not isinstance(source, str) or not source:
        return {}
    try:
        declared = recipe_physics_defaults(source)
        declared.update(recipe_load_generations(source))
    except (KeyError, ValueError):
        return {}
    chosen = {key: value for key, value in declared.items()
              if key in GENERATION_SELECTORS and key not in shared}
    if "thompson_version" in chosen or "thompson_fork_snow_fall" in chosen:
        if _resolved_per_domain("mp_physics", shared, domain_tables, {}) != {28}:
            chosen.pop("thompson_version", None)
            chosen.pop("thompson_fork_snow_fall", None)
    if "thompson_fork_snow_fall" in chosen:
        if _resolved_per_domain("thompson_version", shared, domain_tables,
                                chosen) != {"wrf_39_noaa"}:
            chosen.pop("thompson_fork_snow_fall")
    if "ruc_snow" in chosen and _resolved_per_domain(
            "sf_surface_physics", shared, domain_tables, {}) != {3}:
        chosen.pop("ruc_snow")
    if "bl_mynn_version" in chosen:
        tables = [table for table in (domain_tables or ())
                  if isinstance(table, dict)] or [{}]
        if not all(gsd41_admitted({**shared, **table}) for table in tables):
            chosen.pop("bl_mynn_version")
    return chosen


def fill_omitted_generation_selectors(raw, fetch_table) -> dict:
    """Write the selectors ``[fetch] source`` declares into ``raw["shared"]``
    when the configuration omits them, in place; returns what was written.

    Every loader that builds the experiment a run integrates, records in
    a receipt or holds a preparation to calls this where it splits the
    ``[fetch]`` table off, so one file resolves to one physics through
    every door: the config-table loader behind ``woof sim``/``check``
    (woof.experiment.build_experiment_from_config_tables), the case
    loader behind ``woof run`` (woof.case_data.load_experiment_case_bytes)
    and the native root preparation behind ``woof prep`` and the
    single-domain benchmark
    (woof.hrrr_configuration.resolve_root_experiment) used to differ,
    the first filling and the other two not; the preparation's physics
    receipt then recorded the generic generations for a bare
    operational-fork configuration whose forecast ran the fork's.
    Written keys are kept.  The one splitter that does not call it is
    the materializer's validation view
    (woof.prepared_single_domain_forecast._experiment_tables), which
    decides profile conflicts and digests and never reaches the engine;
    its view resolves the generic defaults for these keys.
    """
    if not isinstance(raw, dict) or not isinstance(fetch_table, dict):
        return {}
    shared = raw.get("shared")
    if not isinstance(shared, dict):
        return {}
    chosen = omitted_generation_selectors(
        shared, raw.get("domain"), fetch_table.get("source"))
    shared.update(chosen)
    return chosen


def recipe_root_defaults(source: str | None) -> dict:
    """Source-authored root settings; they never become shared nest settings."""
    if source is None:
        return {}
    from woof.source_adapters import get_source_adapter
    return _request_defaults("recipe_sources", get_source_adapter(source).source_id,
                             scope="root_defaults")


def suite_root_defaults(profile: str | None) -> dict:
    """The root settings an authoring door writes for a named suite from any
    source (its row's ``[request.root_defaults]``), else nothing."""
    if profile is None:
        return {}
    from woof.physics_registry import canonical_template_id
    return _request_defaults("physics_profiles", str(canonical_template_id(profile)),
                             scope="root_defaults")


def with_recipe_root_defaults(shared: dict, domains: list[dict], defaults: dict):
    """Fill only missing root keys, preserving every explicitly stated value."""
    if not defaults:
        return domains
    roots = [domain for domain in domains if domain.get("parent_id") == 0]
    if len(roots) != 1:
        raise ValueError("source recipe root defaults require exactly one root domain")
    for key, value in defaults.items():
        if key not in shared:
            roots[0].setdefault(key, value)
    return domains


def with_physics_defaults_text(text: str, defaults: dict) -> str:
    """Emit missing shared keys while preserving explicit settings and bytes."""
    if not defaults:
        return text
    shared = tomllib.loads(text).get("shared", {})
    missing = {key: value for key, value in defaults.items() if key not in shared}
    if not missing:
        return text
    match = re.search(r'^\["?shared"?\]\r?\n', text, re.MULTILINE)
    if match is None:
        raise ValueError("physics request defaults require a shared config table")
    newline = "\r\n" if match.group().endswith("\r\n") else "\n"
    block = "".join(f"{key} = {json.dumps(value)}{newline}"
                    for key, value in missing.items())
    return text[:match.end()] + block + text[match.end():]
