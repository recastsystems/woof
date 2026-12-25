"""What the settings of a file mean together, read before a RunConfig exists.

A RunConfig holds a value for every option, so it cannot tell "wrote
radt = 0" from "wrote nothing" or a label left over from the radiation the
file used to select.  The two loaders (:func:`woof.config.load_config` and
:func:`woof.experiment.build_experiment`) can, and settle those here, from
the tables as written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

#: Cumulus schemes that run on the model step: their per-call rain has no
#: held rate, so validate_run_config refuses any other cudt_minutes.
MODEL_STEP_CUMULUS = (3, 5, 6, 16)


#: What ``wrf_reference`` writes: it pins every scheme's generation at once,
#: whichever schemes the file selects, so an unread one is not a setting that
#: went astray (:func:`woof.wrf_reference.reference_generations`).
GENERATION_PINS = frozenset((
    "cu_gf_version", "gwdo_version", "ntu_version", "ruc_soilprop",
    "shinhong_version", "solar_generation", "udm_version",
    "urban_water_balance", "windfarm_fitch_version", "ysu_version"))


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def settle_cadences(values: dict, tables: Sequence[Mapping]) -> None:
    """Resolve ``radt``/``radt_minutes`` and ``cudt_minutes`` in place.

    ``values`` is one domain's merged settings; ``tables`` the tables they
    came from, outermost first (``[shared]``, then ``[[domain]]``).

    ``radt`` and ``radt_minutes`` are one setting: the innermost table that
    writes either decides, and ``radt = 0`` is every step, as in WRF.  (A
    table writing both keeps the older reading, where a positive ``radt``
    wins and a zero one defers to ``radt_minutes``.)

    With no ``cudt_minutes`` written, Kain-Fritsch keeps the 5 minutes of
    WRF's own recommendation and a scheme that runs on the model step runs
    on it.  A tree's ``[shared]`` value is for the domains whose scheme can
    hold it: a domain that picks another scheme itself runs that on its step.
    """
    from woof.config import cumulus_adaptive_cudt_zero_site

    for table in reversed(tables):
        if "radt" not in table and "radt_minutes" not in table:
            continue
        if _number(table.get("radt")) and table["radt"] > 0:
            values["radt"] = table["radt"]
        elif "radt_minutes" in table:
            values["radt_minutes"] = table["radt_minutes"]
            if _number(values.get("radt")) and values["radt"] > 0:
                values["radt"] = 0.0
        elif _number(table["radt"]) and table["radt"] == 0:
            values["radt"] = 0.0
            values["radt_minutes"] = 0.0
        break

    scheme = values.get("cu_physics", 0)
    if not (scheme in MODEL_STEP_CUMULUS or (
            values.get("use_adaptive_time_step")
            and _number(scheme)
            and cumulus_adaptive_cudt_zero_site(int(scheme)) is not None)):
        return
    if not any("cudt_minutes" in table for table in tables) or (
            len(tables) > 1 and "cu_physics" in tables[-1]
            and "cudt_minutes" not in tables[-1]):
        values["cudt_minutes"] = 0.0


def settle_radiation_label(values: dict, where: str) -> None:
    """Match ``wrf_rrtmg_compatibility`` to the radiation the file selects.

    The key records which RRTMG a 4/4 run carries.  A shipped starter writes
    it, so changing only the radiation scheme left a label for the scheme
    that was replaced and the file was refused over a key its author never
    set.  A label the radiation contradicts is corrected, with one line; a
    misspelled one still goes to the validator.
    """
    from woof.config import (RRTMG_VARIANT_LEGACY, RunConfig,
                              radiation_scheme_ids_from_settings)
    from woof.explain import warn_once
    from woof.physics_compat import (WRF_RRTMG_LEGACY, WRF_RRTMG_SUBSTITUTION_TOKENS,
                                      WRF_RRTMG_TO_RTE_RRTMGP)

    label = values.get("wrf_rrtmg_compatibility", "none")
    if label != WRF_RRTMG_LEGACY and label not in WRF_RRTMG_SUBSTITUTION_TOKENS:
        return
    try:
        pair = radiation_scheme_ids_from_settings(values)
    except (TypeError, ValueError):
        return      # validate_run_config names the bad radiation keys
    legacy = (values.get("ra_rrtmg_variant", RunConfig.ra_rrtmg_variant)
              == RRTMG_VARIANT_LEGACY)
    if pair != (4, 4):
        right = "none"
    elif legacy:
        right = WRF_RRTMG_LEGACY
    else:
        right = WRF_RRTMG_TO_RTE_RRTMGP if label == WRF_RRTMG_LEGACY else label
    if right == label:
        return
    values["wrf_rrtmg_compatibility"] = right
    warn_once(
        f"rrtmg-label-{label}-{right}",
        f"wrf_rrtmg_compatibility in {Path(where).name} was {label!r}, for a radiation "
        f"scheme this file no longer selects; it runs as {right!r}")


#: The selectors a forecast's physics is chosen with, one row per scheme
#: family; a family none of whose keys is written has not been chosen.
PHYSICS_FAMILIES = {
    "microphysics": ("mp_physics",),
    "radiation": ("ra_physics", "ra_lw_physics", "ra_sw_physics"),
    "surface layer": ("sf_sfclay_physics",),
    "land surface": ("sf_surface_physics",),
    "boundary layer": ("bl_pbl_physics",),
    "cumulus": ("cu_physics",),
}
#: The surface layer each boundary layer runs with, and the reverse.
_SURFACE_LAYER_FOR = {2: 2, 5: 5}
_BOUNDARY_LAYER_FOR = {1: 1, 2: 2, 5: 5, 91: 1}


def fill_omitted_physics(raw: dict, *, source: str | None, where: str,
                         say: bool = True) -> dict:
    """Give a real-data file the physics it does not name, in place.

    First the scheme families the file leaves out
    (:func:`_fill_omitted_families`), then the switches of the suite its
    schemes name (:func:`fill_omitted_suite_switches`).  Returns
    ``{key: value}`` of everything filled.
    """
    filled = _fill_omitted_families(raw, source=source, where=where, say=say)
    filled.update(fill_omitted_suite_switches(raw, where=where, say=say))
    return filled


def fill_omitted_suite_switches(raw: dict, *, where: str, say: bool = True) -> dict:
    """A real-data file whose schemes name a shipped suite runs the whole suite, in place.

    THE BREAKAGE THIS PREVENTS: ``woof domain`` writes a suite's own switches beside its schemes (the suite rows of
    data/physics_sources/request-defaults.v1.toml: for the HRRR suite swint_opt 1, aer_opt 3, mosaic_lu and mosaic_soil 1,
    rdlai2d and usemonalb true, fifth-order vertical transport on the outermost grid, as hrrr_wrf.nl runs them).  A
    hand-written file with the same schemes that left those switches out ran WRF's defaults for them (no aerosol, no
    shortwave interpolation, one land type per cell, the table's albedo and leaf area) and said nothing.

    What counts as a suite and as left out: :func:`omitted_suite_switches`.  A key the file writes on any table keeps its
    value (0 is a choice).  A file that sets ``[experiment] physics_mode`` resolves its own physics, and strict numerics and
    ``GPUWM_WRF_EXACT=1`` are left as they are: there the file states every switch itself and omitted means WRF's default.
    A translated WRF namelist writes WRF's value for each of these switches it omits (woof.namelist_import), so it keeps
    WRF's meaning in every mode.
    """
    if "physics_mode" in (raw.get("experiment") or {}):
        return {}
    from woof.core import regional_speed
    if regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict":
        return {}
    from woof.explain import warn_once

    every, outer, matched = omitted_suite_switches(raw)
    if not every and not outer:
        return {}
    raw["shared"].update(every)
    _outermost(raw["domain"]).update(outer)
    filled = {**every, **outer}
    if say:
        name = Path(where).name
        text = ", ".join(f"{key} = {value}" for key, value in filled.items())
        warn_once(f"suite-switches-{name}-{text}",
                  f"{name} names the schemes of {' or '.join(sorted(matched))}, so it runs "
                  f"that suite's own switches it leaves out: {text}; write a key to choose it "
                  "yourself")
    return filled


def _outermost(domains) -> dict:
    return next((domain for domain in domains if not int(domain.get("parent_id", 0) or 0)), domains[0])


def omitted_suite_switches(raw: dict) -> tuple[dict, dict, list[str]]:
    """The suite switches a real-data file's schemes name and the file leaves out.

    Returns ``({key: suite value for every grid}, {key: suite value for the outermost grid alone}, [profiles matched])``;
    all empty when the file is not a real-data tree or its schemes name no single suite setting.  The schemes name a suite
    when the outermost grid's settings (its ``[[domain]]`` over ``[shared]`` over RunConfig's defaults) agree with a shipped
    profile on every scheme selector (woof.physics_compat._PROFILE_SELECTOR_KEYS) and every profile they agree with carries
    the same suite settings.  Only keys written on no table, and read by the file's schemes (suite_setting_is_read), are
    returned.  Nothing is changed; the mode of the run is not consulted (:func:`fill_omitted_suite_switches` does that).
    """
    shared, domains = raw.get("shared"), raw.get("domain")
    if (not isinstance(shared, dict) or not isinstance(domains, list) or not domains
            or "projection" not in raw
            or not all(isinstance(domain, dict) for domain in domains)):
        return {}, {}, []
    from woof.config import RunConfig, radiation_scheme_ids_from_settings
    from woof.physics_compat import (_PROFILE_SELECTOR_KEYS, SINGLE_DOMAIN_PHYSICS_PROFILES,
                                      single_domain_runtime_switches)
    from woof.physics_source_defaults import (suite_physics_defaults, suite_root_defaults,
                                               suite_setting_is_read)

    settings = {**shared, **_outermost(domains)}
    resolved = {name: field.default for name, field in RunConfig.__dataclass_fields__.items()}
    resolved.update(settings)
    # ra_physics names both schemes at once; a translated namelist writes it.
    try:
        resolved["ra_lw_physics"], resolved["ra_sw_physics"] = (
            radiation_scheme_ids_from_settings(settings))
    except (KeyError, TypeError, ValueError):
        return {}, {}, []       # validate_run_config names the bad radiation keys
    matched = [profile for profile in SINGLE_DOMAIN_PHYSICS_PROFILES
               if all(single_domain_runtime_switches(profile).get(key) == resolved.get(key)
                      for key in _PROFILE_SELECTOR_KEYS)]
    suites = {tuple(tuple(sorted(rows(profile).items())) for rows in (suite_physics_defaults, suite_root_defaults))
              for profile in matched}
    if len(suites) != 1:
        return {}, {}, []
    written = {key for table in (shared, *domains) for key in table}
    every, outer = ({key: value for key, value in rows if key not in written and suite_setting_is_read(key, settings)}
                    for rows in next(iter(suites)))
    return every, outer, matched


def _fill_omitted_families(raw: dict, *, source: str | None, where: str,
                           say: bool = True) -> dict:
    """Give a real-data file the scheme families it does not name, in place.

    RunConfig's own defaults are the idealised cases': dry, no radiation, no
    surface, no boundary layer.  A hand-written forecast file that left a
    scheme out ran without it and said nothing.  A scheme family with no key
    written anywhere in the file takes the suite ``woof domain`` would write
    for this source and spacing; a file that names no physics at all takes
    that suite's whole table.  A written key is never touched, and 0 is a
    choice.  ``raw`` holds the file's tables; returns ``{key: value}`` of what
    was filled, printed in one line unless ``say`` is false.
    """
    from woof.explain import warn_once
    from woof.physics_menu import coarse_grid_cumulus

    shared, domains = raw.get("shared"), raw.get("domain")
    if (not isinstance(shared, dict) or not isinstance(domains, list)
            or "projection" not in raw
            or not all(isinstance(domain, dict) for domain in domains)
            or "physics_mode" in raw.get("experiment", {})):
        return {}
    written = {key for table in (shared, *domains) for key in table}
    missing = [family for family, keys in PHYSICS_FAMILIES.items()
               if not written.intersection(keys)]
    dry = "moist" not in written and any(
        table.get("mp_physics") for table in (shared, *domains))
    if not missing and not dry:
        return {}
    spacing = _spacings(domains)
    if spacing is None:
        return {}       # build_experiment names what is wrong with the tree
    try:
        from woof.domain_wizard import (convection_permitting, profile_switches,
                                         resolved_physics_profile, shared_physics)
    except ModuleNotFoundError as error:
        if error.name != "woof.domain_wizard":
            raise
        # The preparation-only package carries no suites to choose from.
        raise ValueError(
            f"{Path(where).name} names no {' and no '.join(missing) or 'moist fields'}, and this "
            "preparation package has no suites to take one from. Next: write the file with "
            "woof domain, or name each scheme in [shared]") from None
    profile = resolved_physics_profile(
        source or "gfs", None, finest_dx_m=min(spacing), domains=len(domains))
    suite = profile_switches(profile)
    chosen: dict[str, object] = {}
    whole = len(missing) == len(PHYSICS_FAMILIES)
    if whole:
        grid = ("nz", "ztop", "p_top", "eta_levels")
        chosen = {key: value for key, value in shared_physics(profile).items()
                  if key not in grid}
        chosen.update((key, suite[key]) for key in ("radt", "diff_6th_factor"))
        from woof.config import suite_epssm
        chosen["epssm"] = suite_epssm(chosen["epssm"])
    else:
        def take(*keys):
            chosen.update((key, suite[key]) for key in keys if key in suite)

        if "microphysics" in missing and "moist" not in written:
            take("mp_physics")
        # Microphysics needs the water fields; a file that chose a scheme and
        # left ``moist`` out was refused over it.
        if chosen.get("mp_physics") or any(
                table.get("mp_physics") for table in (shared, *domains)):
            take("moist", "moist_cq")
        if "radiation" in missing:
            take("ra_physics", "ra_lw_physics", "ra_sw_physics",
                 "ra_rrtmg_variant", "wrf_rrtmg_compatibility", "radt")
        layer, boundary = shared.get("sf_sfclay_physics"), shared.get("bl_pbl_physics")
        # A file that turned its surface layer off has chosen no surface.
        if layer != 0:
            if "surface layer" in missing:
                chosen["sf_sfclay_physics"] = (
                    suite["sf_sfclay_physics"] if "boundary layer" in missing
                    else _SURFACE_LAYER_FOR.get(boundary, 1))
            if "boundary layer" in missing:
                chosen["bl_pbl_physics"] = (
                    suite["bl_pbl_physics"] if "surface layer" in missing
                    else _BOUNDARY_LAYER_FOR.get(layer, suite["bl_pbl_physics"]))
            if "land surface" in missing:
                take("sf_surface_physics", "num_soil_layers")
                soil = shared.get("num_soil_layers")
                if soil is not None and soil != chosen.get("num_soil_layers"):
                    chosen["sf_surface_physics"] = {4: 2, 6: 3, 9: 3}.get(
                        soil, chosen["sf_surface_physics"])
    filled = {key: value for key, value in chosen.items() if key not in written
              and not (key == "radt" and "radt_minutes" in written)}
    shared.update(filled)
    if "cumulus" in missing:
        # A suite with no scheme of its own takes the one `woof domain`
        # writes on a grid of 4 km or coarser.
        cumulus = suite if int(suite.get("cu_physics", 0)) else coarse_grid_cumulus()
        for domain, dx in zip(domains, spacing):
            if convection_permitting(dx / 1000.0):
                domain["cu_physics"] = 0
            else:
                domain.update({key: cumulus[key] for key in (
                    ("cu_physics", "cudt_minutes") if cumulus is suite else cumulus)})
        filled["cu_physics"] = domains[0]["cu_physics"]
    if say:
        shown = (filled if not whole else
                 {key: filled[key] for keys in PHYSICS_FAMILIES.values()
                  for key in keys if key in filled})
        text = ", ".join(f"{key} = {value}" for key, value in shown.items())
        name = Path(where).name
        warn_once(
            f"omitted-physics-{name}-{text}",
            (f"{name} names no physics, so it runs the default suite {profile}: {text}"
             if whole else
             f"{name} names no {', '.join(missing or ['moist'])}, so it runs "
             f"the default: {text}")
            + "; write a key (0 is off) to choose it yourself")
    return filled


def _spacings(domains) -> list[float] | None:
    """Every domain's dx in metres down the ratio chain, None where unreadable."""
    try:
        # Tables may stand in any order; the loader puts parents first.
        by_id = {int(domain.get("grid_id", index + 1)): domain
                 for index, domain in enumerate(domains)}

        def dx(domain, seen=()) -> float:
            parent = int(domain.get("parent_id", 0))
            if parent == 0:
                return float(domain["dx"])
            if parent in seen:
                raise ValueError("a grid is its own ancestor")
            return dx(by_id[parent], (*seen, parent)) / int(domain["parent_grid_ratio"])

        spacing = [dx(domain) for domain in domains]
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return spacing if spacing and min(spacing) > 0 else None


def _is(name: str, *wanted):
    return lambda run: getattr(run, name, None) in wanted


def _on(name: str):
    return lambda run: bool(getattr(run, name, 0))


def _readers() -> dict[str, tuple[object, str]]:
    """``{option: (does this RunConfig read it, what reads it)}``.

    Rows are options one scheme or switch reads and every other run ignores.
    An option missing here is simply not reported, so a row goes in only
    where its single reader is known.
    """
    from woof.config import (AER_OPT2_RUN_KEYS, CHEM_RUN_FIELDS, FIRE_RUN_FIELDS,
                              NOAHMP_OPTION_IDENTITY, NOAHMP_OPTION_VALUES, RunConfig)

    known = RunConfig.__dataclass_fields__
    rows: dict[str, tuple[object, str]] = {}

    def add(names, reads, words):
        rows.update((name, (reads, words)) for name in names
                    if name in known and name not in GENERATION_PINS)

    add((*NOAHMP_OPTION_IDENTITY, *NOAHMP_OPTION_VALUES),
        _is("sf_surface_physics", 4), "Noah-MP, sf_surface_physics = 4")
    add([name for name in known if name.startswith("ruc_")],
        _is("sf_surface_physics", 3), "the RUC land model, sf_surface_physics = 3")
    add([name for name in known if name.startswith("bl_mynn_")] + ["icloud_bl"],
        _is("bl_pbl_physics", 5), "the MYNN boundary layer, bl_pbl_physics = 5")
    add(["wsm6_hail_opt"], _is("mp_physics", 6), "WSM6, mp_physics = 6")
    add(["morr_rimed_ice"], _is("mp_physics", 10, 40), "Morrison, mp_physics = 10 or 40")
    add(["ntu_ccnty"], _is("mp_physics", 56), "NTU, mp_physics = 56")
    add([name for name in known if name.startswith("nssl_")],
        _is("mp_physics", 17, 18, 19, 21, 22), "NSSL, mp_physics = 17 to 22")
    add(["kfeta_trigger"], _is("cu_physics", 1), "Kain-Fritsch, cu_physics = 1")
    add([name for name in CHEM_RUN_FIELDS if name not in ("chem_sets", "chem_sources")],
        lambda run: bool(run.chem_sets) or bool(getattr(run, "fire_smoke", False)),
        "smoke, dust and air quality, chem_sets")
    add(AER_OPT2_RUN_KEYS, _is("aer_opt", 2), "aer_opt = 2")
    add([name for name in FIRE_RUN_FIELDS if name not in ("ifire", "fire_smoke")],
        lambda run: bool(run.ifire) or bool(getattr(run, "fire_smoke", False)),
        "the fire model, ifire = 2")
    add(["flashrate_factor", "iccg_method", "iccg_prescribed_num", "iccg_prescribed_den",
         "cellcount_method", "cldtop_adjustment", "lightning_dt", "lightning_start_seconds"],
        _on("lightning_option"), "lightning_option")
    add(["target_cfl", "target_hcfl", "max_step_increase_pct", "starting_time_step",
         "max_time_step", "min_time_step", "adaptation_domain"],
        _on("use_adaptive_time_step"), "use_adaptive_time_step = true")
    add([name for name in known if name.startswith("urban_")] + ["num_urban_hi"],
        _on("sf_urban_physics"), "a city scheme, sf_urban_physics")
    add(["lakedepth_default", "lake_min_elev", "use_lakedepth"],
        _is("sf_lake_physics", 1), "the lake model, sf_lake_physics = 1")
    add(["oml_hml0", "oml_gamma", "oml_relaxation_time"],
        _is("sf_ocean_physics", 1), "the mixed-layer ocean, sf_ocean_physics = 1")
    add(["shadlen"], _on("topo_shading"), "topo_shading = 1")
    add([name for name in known if name.startswith("inflow_perturbation_")],
        _on("inflow_perturbation"), "inflow_perturbation = true")
    return rows


def say_unused(runs, tables: Sequence[Mapping], where: str) -> dict[str, str]:
    """Name, in one line, the written options no domain of this run reads.

    ``runs`` are the resolved RunConfigs, ``tables`` every table a setting
    could be written in.  An option left at its default changes nothing
    whether it is read or not, so only a changed one is named.  Returned as
    ``{option: what reads it}``.
    """
    from woof.config import RunConfig
    from woof.explain import warn_once

    written = {name for table in tables for name in table}
    unused: dict[str, str] = {}
    for name, (reads, words) in _readers().items():
        default = RunConfig.__dataclass_fields__[name].default
        if name in written and any(getattr(run, name) != default for run in runs) \
                and not any(reads(run) for run in runs):
            unused[name] = words
    if unused:
        groups: dict[str, list[str]] = {}
        for name, words in sorted(unused.items()):
            groups.setdefault(words, []).append(name)
        text = "; ".join(f"{', '.join(names)} ({'is' if len(names) == 1 else 'are'} "
                         f"read only by {words})" for words, names in groups.items())
        warn_once(f"unused-settings-{where}-{text}",
                  f"set in {Path(where).name} and not used by this run: {text}")
    return unused
