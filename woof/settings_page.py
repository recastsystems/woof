"""Every setting of a run file, with its default and one sentence or the page that explains it.

    python -m woof.settings_page --page docs/public/SETTINGS.md

The names and defaults are read from :class:`woof.config.RunConfig`.  A
setting that a page under ``docs`` or the README names is linked there; any
other has its sentence in :data:`SENTENCES`.  ``tests/test_settings_page.py``
fails when a setting has neither, or when the page lacks one or shows another
default or sentence.

BREAKAGE PREVENTED: 146 of the 845 settings stood in no document, among them
the start from an ocean analysis and a nest clock that saves nested steps.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_FIRE = "Fire spotting (`ifire = 2`): "
_AER2 = "User aerosol (`aer_opt = 2`): "
_LEVELS = "Pressure and height level output: "
_DFI = "Digital filter start (`dfi_opt`): "
_AFWA = "AFWA diagnostics: "
_ICE = "Sea ice: "
_OML = "Mixed-layer ocean (`sf_ocean_physics = 1`): "
_PWP = "3-D PWP ocean (`sf_ocean_physics = 2`): "
_NOT_EXACT = " `false` is WRF's arithmetic, which `mode = \"exact\"` uses."

SENTENCES = {
    "open_x": "`true` opens the west and east edges of an idealised run; `false` joins them.",
    "open_y": "`true` opens the south and north edges of an idealised run; `false` joins them.",
    "terrain_opt": "0 is flat ground; 1 has terrain, which is the prepared terrain of a real case or the bell hill of an idealised one.",
    "hill_height": "Height in metres of the idealised bell hill.",
    "hill_halfwidth": "Half-width in metres of the idealised bell hill.",
    "accum_mode": "Number per kg of accumulation-mode aerosol that the CAM microphysics is given.",
    "aitken_mode": "Number per kg of Aitken-mode aerosol that the CAM microphysics is given.",
    "coarse_mode": "Number per kg of coarse-mode aerosol that the CAM microphysics is given.",
    "ntu_ccnty": "Background aerosol of the NTU microphysics (`mp_physics = 56`): 1 marine, 2 clean continental, 3 average continental, 4 urban.",
    "snicar_lap_table": "File with fixed deposition of soot and dust on snow, for `snicar_lap_opt = 1`; empty takes the shipped table, which deposits nothing.",
    "snicar_lap_series": "The deposition producer's `receipt.json`, required by `snicar_lap_opt = 2`, which deposits soot and dust on snow from a time series.",
    "noahmp_wetland": "Noah-MP: 1 adds a wetland store that fills, evaporates and spills (Zhang et al. 2022); needs `opt_run` 1, 2 or 5 and its static maps. Experimental.",
    "noahmp_snow_tinit": "Starting snow temperature profile of Noah-MP: 1 is WRF's, 2 is the profile that verified warmer over snow; an exact run uses 1.",
    "wtddt": "Minutes between groundwater updates of Noah-MP's MMF scheme.",
    "seaice_albedo_default": "Albedo of sea ice where `seaice_albedo_opt = 0`.",
    "rdmaxalb": "`true` takes the maximum snow albedo from the static data; `false` takes it from the land-use table.",
    "nssl_2moment_on": "NSSL microphysics: 1 predicts number as well as mass, 0 mass only, -1 what the chosen `mp_physics` means in WRF.",
    "wdm6_hail_opt": "WDM6 microphysics: 1 treats the dense ice category as hail, 0 as graupel (WRF `hail_opt`).",
    "wdm6_ccn_conc": "WDM6 microphysics: starting number of cloud condensation nuclei per cubic metre (WRF `ccn_conc`).",
    "surface_radiation_policy": "`required` stops a run whose land surface would read radiation nothing computed; `wrf_compat_zero` reads zero there, for experiments only.",
    "adaptive_nest_lattice": "With the adaptive clock and nests, `true` picks a shorter outer step when that saves nested steps; it changes the answer.",
    "num_urban_hi": "Number of building-height bins the urban canopy reads.",
    "rrtmg_cloud_optics_form": "Cloud droplet and ice radii in legacy RRTMG: `wrf_461` or NOAA's `noaa_wrf39`.",
    "rrtmg_smoke_manifest": "File describing a prescribed smoke layer that the legacy RRTMG shortwave sees; empty has none. The smoke does not move with the wind.",
    "bl_mynn_mixaerosols": "1 makes the MYNN boundary layer mix the Thompson aerosol numbers.",
    "bl_mynn_mixnumcon": "1 makes the MYNN boundary layer mix the cloud and ice number concentrations.",
    "tempo_version": "TEMPO microphysics: `v3.2.5` is upstream's release; `v3.0.3` is the version RRFS v2 pins.",
    "tempo_hailhyperaware": "TEMPO microphysics v3.2.5: `true` splits graupel from hail (hail-hyperaware), as upstream TEMPO does.",
    "tempo_ml_for_bl_nc": "TEMPO microphysics: `true` takes the droplet number of subgrid clouds from TEMPO's trained network.",
    "tempo_surface_emission_before": "TEMPO microphysics: `true` adds the surface aerosol emission before the physics, not after it.",
    "satmedmf_options": "Version of the GFS boundary layer: `hr4`, or `gfs_v17` for GFS v17's code and options.",
    "oz_phys_2015": "`true` carries ozone with GFS's 2015 ozone chemistry and its monthly forcing. Off by default.",
    "h2o_phys": "`true` adds GFS's stratospheric water-vapour chemistry. Off by default.",
    "gfs_photochem_precision": "Precision of the two GFS chemistry schemes: `double`, or `single` in fast numerics.",
    "tempo_inner_seconds": "TEMPO microphysics (experimental): longest inner step in seconds; a longer model step calls TEMPO several times. 0 is one call per step.",
    "tempo_sedi_semi": "TEMPO microphysics (experimental): 1 lets rain and ice fall by the semi-Lagrangian method; -1 and 0 keep the explicit one.",
    "tempo_decfl": "TEMPO microphysics: Courant limit of the semi-Lagrangian fall; 0 is TEMPO's own, 10.",
    "physics_order": "Experimental: `gfs_v17` runs the physics in GFS v17's order; `wrf` is WRF's.",
    "thompson_table_dir": "Folder with Thompson microphysics tables to use in place of the shipped ones.",
    "aer_type": _AER2 + "aerosol type, 1 rural, 2 urban or 3 maritime.",
    "aer_aod550_opt": _AER2 + "optical depth at 550 nm from `aer_aod550_val` (1) or from the file (2).",
    "aer_angexp_opt": _AER2 + "Angstrom exponent from `aer_angexp_val` (1), from the file (2) or from the type (3).",
    "aer_ssa_opt": _AER2 + "single-scattering albedo from `aer_ssa_val` (1), from the file (2) or from the type (3).",
    "aer_asy_opt": _AER2 + "asymmetry factor from `aer_asy_val` (1), from the file (2) or from the type (3).",
    "aer_aod550_val": _AER2 + "optical depth at 550 nm, one value everywhere.",
    "aer_angexp_val": _AER2 + "Angstrom exponent, one value everywhere.",
    "aer_ssa_val": _AER2 + "single-scattering albedo, one value everywhere.",
    "aer_asy_val": _AER2 + "asymmetry factor, one value everywhere.",
    "aer_auxinput15": _AER2 + "file with the gridded aerosol fields (WRF `auxinput15_inname`).",
    "aer_auxinput15_interval": _AER2 + "seconds between the times of that file; 0 reads one time.",
    "noahmp_melt_reset_esat": "Noah-MP over melting snow: `true` computes the saturation vapour pressure again at the reset ground temperature." + _NOT_EXACT,
    "mynn_boulac_down_sign": "MYNN boundary layer: `true` corrects the sign of the last step of the downward mixing length." + _NOT_EXACT,
    "pbl_boulac_down_sign": "BouLac and k-epsilon boundary layers: `true` corrects the same sign." + _NOT_EXACT,
    "ocean_levels": _PWP + "number of ocean levels, 2 to 256.",
    "ocean_analysis": "File with an ocean analysis that the mixed-layer or 3-D PWP ocean starts from; empty starts from the profile or depth settings below.",
    "ocean_analysis_source": "Which model wrote `ocean_analysis`.",
    "ocean_mld_climatology": "Starting mixed-layer depth without an ocean analysis: `woa18` is the World Ocean Atlas month, `configured_uniform_mld` is `oml_hml0` everywhere.",
    "omdt": _PWP + "longest ocean step, in minutes.",
    "ocean_z": _PWP + "depths in metres of a starting profile given in the run file.",
    "ocean_t": _PWP + "temperatures in kelvin of that profile.",
    "ocean_s": _PWP + "salinities of that profile.",
    "oml_hml0": _OML + "starting depth in metres; 0 or less takes it from the input.",
    "oml_gamma": _OML + "temperature lapse rate below the mixed layer, kelvin per metre.",
    "oml_relaxation_time": _OML + "seconds over which it relaxes to its starting state; 0 never does.",
    "force_read_thompson": "Thompson microphysics: `true` reads the tables from file and stops if they are missing.",
    "write_thompson_tables": "Thompson microphysics: `true` keeps computed tables on disk for the next run.",
    "write_thompson_mp38table": "`true` keeps the hail-aware Thompson table (`mp_physics = 38`) on disk.",
    "chem_adv_opt": "Transport of the chemistry and smoke fields: 1 positive-definite, 2 monotonic, 3 WENO fifth order, 4 WENO fifth order with the positive-definite limiter.",
    "chem_mix2_off": "`true` leaves the chemistry and smoke fields out of horizontal mixing.",
    "chem_mix6_off": "`true` leaves the chemistry and smoke fields out of the sixth-order filter.",
    "chemdt": "Minutes between chemistry calls; 0 is every step.",
    "kemit": "Number of model layers that take emissions.",
    "biomass_burn_opt": "Fire emission option of the chemistry and smoke runs (WRF `&chem`); 0 has none.",
    "plumerisefire_frq": "Minutes between plume-rise calculations of fire smoke.",
    "dmsemis_opt": "Sea emission of dimethyl sulphide; only 0, off, is supported.",
    "vertmix_onoff": "1 mixes the chemistry and smoke fields vertically; 0 does not.",
    "dust_alpha": "AFWA dust: factor on the dust emission.",
    "dust_gamma": "AFWA dust: exponent of the soil erodibility.",
    "dust_smtune": "AFWA dust: factor on the soil moisture effect.",
    "dust_ustune": "AFWA dust: factor on the friction velocity.",
    "plume_fire_properties": "What sizes a smoke plume: `frp`, the measured fire power, or `landuse`, WRF-Chem's table.",
    "aer_drydep_opt": "111 deposits smoke at the ground as HRRR-Smoke does; 0 deposits none for fields without a scheme of their own.",
    "nfmc": "Fire: number of fuel moisture classes.",
    "fmep_decay_tlag": "Fire: hours over which assimilated fuel moisture corrections fade.",
    "fs_array_maxsize": _FIRE + "most embers in the air at one time.",
    "fs_firebrand_gen_lim": _FIRE + "most embers released at one time; 0 turns spotting off.",
    "fs_firebrand_gen_dt": _FIRE + "model steps between releases.",
    "fs_firebrand_gen_levels": _FIRE + "number of release heights between 1 m and `fs_firebrand_gen_maxhgt`.",
    "fs_firebrand_gen_maxhgt": _FIRE + "highest release height, metres above ground.",
    "fs_firebrand_gen_levrand": _FIRE + "`true` releases at random heights.",
    "fs_firebrand_gen_levrand_seed": _FIRE + "seed of those random heights.",
    "fs_firebrand_gen_mom3d_dt": _FIRE + "model steps an ember drifts without mass after its release.",
    "fs_firebrand_gen_prop_diam": _FIRE + "starting ember diameter, mm.",
    "fs_firebrand_gen_prop_effd": _FIRE + "starting effective ember diameter, mm.",
    "fs_firebrand_gen_prop_temp": _FIRE + "starting ember temperature, K.",
    "fs_firebrand_gen_prop_tvel": _FIRE + "starting fall speed, m/s.",
    "fs_firebrand_dens": _FIRE + "ember density, g per cubic metre.",
    "fs_firebrand_dens_char": _FIRE + "char density, g per cubic metre.",
    "fs_firebrand_max_life_dt": _FIRE + "longest ember life, in model steps.",
    "fs_firebrand_land_hgt": _FIRE + "height above ground at which an ember has landed, metres.",
    "trackember": _FIRE + "`true` writes the properties of every ember, for tests.",
    "waves_options": "Settings of the wave model named by `waves`, as a table; `--waves-options` gives the same.",
    "seaice_prognostic": _ICE + "`true` lets the ice of a domain that contains some grow and melt.",
    "seaice_initial_thickness": _ICE + "starting thickness in metres where the source gives none; another number than 1 holds everywhere.",
    "seaice_new_ice_thickness": _ICE + "thickness in metres of newly formed ice.",
    "seaice_ocean_heat_flux": _ICE + "heat from the ocean into the ice, W per square metre.",
    "seaice_threshold": _ICE + "water colder than this many kelvin becomes ice at the start; 100 converts none.",
    "seaice_thickness_default": _ICE + "thickness in metres that the land surface uses when `seaice_thickness_opt = 0`.",
    "seaice_snowdepth_min": _ICE + "least snow depth on ice, metres.",
    "seaice_snowdepth_max": _ICE + "most snow depth on ice, metres.",
    "smoke_off_reason": "Written by the planner when it turns smoke off for want of room; not for a run file.",
    "diag_int": "HRRR climate statistics: minutes per window of temperature, moisture and radiation.",
    "wind_int": "HRRR climate statistics: minutes per window of wind.",
    "ifsnow": "Slab land surface (`sf_surface_physics = 1`): 1 holds snow-covered ground at or below 0 C.",
    "cam_abs_freq_s": "CAM radiation: seconds between full computations of clear-sky longwave absorption.",
    "afwa_icing_opt": _AFWA + "1 writes the aircraft icing fields.",
    "afwa_ptype_ccn_tmp": _AFWA + "temperature in kelvin at which ice forms, for precipitation type.",
    "afwa_ptype_tot_melt": _AFWA + "energy in J/kg that melts all falling ice, for precipitation type.",
    "p_lev_diags_dfi": _LEVELS + "1 also writes the pressure levels while the digital filter runs.",
    "z_lev_diags_dfi": _LEVELS + "1 also writes the height levels while the digital filter runs.",
    "press_levels": _LEVELS + "the pressures, in Pa, at most 100.",
    "z_levels": _LEVELS + "the heights, in metres, at most 100.",
    "use_tot_or_hyd_p": _LEVELS + "interpolate on total (1) or hydrostatic (2) pressure.",
    "extrap_below_grnd": _LEVELS + "below ground write the missing value (1) or extrapolate (2).",
    "p_lev_missing": _LEVELS + "value written where a pressure level has none.",
    "z_lev_missing": _LEVELS + "value written where a height level has none.",
    "dfi_savehydmeteors": _DFI + "1 keeps the starting cloud and rain; 0 lets the filter change them.",
    "dfi_cutoff_seconds": _DFI + "shortest period kept, in seconds.",
    "dfi_bckstop_seconds": _DFI + "how far back the filter runs, as negative seconds from the start.",
    "dfi_fwdstop_seconds": _DFI + "how far forward the filter runs, seconds from the start.",
    "dfi_write_filtered_input": _DFI + "`true` writes the filtered start as a file.",
    "dfi_write_dfi_history": _DFI + "`true` writes history while the filter runs.",
    "time_step_dfi": _DFI + "its time step in whole seconds; -1 takes the model's.",
    "dfi_constant_bc": _DFI + "`true` holds the edges fixed while the filter runs.",
    "dfi_time_dim": _DFI + "most steps the filter may take.",
    "rrtmg_aer3_source": "Aerosol optics under `aer_opt = 3`: `operational_fork` is HRRR's code, `wrf_461` stock WRF's.",
    "mean_freq": "Unit of `mean_interval` for time-mean output: 1 seconds, 2 minutes, 3 hours, 4 days, 5 calendar months; 0 is off.",
    "mean_interval": "Length of each time mean, in the unit `mean_freq` names.",
    "pxlsm_smois_init": "Pleim-Xiu land surface: starting soil moisture from the analysis (0) or from land-use moisture availability (1).",
    "pxlsm_modis_veg": "Pleim-Xiu land surface: 1 takes the vegetation fraction from the lower-boundary file.",
    "io_form_sgfdda": "Format of the surface nudging file; 2, NetCDF, is the one read.",
    "fft_filter_lat": "Latitude-longitude global grid: latitude in degrees poleward of which short waves are filtered.",
    "tofd_factor": "Size of the small-scale terrain drag that `kim_tofd` adds in the surface layer.",
    "shinhong_version": "Shin-Hong boundary layer (`bl_pbl_physics = 11`): code of WRF 4.8.0 (`wrf_480`) or 4.6.1 (`wrf_461`).",
    "shinhong_nonlocal_flux": "Shin-Hong, WRF 4.8.0: `true` adds the transport by large eddies.",
    "shinhong_scu_mixing": "Shin-Hong, WRF 4.8.0: `true` adds mixing from the tops of stratocumulus.",
    "shinhong_ke_dissipation": "Shin-Hong, WRF 4.8.0: `true` returns dissipated wind energy as heat.",
    "mynn_fixes_v61": "MYNN boundary layer: `true` has the fixes of NCAR's v6.1." + _NOT_EXACT,
}

#: Pages in the order a reader should be sent to them.
_FIRST = ("CONFIGURATION.md", "PHYSICS.md", "WRF-NAMELIST-VALUES.md", "OUTPUT-VARIABLES.md")
_NOT_PAGES = ("internal", "receipts", "dev", "wrf-reference", "validation", "rules")


def settings():
    """``(name, default)`` of every public setting, in the order the code declares them.

    The default is the plain run's in every process: one whose arithmetic is strict declares another
    for a few names (:func:`exact_defaults`), and the page written there read "wrf_480".
    """
    from woof.config import RunConfig
    plain = {}
    for name, text in exact_defaults().items():
        chosen = next((n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.IfExp)), None)
        if chosen is not None and isinstance(chosen.body, ast.Constant):
            plain[name] = chosen.body.value
    rows = []
    for field in dataclasses.fields(RunConfig):
        if field.name.startswith("_"):
            continue
        value = field.default
        if value is dataclasses.MISSING:
            value = (None if field.default_factory is dataclasses.MISSING
                     else field.default_factory())
        rows.append((field.name, plain.get(field.name, value)))
    return rows


def exact_defaults():
    """Names whose default an exact (strict) process changes, by what the code says."""
    tree = ast.parse((ROOT / "woof" / "config.py").read_text(encoding="utf-8"))
    run = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "RunConfig")
    return {node.target.id: ast.unparse(node.value) for node in run.body
            if isinstance(node, ast.AnnAssign) and node.value is not None
            and "CORRECT_KEYS_DEFAULT" in ast.unparse(node.value)}


def pages():
    """``{path under docs/public or its relative link: the words the page has}``."""
    found = {}
    public = ROOT / "docs" / "public"
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]:
        inside = path.relative_to(ROOT).parts[:-1]
        if any(part in _NOT_PAGES for part in inside) or path.name == "SETTINGS.md":
            continue
        try:
            link = path.relative_to(public).as_posix()
        except ValueError:
            link = ("../" + path.relative_to(ROOT / "docs").as_posix()
                    if inside else "../../README.md")
        found[link] = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*",
                                     path.read_text(encoding="utf-8")))
    order = {name: rank for rank, name in enumerate(_FIRST)}
    return dict(sorted(found.items(), key=lambda row: (
        order.get(row[0], len(order)), row[0].startswith(".."), row[0])))


def undocumented():
    """Settings with no sentence here and no page that names them."""
    read = pages()
    return [name for name, _ in settings()
            if name not in SENTENCES and not any(name in words for words in read.values())]


def _shown(name, value, exact):
    if name == "ra_call_offset":
        return "-1; 0 in an exact run"       # woof.radiation_phase gives it when the file is read
    if name in exact:
        # Shown as the value a plain run reads, as for any other setting: solar_generation's is a word, not true.
        return _shown(name, value, ())
    if value is None:
        return "not set"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"' if value else "empty"
    if isinstance(value, (tuple, list, dict)) and not value:
        return "empty"
    return f"{value:g}" if isinstance(value, float) else str(value)


_HEAD = """# Every run-file setting

Written by `python -m woof.settings_page --page docs/public/SETTINGS.md` from the
code; `tests/test_settings_page.py` fails when a setting is missing here or has
neither a sentence nor a page. The settings stand in `[shared]` for every domain, or in a `[[domain]]`
table for one, where that page allows it. A link leads to the page that explains
the setting; [CONFIGURATION.md](CONFIGURATION.md) also covers the run file's other
tables. Combinations are checked when the file is read: `woof check RUN.toml`
names what does not fit. A default is the one of a file that leaves the setting
out; `woof domain` and the physics profiles write values of their own.

| Setting | Default | What it does |
|---|---|---|
"""


def settings_page():
    exact, read = exact_defaults(), pages()
    rows = []
    for name, value in settings():
        text = SENTENCES.get(name)
        if text is None:
            link = next((link for link, words in read.items() if name in words), None)
            text = "No sentence yet." if link is None else f"[{link.rsplit('/', 1)[-1]}]({link})"
        rows.append(f"| `{name}` | {_shown(name, value, exact)} | {text} |")
    return _HEAD + "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m woof.settings_page",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--page", type=Path, required=True, help="where to write the page")
    args = parser.parse_args(argv)
    args.page.write_text(settings_page(), encoding="utf-8", newline="\n")
    print(f"wrote {args.page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
