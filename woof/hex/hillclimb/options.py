# SPDX-License-Identifier: Apache-2.0
"""The hill-climb option catalogue: every option the engine has, generated from the engine's own option tables.

    woof hex hillclimb options [--id ID] [--allowed] [--json]      read the catalogue
    woof hex hillclimb schema [--out DIR]                           the recipe JSON Schema
    PYTHONPATH=src python tools/build_hillclimb_options.py           regenerate the packaged files

Nothing here is a hand-kept list of options.  The option rows come from:

* ``argparse``: every flag of every ``woof hex`` door (``woof.hex.cli.build_parser``), one row per destination,
  ``<door words joined by '.'>.<dest>`` (``forecast.dt``, ``global.vertical_spec``, ``chem-sources.fetch.output``);
* the dycore configuration type the forecast's ``--dynamics KEY=VALUE`` sets (``woof.hex.config_v841``), less the
  attributes another flag carries (``run_cuda_v841_forecast._FLAG_CARRIED_DYNAMICS``): ``dyn.<config name>``;
* every ``GPUWM_*`` and ``WOOF_*`` environment word named as a string in woof.hex's code, and in the woof engine's GFS v17 physics
  modules (the ``gfs_v17`` physics switches): ``env.<NAME>``;
* the ``gfs_v17`` row of the physics suite table (``woof/hex/data/profiles/mpas-physics-suites.v1.json``): its scheme
  selectors and GFS namelist words, fixed by the bench: ``suite.gfs_v17.<word>``;
* the ``gfs_v17`` derivative door's tendency multipliers (``woof.hex.ad.gfs_v17_door.PARAMS``): ``mult.<field>``;
* the differentiable physics constants (``woof.hex.ad.params``): ``param.<name>``;
* woof's namelist contract (``woof.namelist_contract``), the ArWen physics hex runs on its WOOF-ArWen rows:
  ``arwen.<group>.<key>``.

What the generator adds to each row comes from :data:`RULES` (a short table of id patterns: is the option in the
bench's track, may a recipe set it, its class, its range) and :data:`COSTS` (measured costs, each with its source;
everything else is labelled estimated).  A new engine option lands in the catalogue the next time it is generated,
classed "unreviewed" and not allowed until a rule names it; ``tests/test_hillclimb_options.py`` fails while the
packaged catalogue lacks an option the engine has.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import re
import sys
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "gpuwm-hex.hillclimb-options/1"
RECIPE_SCHEMA_ID = "gpuwm-hex-hillclimb-recipe/1"
BENCH = "hex-gfs_v17-60km"
PACKAGE_DATA = "data/hillclimb"
CATALOGUE_FILE = "options.v1.json"
RECIPE_SCHEMA_FILE = "recipe.schema.v1.json"
#: The environment word that carries the tendency multipliers into the forecast (woof.hex.tendency_multipliers).
TENDENCY_ENV = "WOOF_HEX_TENDENCY_MULTIPLIERS"
#: The doors the track runs: the global door builds the case, the forecast door runs it (``--forecast-arg``).
TRACK_DOORS = ("forecast", "global")
#: The doors the climb's gradient runs (hillclimb grad), on the same start.
GRADIENT_DOORS = ("param-grad", "sensitivity", "tangent", "adjoint-test")
#: Words the catalogue leaves out: the benchmark's own door is not an engine option.
SKIP_DOORS = ("hillclimb",)
CLASSES = ("ml", "physics", "dynamics", "numerics", "io", "data-in", "control")
#: Environment words a customer may see and set.  Every other GPUWM_* or WOOF_* word is a speed or memory setting of our own
#: cards and kernels: "customer": false, so a site leaves it out of what a customer sees and refuses it from a
#: customer by name (customers are never told which card runs their job), while owners keep it.
CUSTOMER_ENV = ("WOOF_GFS_V17_LAND_HEAT",)

#: woof engine modules whose GPUWM_* and WOOF_* words are the gfs_v17 physics switches (paths under the woof package).
ENGINE_GFS_MODULES = re.compile(r"^(core/(gfs_|noahmp_gfs|sf_gfs|tempo_gfs)|ad/(gfs|gfsv17|tempo_gfs))")
_ENV_WORD = re.compile(r"^(?:GPUWM|WOOF)_[A-Z0-9_]*[A-Z0-9]$")


# ---------------------------------------------------------------------------------------------------------------
# What the bench says about an option: ordered rules, the first whose pattern matches the id wins.
# ---------------------------------------------------------------------------------------------------------------

def _rule(pattern: str, **fields: Any) -> tuple[re.Pattern, dict[str, Any]]:
    return re.compile(pattern), fields


def _tokens(*words: str) -> str:
    """An env id pattern matching any of ``words`` as a whole underscore-separated token of the GPUWM_ or WOOF_ name."""
    return r"^env\.(?:GPUWM|WOOF)_(?:[A-Z0-9]+_)*(?:" + "|".join(words) + r")(?:_[A-Z0-9]+)*$"


_RUNNER = dict(in_track="runner", allowed=False, cls="io",
               reason="set by the bench runner (paths, cards, output, the case's cycle and length)")
_DATA_IN = dict(in_track="yes", allowed=False, cls="data-in",
                reason="brings data into the run (analysis, increments, nudging, restarts, files): the bench allows "
                       "no nudging and no data beyond the case's own start")
_SUITE = dict(in_track="fixed", allowed=False, cls="physics",
              reason="the bench fixes the suite (gfs_v17) and its scheme selection")
_OTHER_ROUTE = dict(in_track="no", allowed=False, cls="control",
                    reason="leaves the gfs_v17 global track (another route or a shape the bench does not run)")

#: (id pattern, what the bench says). ``values`` narrows an enum; ``range`` is [min, max] for a number; ``step``
#: names a divisibility rule the runner checks.
RULES: tuple[tuple[re.Pattern, dict[str, Any]], ...] = (
    _rule(r"^ml\.", in_track="yes", allowed=True, cls="ml",
          reason="ML track. Use a registered training manifest to exclude locked cases and scored observations."),
    # --- the climb's own forward knobs -----------------------------------------------------------------------
    _rule(r"^mult\.", in_track="yes", allowed=True, cls="physics", range=[0.5, 1.5],
          reason="a multiplier on one tendency the gfs_v17 physics hands the dynamics (1 = the default forecast)"),
    # --- forecast door: tunables ------------------------------------------------------------------------------
    _rule(r"^forecast\.dt$", in_track="yes", allowed=True, cls="dynamics",
          values=[60, 72, 75, 80, 90, 100, 120, 144, 150, 180, 200, 225, 240, 300, 360],
          reason="the model step in seconds; it must divide the hourly radiation (the mesh's own 360 s is the "
                 "largest MPAS-A's 6 s/km rule gives at 60 km)"),
    _rule(r"^forecast\.time_integration_order$", in_track="yes", allowed=True, cls="dynamics"),
    _rule(r"^forecast\.acoustic_substeps$", in_track="yes", allowed=True, cls="dynamics", range=[2, 8]),
    _rule(r"^forecast\.radiation_seconds$", in_track="yes", allowed=True, cls="physics",
          values=[600, 720, 900, 1200, 1800, 3600],
          reason="radiation cadence in seconds; a multiple of the step that divides the hour (gfs_v17 sets 3600)"),
    _rule(r"^forecast\.(monotonic|rayleigh_u|horiz_mixing)$", in_track="yes", allowed=True, cls="dynamics"),
    _rule(r"^forecast\.cam_coefficient$", in_track="yes", allowed=True, cls="dynamics", range=[0.0, 0.25]),
    _rule(r"^forecast\.cam_damping_levels$", in_track="yes", allowed=True, cls="dynamics", range=[0, 12]),
    _rule(r"^forecast\.damping_start_m$", in_track="yes", allowed=True, cls="dynamics", range=[12000.0, 30000.0]),
    _rule(r"^forecast\.max_wind$", in_track="yes", allowed=True, cls="dynamics", range=[60.0, 250.0]),
    _rule(r"^forecast\.pbl_cadence$", in_track="yes", allowed=False, cls="physics",
          reason="unverified on the gfs_v17 route: 0.7.10 refuses --pbl-cadence SECONDS on the MPAS suite route, "
                 "which takes its PBL interval from the physics namelist"),
    _rule(r"^forecast\.(numerics)$", in_track="yes", allowed=True, cls="numerics"),
    _rule(r"^forecast\.physics_mode$", in_track="yes", allowed=True, cls="physics",
          reason="'correct' (the default) applies the engine's corrections to the schemes; 'exact' runs them as "
                 "their authors wrote them"),
    _rule(r"^forecast\.physics_correct_skip$", in_track="yes", allowed=True, cls="physics"),
    _rule(r"^forecast\.(sppt|skeb|stochastic)$", in_track="yes", allowed=True, cls="physics",
          reason="seeded stochastic physics; the run is repeatable from its seed"),
    _rule(r"^forecast\.ocean_mode$", in_track="yes", allowed=True, cls="physics", values=["prescribed", "prognostic"],
          reason="'pwp' and 'coupled' need ocean files the bench does not freeze"),
    _rule(r"^forecast\.(pwp_options|ice_owner)$", in_track="yes", allowed=True, cls="physics"),
    _rule(r"^forecast\.uh_layers$", in_track="yes", allowed=True, cls="io", reason="a diagnostic; no effect on the "
          "scored fields"),
    # --- forecast door: what leaves the track or brings data in ----------------------------------------------
    _rule(r"^forecast\.(physics_suite|physics|physics_backend|physics_profile|physics_namelist|physics_pin_set|"
          r"physics_default_backend|convection|preset|licence_opt_in|ngw)$", **_SUITE),
    _rule(r"^forecast\.(analysis|analysis_work|iau|iau_.*|da_analysis|jedi_background|restart_from|lbc_dir|"
          r"stream_input|remap|remap_.*|pwp_analysis|pwp_analysis_source|pwp_profile|wave_input|coupled_ocean_.*|"
          r"no_coupled_ocean_sst_match|source_table|training_.*|chemistry_config|wind_farms)$", **_DATA_IN),
    _rule(r"^forecast\.(local_timestep.*|fullstep_.*|no_fullstep_local_timestep|waves|waves_options|"
          r"wave_options|members|nest_triggers|tc_climate|hosts|samehost_.*)$", **_OTHER_ROUTE),
    _rule(r"^forecast\.dynamics$", in_track="yes", allowed=False, cls="dynamics",
          reason="set each dynamics option as dyn.<config name>; the runner writes --dynamics"),
    _rule(r"^forecast\.(balance_series|boundary_fingerprint_every|brand|case_label|checkpoint_hours|"
          r"device_bytes_per_cell|device_fixed_mib|fingerprint_every|gpuwm_checkout|grid|headroom_mib|history_codec|"
          r"history_every_minutes|history_field|history_from_minutes|history_ozone|hours|icechunk_store|init|"
          r"init_source|invariant|jedi_soil_levels|member_buffers|memory_margin|mesh|model_label|mpas_source|native_physics_library|"
          r"native_physics_tables|native_pool_reader|no_card|no_invariant|no_products|orographic_statistics|out|"
          r"output_config|output_format|physics_resources|preflight|products_detached|receipt|record_all|repo|"
          r"scratch|start_time|static|stop_on_refusal|store|stream_list_directory|streams|view_label)$", **_RUNNER),
    _rule(r"^forecast\.", in_track="yes", allowed=False, cls="control",
          reason="unreviewed for the bench: a forecast-door flag no rule in woof.hex.hillclimb.options.RULES names "
                 "yet; not allowed until one classes it"),
    # --- global door ------------------------------------------------------------------------------------------
    _rule(r"^global\.(numerics)$", in_track="yes", allowed=False, cls="numerics",
          reason="set it as forecast.numerics (the forecast door reads it)"),
    _rule(r"^global\.(physics_row|vertical_spec)$", **{**_SUITE,
          "reason": "the bench fixes the suite and its 55 levels"}),
    _rule(r"^global\.(source|staged|lead_hours|from_last_hour|member|lagged|members|accept_licence|cycle|"
          r"observation_config|chemistry_config|wind_farms|waves|waves_options|stochastic|stochastic_seed|sppt|"
          r"skeb|rebuild_init)$", **_DATA_IN),
    _rule(r"^global\.(brand|cache_dir|cards_per_member|devices|ensemble_percentiles|export_field_set|forecast_arg|"
          r"geog|history_every_minutes|hours|icechunk_store|init_jobs|json|list|max_wait_minutes|members_per_card|"
          r"memory_margin|model_label|output_config|output_format|poll_seconds|prepare_ahead|row|skip|stage|table|"
          r"view_label|work_dir)$", **_RUNNER),
    _rule(r"^global\.", in_track="yes", allowed=False, cls="control",
          reason="unreviewed for the bench: a global-door flag no rule in woof.hex.hillclimb.options.RULES names yet"),
    # --- the gradient doors -----------------------------------------------------------------------------------
    _rule(r"^(param-grad|sensitivity|tangent|adjoint-test)\.", in_track="gradient", allowed=False, cls="control",
          reason="an option of the derivative door `hillclimb grad` runs; not a forecast option"),
    # --- dycore configuration through --dynamics --------------------------------------------------------------
    _rule(r"^dyn\.config_(iau_option)$", **_DATA_IN),
    _rule(r"^dyn\.config_(physics_suite|moist_physics|microp_scheme|lsm_scheme|pbl_scheme|sfclayer_scheme|"
          r"radt_cld_scheme|radt_lw_scheme|radt_sw_scheme|gwdo_scheme)$", **_SUITE),
    _rule(r"^dyn\.config_(les_.*|mix_.*|surface_heat_flux|surface_moisture_flux|surface_drag_coefficient)$",
          **{**_OTHER_ROUTE, "reason": "idealised LES forcing; not the real-data global route"}),
    _rule(r"^dyn\.config_gpu_aware_mpi$", **_RUNNER),
    _rule(r"^dyn\.config_epssm$", in_track="yes", allowed=False, cls="dynamics",
          reason="ignored since MPAS-A v8.4.1 (config_v841 LegacyEpssmIgnored): the level-dependent "
                 "config_epssm_minimum/maximum/transition_* set the off-centering"),
    _rule(r"^dyn\.config_(coef_3rd_order|apvm_upwinding|smdiv|epssm|xnutr|visc4_2dsmag|smagorinsky_coef|"
          r"del4u_div_factor|len_disp|epssm_minimum|epssm_maximum|epssm_transition_bottom_z|epssm_transition_top_z|"
          r"h_.*_eddy_visc.*|v_.*_eddy_visc.*)$", in_track="yes", allowed=True, cls="dynamics", range="positive"),
    _rule(r"^dyn\.config_(dynamics_split_steps|split_dynamics_transport|scalar_advection|positive_definite|"
          r"scalar_adv_order|scalar_vadv_order|divergence_damping|h_ScaleWithMesh|vertical_mixing|curvature_terms|"
          r"terrain_following)$", in_track="yes", allowed=True, cls="dynamics"),
    _rule(r"^dyn\.", in_track="no", allowed=False, cls="control",
          reason="an identity field of the configuration type, not a dynamics option"),
    # --- environment words ------------------------------------------------------------------------------------
    _rule(r"^env\." + TENDENCY_ENV + "$", in_track="yes", allowed=False, cls="physics",
          reason="set it through mult.<field>; the runner writes this word"),
    # Environment words are matched on their underscore-separated tokens (_TOKENS), so WAVE5 is not WAVE.
    _rule(_tokens("DIR", "PATH", "ROOT", "URL", "FILE", "CACHE", "DATA", "HOME", "CXX", "RECEIPT", "SNAPSHOT",
                  "LOG", "OUT", "LIBRARY", "TABLE", "TABLES", "CARD", "QUEUE", "TICKET", "MULTIHOST", "LIVE", "KEEP",
                  "FAULT", "TOKEN", "SSH", "PORT", "ADDRESS", "BACKEND", "COLUMNS", "GRID", "ASSETS", "RESOURCES",
                  "PREWARM", "AOT", "NVRTC", "IMPORT", "GATE", "SITE", "HISTORY", "CHECKPOINT", "RESTART", "WRITER",
                  "PRINT", "VERBOSE", "DEBUG", "TRACE", "PROFILE", "TELEMETRY", "TIMING", "CENSUS", "LEDGER", "DOCTOR",
                  "TEST", "OFFLINE", "FETCH", "DOWNLOAD", "VERIFY", "FHZERO", "RADAR", "HAILCAST", "OBSERVATION",
                  "OBS", "SCORECARD", "SCORING", "PAIR", "STORE", "GLOBE", "RENDER", "PRODUCT", "PRODUCTS", "EXPORT",
                  "NETCDF", "FRAME", "FRAMES", "DIAG", "CPU", "THREADS", "PROCESSES", "GC", "PIN", "SHARE",
                  "MEMLOG", "MEMCENSUS", "RESTARTED", "STALL"),
          **{**_RUNNER, "reason": "paths, cards, output, logging, fetching or test words: set by the runner or not "
                                  "at all; none changes the scored fields"}),
    _rule(_tokens("IAU", "JEDI", "NUDGE", "NUDGING", "FDDA", "ANALYSIS", "RECENTRE", "RECENTER", "DA", "PLANT",
                  "MET", "INTERMEDIATE", "OZONE"),
          **{**_DATA_IN, "reason": "reads a file into the forecast (an analysis, increment, learned model, external "
                                   "tendency or table): the bench brings no data beyond the case's own start"}),
    _rule(r"^env\.(?:GPUWM|WOOF)_HEX_(LEARNED_CORRECTION(_ARCH|_SCALE)?|EXTERNAL_TENDENCY|NEURAL_PBL(_DRY_GATE)?)$",
          **{**_DATA_IN, "reason": "a raw checkpoint or rate table has no training provenance. Use ml.weights "
                                   "with a registered manifest to exclude test cases and scored observations"}),
    _rule(_tokens("AD", "STAB", "STABILIZE", "TL", "TAPE", "ADJOINT", "OFFLOAD", "SPILL", "DERIV", "GRAD", "TWIN",
                  "DOT", "HEXAD", "CKPT"),
          in_track="gradient", allowed=False, cls="numerics",
          reason="a derivative door's word; the forecast does not read it"),
    _rule(_tokens("MOVING", "LTS", "LOCAL", "RRFS", "HRRR", "NEST", "REGION", "REGIONAL", "OCEAN", "WAVE", "WAVES",
                  "ENSEMBLE", "MEMBER", "SAMEHOST", "P2P", "CHEM", "S2S", "TC", "CYCLE", "LBC", "BOUNDARY", "MYNN",
                  "THOMPSON", "WSM6", "P3", "ISHMAEL", "NTIEDTKE", "GF", "RUC", "T16", "LES", "SHOWCASE", "COUNTRY",
                  "SWATH", "ZOOM", "MESH", "STATIC", "INIT", "PREP", "AMD", "MPI", "NCCL", "RCCL", "HOSTS", "RANK",
                  "HALO", "PARTITION", "KIM", "WIND", "ARWEN", "NSSL", "NOAH", "MPAS", "CASCADE", "GDT101",
                  "AUTOPHYSICS", "URBAN", "PWP", "ICE", "EXCHANGE", "TRANSPORT"),
          **_OTHER_ROUTE),
    _rule(r"^env\.WOOF_GFS_V17_NOAHMP_OPTIONS$", in_track="yes", allowed=False, cls="physics",
          reason="unreviewed for the bench: a set of Noah-MP option words (\"CRS=1,RUN=3\", woof 3.0.17 and later), "
                 "not a switch"),
    _rule(r"^env\.WOOF_HEX_GFS_SNOW_CONVENTION$", in_track="no", allowed=False, cls="data-in", values=["wps", "raw"],
          reason="a word of the regional and table starts (woof.hex.snow_depth); the gfs_v17 starts do not read it"),
    _rule(r"^env\.(?:GPUWM|WOOF)_(FWD_SPEED|HEX_GFS_V17_.*|GFS_V17_.*|HEX_FAST_.*|GFS_.*|HEX_GFS_.*|RRTMGP_.*|SAMF_.*|"
          r"SATMEDMF_.*|UGWP_.*|HEX_NUMERICS|FAST_.*|HEX_RADIATION_.*|HEX_RRTMGP_.*)$",
          in_track="yes", allowed=True, cls="numerics",
          reason="a gfs_v17 physics, numerics or speed switch the forecast reads"),
    _rule(r"^env\.", in_track="generic", allowed=False, cls="numerics",
          reason="unreviewed for the bench: a generic engine word (speed, memory or validation) with no stated "
                 "effect on the gfs_v17 forecast; a rule in woof.hex.hillclimb.options.RULES allows it"),
    # --- fixed rows -------------------------------------------------------------------------------------------
    _rule(r"^suite\.gfs_v17\.", **_SUITE),
    _rule(r"^param\.", in_track="no", allowed=False, cls="physics",
          reason="a constant of the MPAS-physics route's schemes (MYNN, GSL drag); gfs_v17's GFS physics carries "
                 "none of them"),
    _rule(r"^arwen\.", in_track="no", allowed=False, cls="physics",
          reason="a WRF namelist key of the ArWen physics; the gfs_v17 track reads no WRF namelist"),
    # --- every other door -------------------------------------------------------------------------------------
    _rule(r".", in_track="no", allowed=False, cls="control", reason="an option of a door the track does not run"),
)

#: Measured costs, each with what it was measured on and where it is written.  ``factor`` is the forecast's
#: step time against the track's default (3.27 s per forecast hour at 60 km, 55 levels, 360 s, one RTX PRO 6000
#: Blackwell 96 GB card, warm kernel cache, docs/gfs-v17.md "Time per forecast hour").
COSTS: dict[str, dict[str, Any]] = {
    "env.WOOF_HEX_GFS_V17_FAST_DEFAULT": {
        "basis": "measured", "when": "0", "factor": round(7.480 / 3.27, 3),
        "effect": "the binary64 GFS state: 7.480 s per forecast hour against 3.27 (60 km, 55 levels, 360 s, one "
                  "96 GB card, warm cache, hours 2-6 of a 6 h run)", "source": "docs/gfs-v17.md"},
    "env.GPUWM_FWD_SPEED": {
        "basis": "measured", "when": "1", "factor": round(3.273 / 3.27, 3),
        "effect": "3.273 s per forecast hour against 3.27 (same case)", "source": "docs/gfs-v17.md"},
    "env.WOOF_HEX_FAST_NATIVE_MATH": {
        "basis": "measured", "when": "1 (with WOOF_HEX_FAST_GFS_FOLD=1)", "factor": round(3.385 / 3.27, 3),
        "effect": "3.385 s per forecast hour with WOOF_HEX_FAST_GFS_FOLD=1, against 3.27 (same case)",
        "source": "docs/gfs-v17.md"},
    "env.WOOF_HEX_FAST_GFS_FOLD": {
        "basis": "measured", "when": "1 (with WOOF_HEX_FAST_NATIVE_MATH=1)", "factor": round(3.385 / 3.27, 3),
        "effect": "3.385 s per forecast hour with WOOF_HEX_FAST_NATIVE_MATH=1, against 3.27 (same case)",
        "source": "docs/gfs-v17.md"},
    "global.vertical_spec": {
        "basis": "measured", "when": "gfs-v17-l127", "factor": round(17.87 / 6.94, 3),
        "effect": "127 levels: 17.87 s per forecast hour against 6.94 at 55 levels (binary64 state, 60 km, one 96 GB "
                  "card)", "source": "docs/gfs-v17.md"},
}

#: Estimated costs by pattern, used where :data:`COSTS` has no measured row.
ESTIMATES: tuple[tuple[re.Pattern, dict[str, Any]], ...] = (
    (re.compile(r"^ml\."), {"effect": "architecture and duration dependent, unmeasured"}),
    (re.compile(r"^forecast\.dt$"), {"effect": "step time scales as 360 / dt (more steps for a smaller dt)"}),
    (re.compile(r"^forecast\.acoustic_substeps$"), {"effect": "the acoustic part of the step scales with the "
                                                               "sub-step count (default 4)"}),
    (re.compile(r"^forecast\.radiation_seconds$"), {"effect": "radiation runs 3600 / s times an hour; more often "
                                                                "costs more"}),
    (re.compile(r"^forecast\.time_integration_order$"), {"effect": "RK3 adds a stage to the RK2 step"}),
    (re.compile(r"^forecast\.numerics$"), {"effect": "strict: the binary64 state and strict kernels, about 2.3x "
                                                     "(from the binary64 row in docs/gfs-v17.md)"}),
    (re.compile(r"^mult\."), {"effect": "one multiply of one tendency field a step: below the step time's noise"}),
    (re.compile(r"^dyn\."), {"effect": "none expected: a coefficient of the same kernels"}),
    (re.compile(r"^env\."), {"effect": "unmeasured"}),
)


def _policy(option_id: str) -> dict[str, Any]:
    for pattern, fields in RULES:
        if pattern.search(option_id):
            out = {"in_track": fields["in_track"], "allowed": bool(fields["allowed"]), "class": fields["cls"],
                   "reason": fields.get("reason", "")}
            for key in ("values", "range"):
                if key in fields:
                    out[key] = fields[key]
            return out
    raise AssertionError("the last rule matches every id")


def _cost(option_id: str) -> dict[str, Any]:
    if option_id in COSTS:
        return dict(COSTS[option_id])
    for pattern, fields in ESTIMATES:
        if pattern.search(option_id):
            return {"basis": "estimated", **fields}
    return {"basis": "estimated", "effect": "none on the forecast step (not a forecast option, or output only)"}


# ---------------------------------------------------------------------------------------------------------------
# The engine's own tables.
# ---------------------------------------------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if callable(value):
        return f"<{getattr(value, '__qualname__', type(value).__name__)}>"
    return repr(value)


#: The thread options of ``woof hex moving`` default to the processors the run may use (moving_door._prep_cores).  THE
#: BREAKAGE THIS PREVENTS (the catalogue of 0.7.15 before its release, 20 Dec 2026): the catalogue wrote the generating
#: machine's count, 24 on one run, 20 under a processor list and 16 beside a build, so it changed with whoever made it.
MACHINE_CORE_DEFAULTS = frozenset({"threads", "tile_workers", "prep_threads", "prep_tile_workers"})
PROCESSORS_DEFAULT = "<the processors available to the run>"


def _portable(value: Any) -> Any:
    """A default as the catalogue records it: a path inside the package, the source checkout or the home folder is
    written from that root (``<hexcore>/data/countries.v1.json``, ``<checkout>/data/meshes/...``, ``~/...``), never as
    the generating machine's absolute path.  THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 release gate, 18 Dec 2026):
    ten argparse defaults computed from the package's location (the country and chemistry tables, the x1.2562 mesh
    pair, the oracle fixtures) were written as one checkout's absolute paths, so the shipped catalogue named that
    machine's home folder, every machine generated a different one, and the release's export and artifact scans
    refused it."""
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if not isinstance(value, str) or not Path(value).is_absolute():
        return value
    package = Path(__file__).parents[1]
    home = Path.home()
    roots = [("<hexcore>", package), ("<checkout>", package.parents[1])]
    if len(home.parts) > 1:   # a home at the filesystem's root would claim every path
        roots.append(("~", home))
    for path in (Path(value), Path(value).resolve()):
        for label, root in roots:
            for base in (root, root.resolve()):
                try:
                    rest = path.relative_to(base)
                except ValueError:
                    continue
                return f"{label}/{rest.as_posix()}" if rest.parts else label
    return value


def _arg_kind(action: argparse.Action) -> str:
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse.BooleanOptionalAction)):
        return "bool"
    if isinstance(action, (argparse._AppendAction, argparse._ExtendAction)):
        return "list"
    if action.choices is not None:
        return "enum"
    name = getattr(action.type, "__name__", None)
    if name in ("int", "float"):
        return name
    if name == "Path":
        return "path"
    return "string"


def _walk(parser: argparse.ArgumentParser, words: tuple[str, ...]):
    yield words, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for word, child in action.choices.items():
                yield from _walk(child, words + (word,))


def cli_options() -> dict[str, dict[str, Any]]:
    """Every flag of every door, one row per (door, destination)."""
    from woof.hex.cli import build_parser

    rows: dict[str, dict[str, Any]] = {}
    for words, parser in _walk(build_parser(), ()):
        if not words or words[0] in SKIP_DOORS:
            continue
        door = ".".join(words)
        groups = {}
        for group in parser._mutually_exclusive_groups:
            for action in group._group_actions:
                groups[id(action)] = [a.dest for a in group._group_actions if a is not action]
        for action in parser._actions:
            if not action.option_strings or isinstance(action, (argparse._HelpAction, argparse._VersionAction,
                                                                  argparse._SubParsersAction)):
                continue
            option_id = f"{door}.{action.dest}"
            row = rows.get(option_id)
            positive = isinstance(action, (argparse._StoreTrueAction, argparse.BooleanOptionalAction))
            if row is None:
                row = rows[option_id] = {
                    "id": option_id, "source": {"table": "argparse", "door": "woof hex " + " ".join(words),
                                                "dest": action.dest, "flags": []},
                    "kind": _arg_kind(action), "default": _jsonable(action.default),
                    "description": " ".join((action.help or "").split()),
                    "conflicts": [],
                }
                if action.choices is not None:
                    row["choices"] = _jsonable(list(action.choices))
                if action.metavar:
                    row["metavar"] = _jsonable(action.metavar)
            elif not row["description"] and action.help:
                row["description"] = " ".join(action.help.split())
            row["source"]["flags"].extend(action.option_strings)
            if isinstance(action, argparse.BooleanOptionalAction):
                row["source"]["true_flag"] = action.option_strings[0]
                row["source"]["false_flag"] = action.option_strings[-1]
            elif isinstance(action, argparse._StoreTrueAction):
                row["source"]["true_flag"] = action.option_strings[0]
            elif isinstance(action, argparse._StoreFalseAction):
                row["source"]["false_flag"] = action.option_strings[0]
            elif not positive:
                row["source"].setdefault("flag", next((s for s in action.option_strings if s.startswith("--")),
                                                      action.option_strings[0]))
            for other in groups.get(id(action), ()):
                conflict = {"with": f"{door}.{other}", "why": "argparse mutually exclusive group"}
                if conflict not in row["conflicts"]:
                    row["conflicts"].append(conflict)
    for row in rows.values():
        row["source"]["flags"] = sorted(set(row["source"]["flags"]))
    return rows


def dynamics_options() -> dict[str, dict[str, Any]]:
    """The dycore configuration the forecast's ``--dynamics KEY=VALUE`` sets, less what a flag of its own sets."""
    from woof.hex.config_v841 import V841MpasColumnPhysicsSmagorinskyGwdoConfig as Config
    from woof.hex.drivers.run_cuda_v841_forecast import _FLAG_CARRIED_DYNAMICS_FLAGS as CARRIED

    rows = {}
    for item in dataclasses.fields(Config):
        if item.name in CARRIED or not item.name.startswith("config_"):
            continue
        if item.default is not dataclasses.MISSING:
            default = item.default
        elif item.default_factory is not dataclasses.MISSING:   # type: ignore[misc]
            default = item.default_factory()                       # type: ignore[misc]
        else:
            default = None
        kind = {bool: "bool", int: "int", float: "float", str: "string"}.get(type(default), "string")
        rows[f"dyn.{item.name}"] = {
            "id": f"dyn.{item.name}", "kind": kind, "default": _jsonable(default),
            "description": f"MPAS-A dynamics option {item.name} ({item.type}), set with the forecast door's "
                           f"--dynamics {item.name}=VALUE",
            "source": {"table": "woof.hex.config_v841.V841MpasColumnPhysicsSmagorinskyGwdoConfig", "field": item.name,
                       "flag": "--dynamics"},
            "conflicts": [],
        }
    return rows


_LITERAL = re.compile(r"""["']((?:GPUWM|WOOF)_[A-Z0-9_]*[A-Z0-9])["']""")


def _env_literals(path: Path) -> dict[str, int]:
    """GPUWM_* and WOOF_* words written as quoted strings in one Python file, with the first line each is on."""
    found: dict[str, int] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return found
    for match in _LITERAL.finditer(text):
        found.setdefault(match.group(1), text.count("\n", 0, match.start()) + 1)
    return found


def _doc_sentence(word: str, docs: Mapping[str, str]) -> tuple[str, str] | None:
    """The first sentence of the docs (files in name order) that names ``word``, and the file."""
    for name in sorted(docs):
        text = docs[name]
        at = text.find(word)
        while at >= 0 and (at + len(word) < len(text) and (text[at + len(word)].isalnum()
                                                            or text[at + len(word)] == "_")):
            at = text.find(word, at + 1)
        if at < 0:
            continue
        start = max(text.rfind(". ", 0, at), text.rfind("\n", 0, at)) + 1
        end_dot = text.find(". ", at)
        end_line = text.find("\n", at)
        ends = [e for e in (end_dot + 1 if end_dot >= 0 else -1, end_line) if e >= 0]
        sentence = " ".join(text[start:min(ends) if ends else len(text)].split()).lstrip("-*| ")
        return (sentence[:400] + (" ..." if len(sentence) > 400 else "")), name
    return None


def env_options(docs_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every GPUWM_* and WOOF_* word in woof.hex's code and in woof's GFS v17 physics modules."""
    import woof.hex

    words: dict[str, tuple[str, int]] = {}
    hex_root = Path(woof.hex.__file__).resolve().parent
    for path in sorted(hex_root.rglob("*.py")):
        if "hillclimb" in path.relative_to(hex_root).parts:
            continue
        for word, line in _env_literals(path).items():
            words.setdefault(word, (f"woof/hex/{path.relative_to(hex_root).as_posix()}", line))
    try:
        import woof
        engine_root = Path(woof.__file__).resolve().parent
        for path in sorted(engine_root.rglob("*.py")):
            rel = path.relative_to(engine_root).as_posix()
            if not ENGINE_GFS_MODULES.match(rel):
                continue
            for word, line in _env_literals(path).items():
                words.setdefault(word, (f"woof/{rel}", line))
    except ModuleNotFoundError:
        pass
    words.setdefault(TENDENCY_ENV, ("woof/hex/tendency_multipliers.py", 0))
    docs: dict[str, str] = {}
    if docs_root is not None and docs_root.is_dir():
        for path in sorted(docs_root.glob("*.md")):
            docs[path.name] = path.read_text(encoding="utf-8", errors="replace")
    rows = {}
    for word, (where, line) in sorted(words.items()):
        found = _doc_sentence(word, docs)
        description = found[0] if found else f"read by {where}"
        text = found[0] if found else ""
        if re.search(re.escape(word) + r"=(N|[2-9]\d*)\b", text):
            kind, choices = "int", None
        else:
            kind, choices = "enum", ["0", "1"]
        row = {"id": f"env.{word}", "kind": kind, "default": None,
               "description": description,
               # the file only: a line number would make every unrelated edit above it look like engine drift
               "source": {"table": "environment", "word": word, "read_in": where,
                          **({"doc": f"docs/{found[1]}"} if found else {})},
               "conflicts": []}
        if choices:
            row["choices"] = choices
        rows[row["id"]] = row
    return rows


def suite_options() -> dict[str, dict[str, Any]]:
    """The gfs_v17 row of the suite table: its scheme selectors and GFS namelist words, as the bench fixes them."""
    text = resources.files("woof.hex").joinpath("data/profiles/mpas-physics-suites.v1.json").read_text(
        encoding="utf-8")
    table = json.loads(text)
    row = next(s for s in table["suites"] if s.get("name") == "gfs_v17")
    rows = {}
    for key, value in sorted((row.get("selectors") or {}).items()):
        rows[f"suite.gfs_v17.{key}"] = {
            "id": f"suite.gfs_v17.{key}", "kind": "fixed", "default": value,
            "choices": sorted(table["options"].get(key, {}).keys()) or None,
            "description": f"the gfs_v17 suite's {key}",
            "source": {"table": "woof/hex/data/profiles/mpas-physics-suites.v1.json", "suite": "gfs_v17",
                       "key": key},
            "conflicts": []}
    for block_name, block in sorted(row.items()):
        if not (isinstance(block, Mapping) and block and all(isinstance(v, Mapping) and "value" in v
                                                             for v in block.values())):
            continue
        for word, spec in sorted(block.items()):
            rows[f"suite.gfs_v17.{word}"] = {
                "id": f"suite.gfs_v17.{word}", "kind": "fixed", "default": _jsonable(spec["value"]),
                "description": f"GFS v17 namelist word {word} ({spec.get('piece', '')}), carried by "
                               f"{spec.get('carried_by', '')}",
                "source": {"table": "woof/hex/data/profiles/mpas-physics-suites.v1.json", "suite": "gfs_v17",
                           "block": block_name, "word": word, "upstream": spec.get("source", "")},
                "conflicts": []}
    return {k: {kk: vv for kk, vv in v.items() if vv is not None} for k, v in rows.items()}


def multiplier_options() -> dict[str, dict[str, Any]]:
    """One multiplier on each tendency the gfs_v17 physics hands the dynamics, as the derivative door defines them."""
    from woof.hex.ad.gfs_v17_door import PARAMS

    rows = {}
    for field in PARAMS:
        rows[f"mult.{field}"] = {
            "id": f"mult.{field}", "kind": "float", "default": 1.0,
            "description": f"multiplier on the {field} tendency the gfs_v17 physics hands the dynamics each step "
                           "(phase one: radiation, surface, boundary layer, drag, convection; 1 is the forecast). "
                           f"Carried as {TENDENCY_ENV}",
            "source": {"table": "woof.hex.ad.gfs_v17_door.PARAMS", "field": field, "env": TENDENCY_ENV},
            "conflicts": [],
            "gradient": {"available": True, "via": "woof hex param-grad --suite gfs_v17 (hillclimb grad)",
                         "what": f"dJ/d(alpha_{field}) for a window metric J (mean theta_m, theta, qv or ps over a "
                                 "box and levels), taken at alpha = 1; hillclimb grad turns it into the gradient of "
                                 "a scorer component's squared bias"}}
    return rows


def constant_options() -> dict[str, dict[str, Any]]:
    """The differentiable physics constants (woof.hex.ad.params), run forward through WOOF_HEX_AD_PARAMS."""
    from woof.hex.ad import params as P

    rows = {}
    for name, constant in sorted(P.BY_NAME.items()):
        rows[f"param.{name}"] = {
            "id": f"param.{name}", "kind": "float", "default": float(constant.default),
            "description": f"{constant.description} [{constant.units}] ({constant.scheme})",
            "source": {"table": "woof.hex.ad.params", "name": name, "scheme": constant.scheme,
                       "env": "WOOF_HEX_AD_PARAMS"},
            "conflicts": [],
            "gradient": {"available": True, "via": "woof hex param-grad (the MPAS-physics plan route)",
                         "what": "dJ/dp on the hrrrv5 plan route; not on gfs_v17"}}
    return rows


def arwen_options() -> dict[str, dict[str, Any]]:
    """woof's namelist contract: every WRF namelist key the WOOF-ArWen importer reads, with its value rule."""
    try:
        import contextlib
        from woof.namelist_contract import build_namelist_contract
    except ModuleNotFoundError:
        return {}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        contract = build_namelist_contract()
    rows = {}
    for group, keys in sorted((contract.get("sections") or {}).items()):
        if not isinstance(keys, Mapping):
            continue
        for key, spec in sorted((keys.get("keys") if isinstance(keys.get("keys"), Mapping) else keys).items()):
            if not isinstance(spec, Mapping):
                continue
            row = {"id": f"arwen.{group}.{key}", "kind": str(spec.get("kind") or "string"),
                   "default": _jsonable(spec.get("default", spec.get("registry_default"))),
                   "description": f"WRF namelist &{group} {key} as woof's importer takes it",
                   "source": {"table": "woof.namelist_contract", "group": group, "key": key},
                   "conflicts": []}
            if isinstance(spec.get("values"), list):
                row["choices"] = _jsonable(spec["values"])
            rows[row["id"]] = row
    return rows


# ---------------------------------------------------------------------------------------------------------------
# The catalogue.
# ---------------------------------------------------------------------------------------------------------------

def _suite_pairing_conflicts(rows: dict[str, dict[str, Any]]) -> None:
    """Conflicts the engine states between options, written on both rows."""
    def both(a: str, b: str, why: str) -> None:
        for x, y in ((a, b), (b, a)):
            if x in rows and y in rows:
                item = {"with": y, "why": why}
                if item not in rows[x]["conflicts"]:
                    rows[x]["conflicts"].append(item)

    for word in ("WOOF_HEX_FAST_WAVE5", "WOOF_HEX_FAST_NATIVE_MATH", "WOOF_HEX_FAST_GFS_FOLD",
                 "WOOF_HEX_MOVING_BUDGET_GPU"):
        both(f"env.{word}", "forecast.numerics", "strict numerics refuses it by name (docs/gfs-v17.md); with "
                                                  "forecast.numerics=fast or unset it runs")
    both("env.WOOF_GFS_V17_ANALYTICAL_AD", "forecast.numerics",
         "a derivative word: adjoint-test, sensitivity and param-grad refuse while it is set (docs/gfs-v17-sensitivity.md)")
    both("env.WOOF_HEX_GFS_V17_FAST_DEFAULT", "forecast.numerics",
         "strict numerics already runs the binary64 state; the word changes nothing there")
    both("forecast.radiation_seconds", "forecast.dt", "the radiation interval must be a whole number of steps")
    both("forecast.pbl_cadence", "forecast.dt", "the surface/PBL cadence must be a whole number of steps")


def generate(docs_root: Path | None = None) -> dict[str, Any]:
    """The catalogue as written to ``options.v1.json``: deterministic for one engine (no time, no host path)."""
    from .ml import option_rows
    rows: dict[str, dict[str, Any]] = {}
    sources = {}
    for name, build in (("argparse", cli_options), ("dynamics", dynamics_options),
                        ("environment", lambda: env_options(docs_root)), ("suite", suite_options),
                        ("multipliers", multiplier_options), ("constants", constant_options), ("ml", option_rows),
                        ("arwen_namelist", arwen_options)):
        part = build()
        sources[name] = len(part)
        rows.update(part)
    _suite_pairing_conflicts(rows)
    for option_id, row in rows.items():
        row["default"] = _portable(row.get("default"))
        source = row.get("source") or {}
        if source.get("table") == "argparse" and source.get("door", "").startswith("woof hex moving") \
                and source.get("dest") in MACHINE_CORE_DEFAULTS:
            row["default"] = PROCESSORS_DEFAULT
        policy = _policy(option_id)
        row["in_track"] = policy["in_track"]
        row["allowed"] = policy["allowed"]
        row["class"] = policy["class"]
        row["why"] = policy["reason"]
        for key in ("values", "range"):
            if key in policy:
                row[key] = policy[key]
        row["cost"] = _cost(option_id)
        row.setdefault("gradient", {"available": False})
        row["customer"] = bool(row["allowed"]) and row["class"] != "ml" and (
            not option_id.startswith("env.") or option_id[4:] in CUSTOMER_ENV)
    for edit_kind, differentiable in (("thermal", True), ("moisture", True), ("vortex", False), ("shift", False),
                                      ("sst", False)):
        pass   # the start track's edits are described by the edit door's own schema (catalogue["tracks"])
    from woof.hex import __version__ as hex_version
    try:
        from woof import __version__ as engine_version
    except ModuleNotFoundError:
        engine_version = None
    allowed = sorted(k for k, v in rows.items() if v["allowed"])
    return {
        "schema": SCHEMA,
        "bench": BENCH,
        "engine": {"woof hex": hex_version, "woof": engine_version},
        "generated_by": "PYTHONPATH=src python tools/build_hillclimb_options.py",
        "sources": sources,
        "counts": {"options": len(rows), "allowed": len(allowed),
                   "customer": sum(1 for v in rows.values() if v["customer"]),
                   "with_gradient": sum(1 for v in rows.values() if v["gradient"].get("available")),
                   "allowed_with_gradient": sum(1 for k in allowed if rows[k]["gradient"].get("available")),
                   "in_track": sum(1 for v in rows.values() if v["in_track"] in ("yes", "generic", "fixed"))},
        "tracks": {
            "ml": "registered model weights with checked training windows, optionally with physics changes",
            "model": "options only; the start is the case's own frozen init",
            "start": "options plus start.edits (hillclimb edit's edit objects, schema "
                     "gpuwm-hex.hillclimb-edit-set/v1 $defs/edit) applied to the start at t0; thermal and moisture "
                     "edits have a gradient through sensitivity's dJ/dx0, vortex, shift and sst do not",
        },
        "options": {k: rows[k] for k in sorted(rows)},
    }


def recipe_json_schema(catalogue: Mapping[str, Any]) -> dict[str, Any]:
    """JSON Schema (2020-12) of a recipe: every allowed option with its type, values and range."""
    props: dict[str, Any] = {}
    for option_id, row in catalogue["options"].items():
        if not row["allowed"]:
            continue
        kind = row["kind"]
        if kind == "bool":
            spec: dict[str, Any] = {"type": "boolean"}
        elif kind == "int":
            spec = {"type": "integer"}
        elif kind == "float":
            spec = {"type": "number"}
        elif kind == "list":
            spec = {"type": "array", "items": {"type": "string"}}
        else:
            spec = {"type": ["string", "number", "boolean"]} if kind == "string" else {"type": "string"}
        if option_id == "ml.weights":
            spec = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
        values = row.get("values", row.get("choices"))
        if values is not None and kind not in ("list", "bool"):
            spec = {"enum": values}
        rng = row.get("range")
        if isinstance(rng, list) and kind in ("int", "float"):
            spec["minimum"], spec["maximum"] = rng
        elif rng == "positive" and kind in ("int", "float"):
            spec["minimum"] = 0
        spec["description"] = (row.get("description") or "")[:300]
        props[option_id] = spec
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": RECIPE_SCHEMA_ID,
        "title": f"woof hex hill-climb recipe ({catalogue['bench']})",
        "type": "object",
        "required": ["schema", "bench", "options"],
        "additionalProperties": False,
        "properties": {
            "schema": {"const": RECIPE_SCHEMA_ID},
            "bench": {"const": catalogue["bench"]},
            "base": {"const": "default"},
            "options": {"type": "object", "additionalProperties": False, "properties": props},
            "start": {"oneOf": [{"type": "null"},
                                {"type": "object", "required": ["edits"], "additionalProperties": False,
                                 "properties": {"edits": {"type": "array", "items": {"type": "object"}}}}]},
            "note": {"type": "string"},
        },
    }


# ---------------------------------------------------------------------------------------------------------------
# Reading the packaged catalogue, and turning a recipe into a run.
# ---------------------------------------------------------------------------------------------------------------

_CACHE: dict[str, Any] = {}


def load() -> dict[str, Any]:
    """The packaged catalogue (generated by tools/build_hillclimb_options.py)."""
    if "doc" not in _CACHE:
        text = resources.files("woof.hex").joinpath(f"{PACKAGE_DATA}/{CATALOGUE_FILE}").read_text(encoding="utf-8")
        _CACHE["doc"] = json.loads(text)
    return _CACHE["doc"]


def catalogue() -> dict[str, dict[str, Any]]:
    """{option id: row}; each row has default, kind, source, class, allowed, in_track, cost, gradient, conflicts."""
    return load()["options"]


def _flag_value(row: Mapping[str, Any], value: Any) -> list[str]:
    source = row["source"]
    kind = row["kind"]
    if kind == "bool":
        if value:
            flag = source.get("true_flag")
        else:
            flag = source.get("false_flag")
        if flag is None:
            raise ValueError(f"{row['id']}: the engine has no flag for {value!r}")
        return [flag]
    flag = source.get("flag") or source["flags"][0]
    if kind == "list":
        return [f"{flag}={item}" for item in value]
    if isinstance(value, float) and value.is_integer():
        value = int(value)   # --radiation-seconds=1800, not 1800.0: one value, one spelling
    return [f"{flag}={value}"]


def apply(recipe: Any) -> dict[str, Any]:
    """{"global_args": [...], "forecast_args": [...], "env": {...}} for a recipe (a Recipe or its options dict).

    Options at their default are dropped first, so a recipe that restates a default runs the default's argv.
    """
    options = getattr(recipe, "options", recipe)
    rows = catalogue()
    out: dict[str, Any] = {"global_args": [], "forecast_args": [], "env": {}}
    multipliers = {}
    for option_id in sorted(options):
        value = options[option_id]
        row = rows[option_id]
        if value == row.get("default"):
            continue
        family = option_id.split(".", 1)[0]
        if family == "ml":
            out.setdefault("ml", {})[option_id[3:]] = value
        elif family == "forecast":
            out["forecast_args"] += _flag_value(row, value)
        elif family == "global":
            out["global_args"] += _flag_value(row, value)
        elif family == "dyn":
            out["forecast_args"].append(f"--dynamics={row['source']['field']}={json.dumps(value)}")
        elif family == "env":
            out["env"][row["source"]["word"]] = str(int(value) if isinstance(value, bool) else value)
        elif family == "mult":
            multipliers[row["source"]["field"]] = float(value)
        else:
            raise ValueError(f"{option_id}: a {family} row is not set by a recipe")
    if multipliers:
        out["env"][TENDENCY_ENV] = ",".join(f"{k}={v!r}" for k, v in sorted(multipliers.items()))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Words.
# ---------------------------------------------------------------------------------------------------------------

def _print_options(args: argparse.Namespace) -> int:
    rows = catalogue()
    picked = [rows[args.id]] if args.id else list(rows.values())
    if args.id and args.id not in rows:
        print(f"hillclimb options: no option {args.id!r}", file=sys.stderr)
        return 2
    if args.allowed:
        picked = [r for r in picked if r["allowed"]]
    if args.gradient:
        picked = [r for r in picked if r["gradient"].get("available")]
    if args.json:
        json.dump({r["id"]: r for r in picked}, sys.stdout, indent=1, sort_keys=True)
        print()
        return 0
    doc = load()
    if not args.id:
        print(f"{doc['bench']}: {doc['counts']['options']} options from the engine's tables "
              f"({', '.join(f'{k} {v}' for k, v in doc['sources'].items())}); {doc['counts']['allowed']} a recipe "
              f"may set; {doc['counts']['with_gradient']} with a gradient ({doc['counts']['allowed_with_gradient']} "
              "of them allowed)")
    for row in picked:
        rng = row.get("values") or row.get("range") or row.get("choices")
        grad = " grad" if row["gradient"].get("available") else ""
        print(f"{row['id']:<48} {row['kind']:<6} default={json.dumps(row.get('default'))}"
              f"{'' if rng is None else ' values=' + json.dumps(rng)}{grad} [{row['class']}]"
              f"{'' if row['allowed'] else ' (not allowed: ' + row['why'] + ')'}")
        if args.id:
            print(f"  {row['description']}\n  cost: {row['cost']}\n  conflicts: {row['conflicts']}")
    return 0


def _write_schema(args: argparse.Namespace) -> int:
    schema = recipe_json_schema(load())
    text = json.dumps(schema, indent=1, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / RECIPE_SCHEMA_FILE).write_text(text, encoding="utf-8")
        (Path(args.out) / CATALOGUE_FILE).write_text(json.dumps(load(), indent=1, sort_keys=True) + "\n",
                                                    encoding="utf-8")
        print(f"hillclimb schema: wrote {RECIPE_SCHEMA_FILE} and {CATALOGUE_FILE} to {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def add_parsers(words: argparse._SubParsersAction) -> None:
    p = words.add_parser("options", help="the option catalogue: every engine option, what the bench allows, its "
                                         "range, cost, conflicts and gradient")
    p.add_argument("--id", help="one option id (e.g. forecast.dt, mult.theta, env.GPUWM_FWD_SPEED)")
    p.add_argument("--allowed", action="store_true", help="only options a recipe may set")
    p.add_argument("--gradient", action="store_true", help="only options with a gradient")
    p.add_argument("--json", action="store_true", help="print the rows as JSON")
    p.set_defaults(handler=_print_options)
    s = words.add_parser("schema", help="the recipe JSON Schema (and, with --out, the catalogue beside it)")
    s.add_argument("--out", help="directory to write recipe.schema.v1.json and options.v1.json into")
    s.set_defaults(handler=_write_schema)


def write_package_files(root: Path, docs_root: Path | None) -> dict[str, Any]:
    """Regenerate ``woof/hex/data/hillclimb/{options,recipe.schema}.v1.json`` in this package."""
    doc = generate(docs_root)
    # the release these files ship in (WOOF's, two folders above components/hex), not the one that happens to be installed
    doc["engine"]["woof hex"] = re.search(r'^version = "([^"]+)"', (root.parents[1] / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    target = Path(__file__).resolve().parents[1] / PACKAGE_DATA
    target.mkdir(parents=True, exist_ok=True)
    (target / CATALOGUE_FILE).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (target / RECIPE_SCHEMA_FILE).write_text(json.dumps(recipe_json_schema(doc), indent=1, sort_keys=True) + "\n",
                                             encoding="utf-8")
    _CACHE.clear()
    return doc
