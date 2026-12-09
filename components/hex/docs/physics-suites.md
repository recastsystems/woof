# Physics suites

A hex forecast runs one of two kinds of physics. **MPAS-A v8.4.2's own suites**
(`mesoscale_reference`, `convection_permitting`) run through the ported MPAS
physics driver on the MPAS route (`--physics-backend mpasphys`), scheme by
scheme either as native MPAS Fortran or as hex's CUDA port, and are matched
against native MPAS bit for bit: see [the MPAS physics seam](manual/mpas-physics-seam.md)
and the README's *Running an MPAS physics suite*.

**The default is MPAS physics (0.4.6).** A run on any door that names no
physics runs the MPAS route with the suite
`src/hexcore/data/profiles/physics-default.v1.json` picks for the mesh's finest
spacing: `convection_permitting` under 10 km (MPAS-A's recommendation for
convection-permitting and variable-resolution meshes) and, in this release, on
coarser quasi-uniform meshes too (MPAS-A tested it from several hundred km
down; `mesoscale_reference`, MPAS's Registry default there, is refused on the
GPU route until its interface glue is ported). `woof hex physics list` marks
it as `default`.

**WOOF-ArWen's physics**, selected with `--physics-suite arwen_mpas_column` (or any
suite below, or a `--physics KEY=VALUE` override, an explicit `--convection`
scheme or a `--physics-backend` row with no suite), is described on this page: a **named suite** plus optional
**overrides**, read from one table,
`src/hexcore/data/profiles/mpas-physics-suites.v1.json`. The dycore never reads
it. WOOF-ArWen's physics is graded against observations (MRMS, ASOS), not against
MPAS's physics code.

## The suites

| suite | what runs | seam |
|---|---|---|
| `arwen_mpas_column` (the WOOF-ArWen route's default) | WSM6; hex's convection rule by mesh spacing; YSU over the revised MM5 surface layer; Noah-MP (4 layers); hex's YSU gravity-wave drag; legacy RRTMG with the Xu-Randall cloud fraction | frozen column batch, row `wsm6_column` |
| `arwen_thompson_column` | the default with aerosol-aware Thompson (WRF mp=28) | frozen column batch, row `thompson_aero_column` |
| `rrfs_v2_dev` | shaped after RRFS v2 (`hrrrv5`): aerosol-aware Thompson; no cumulus (New Tiedtke on the 12 km meshes); MYNN-EDMF over the MYNN surface layer; RUC on 9 soil levels; the GSL orographic drag; legacy RRTMG with MYNN's subgrid cloud | column-suite seam, row `mynn_ruc_gsl_column` |
| `tempo_edmf` (experimental, off by default) | TEMPO v3.2.5; the scale-aware TKE moist EDMF boundary layer (SA-TKE-EDMF) over the revised MM5 surface layer; GFS SAS deep and NSCV shallow convection; Noah-MP (4 layers); the GSL orographic drag; RTE+RRTMGP with the Xu-Randall cloud fraction | generic column seam |
| `gfs_v17` (experimental, off by default) | the schemes of NOAA's GFS v17 suite file with TEMPO microphysics and RRTMGP radiation, called each step as GFS's physics group in GFS's order (CUDA ports of ccpp-physics 8b1a00854f), TEMPO after the dynamics; see below and docs/gfs-v17.md | the GFS physics group (`physics_order = "gfs_v17_group"`) |

On this WOOF-ArWen route, MPAS's own suite names (`mesoscale_reference`,
`convection_permitting`, `hrrrv5`) also resolve to WOOF-ArWen's implementation of
their schemes, exactly as MPAS resolves the selectors; whatever the WOOF-ArWen
route cannot run in them is refused by name. For MPAS's own schemes, use the
MPAS route above. `rrfs_v2_dev` lists every known difference from
RRFS v2 in its table row, and the run's receipt carries the list.

`--physics-suite arwen_mpas_column` and nothing else is the run a bare door made
before MPAS physics became the default (and before named suites): same backend
row, same convection request, same driver arguments, same configuration
(bitwise on the card: `evidence/physics-suites-20261007/`).

### `tempo_edmf`: experimental and unreferenced

`woof hex forecast ... --physics-suite tempo_edmf` (or, on the global door,
`woof hex global --row global-120km --cycle CYCLE --forecast-arg=--physics-suite=tempo_edmf`)
runs schemes the engine already ports, in one combination nobody has compared
with a reference model:

| slot | scheme | engine selector | where it comes from |
|---|---|---|---|
| microphysics | TEMPO v3.2.5 | `mp_physics=900`, `tempo_version=v3.2.5` | NCAR/TEMPO (Apache-2.0) |
| boundary layer | SA-TKE-EDMF, scale-aware TKE moist EDMF (`bl_satmedmf`, a hex spelling) | `bl_pbl_physics=901` | ccpp-physics GFSv17.HR4 (Apache-2.0) |
| surface layer | revised MM5 | `sf_sfclay_physics=1` | WRF v4.6.1 |
| deep convection | GFS SAS (`cu_gfs_sas`, a hex spelling), its own shallow branch off | `cu_physics=94`, `shalconv=0` | WRF v4.6.1 `module_cu_sas.F` |
| shallow convection | NSCV | `shcu_physics=4` | WRF |
| land | Noah-MP, four soil layers | `sf_surface_physics=4` | WRF-lineage Noah-MP 4.x |
| orographic drag | GSL drag on the mesh's `ugwp_oro_data` statistics | `gwd_opt=3` | WRF `module_bl_gwdo_gsl.F` |
| radiation | RTE+RRTMGP, Xu-Randall cloud fraction | `ra_lw_physics=4`, `ra_sw_physics=4`, `icloud=1` | RTE+RRTMGP (BSD-3) |

What to know before using it:

- **Each scheme has its own parity record in the engine; the suite has none.**
  It has not been run against any reference model or scored against
  observations, and the run's plan says so (`physics.about` in
  `global-plan.json`). Its engine settings are in the row (`settings`), so
  the receipt names every one of them.
- **No GFS surface layer.** SA-TKE-EDMF divides by the similarity
  denominators `fm` and `fh`, which only the revised and classic MM5 layers
  publish. The GFS surface layer leaves them unset, so the pair is refused by
  name (`--physics config_sfclayer_scheme=gfs` on this suite stops before the
  card), as the engine's own registry refuses it.
- **Non-orographic gravity-wave drag: experimental, off by default.** By
  default the column route carries the GSL orographic drag only. `--ngw` (the
  same switch as `--physics config_ngw_scheme=true`, MPAS's own key) adds UGWP
  v1's non-stationary drag: see "Non-orographic drag (experimental, opt-in)"
  below.
- **TEMPO's step cap.** On this route TEMPO carries the 150 s cap of
  `data/global-runs.v1.json` (`microphysics_step_caps`): a default step above
  it takes the cap, and an explicit `--dt` above it is refused.
- **Its derivatives are the boundary layer's only.** The plan back end's
  differentiable doors make rows for the `hrrrv5` suites only, and
  `adjoint-test --suite tempo_edmf` is refused by name there. The experimental
  live-tape back end (`adjoint-test --ad-backend livetape`,
  [differentiable/livetape.md](differentiable/livetape.md)) checks the
  tangent-linear and adjoint of the SA-TKE-EDMF column kernels on launches
  captured from a real `tempo_edmf` forecast; it offers no whole-step adjoint.
- **The TKE is a transported scalar.** SA-TKE-EDMF adds `tke_edmf` to the
  scalar block (the engine's own row for the selection), started at the
  engine's 0.2 m2 s-2 and advected with the other number-class scalars.

### `gfs_v17`: GFS v17's physics (experimental, opt-in)

Experimental and off by default: no other suite, and no default run, changes when it is not named.

**What it is.** The schemes and call order of ufsatm's `suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml` (UFS develop, ufsatm
`88bf5f91`) with the radiation group of `suite_FV3_GFS_v17_p8_rrtmgp.xml`: GFS v17's physics with TEMPO microphysics
and RRTMGP radiation, each scheme a CUDA port of ccpp-physics `8b1a00854f`, on the hex engine's MPAS dynamics. It is
not the operational GFS v17 configuration, which runs Thompson microphysics and RRTMG. Its settings are one value per
GFS namelist word in the row (`gfs_v17_namelist` in `mpas-physics-suites.v1.json`), each with its source; the full
table is in docs/gfs-v17.md.

**How it runs.** The row sets `physics_order = "gfs_v17_group"`. The WOOF-ArWen route's column seam then hands the column
state to the GFS physics group (moist mass fractions, temperature, heights above the ground) and takes its tendencies
back; the group calls GFS v17's schemes in GFS's order, scheme by scheme:

| GFS group | Schemes |
|---|---|
| time_vary | GFS_time_vary_pre, GFS_rrtmgp_setup, GFS_rad_time_vary, GFS_phys_time_vary (ozone and water-vapour forcing, MERRA-2 aerosol, the Noah-MP and NSST cold start) |
| radiation, every 3600 s | GFS_rrtmgp_pre, GFS_radiation_surface, GFS_rrtmgp_cloud_mp, GFS_rrtmgp_cloud_overlap, rrtmgp_aerosol_optics, rrtmgp_sw_main, rrtmgp_lw_main, GFS_radiation_post |
| before the surface loop | get_prs_fv3, GFS_suite_interstitial_1, GFS_surface_generic_pre, GFS_surface_composites_pre, dcyc2t3, GFS_surface_composites_inter, GFS_suite_interstitial_2 |
| surface loop, two passes | sfc_diff, GFS_surface_loop_control_part1, sfc_nst_pre, sfc_nst, sfc_nst_post (NSST), noahmpdrv, sfc_land (Noah-MP as GFS runs it), sfc_sice (sea ice), GFS_surface_loop_control_part2 |
| after the surface loop | GFS_surface_composites_post, sfc_diag, sfc_diag_post, GFS_surface_generic_post, GFS_PBL_generic_pre, satmedmfvdifq (SA-TKE-EDMF), GFS_PBL_generic_post, GFS_GWD_generic_pre, ugwpv1_gsldrag, ugwpv1_gsldrag_post (UGWP v1 with the GSL drag suite), GFS_GWD_generic_post |
| time-split | GFS_photochemistry, GFS_photochemistry_post (ozone and water vapour), get_phi_fv3, GFS_suite_interstitial_3, samfdeepcnv, GFS_DCNV_generic_post, samfshalcnv, GFS_SCNV_generic_post (SAMF deep and shallow convection), GFS_suite_interstitial_4, cnvc90 |
| microphysics, after the dynamics | mp_tempo (TEMPO v3.2.5 with GFS v17's settings), mp_tempo_post, GFS_MP_generic_post, maximum_hourly_diagnostics |
| stochastics | GFS_stochastics, GFS_physics_post (no stochastic scheme is on, so they leave the state as it is) |

Not called: `mp_tempo_condensation` (FV3's fast_physics group; MPAS has none) and GFS_cloud_diagnostics (cloud cover
by layer; it changes no state). Every difference from GFS v17 in UFS is listed in the row
(`differences_from_shaped_after`), in each run's receipt and in docs/gfs-v17.md.

**Turning it on.** The suite name is the switch:

```
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 6 \
    --forecast-arg=--physics-suite=gfs_v17 --forecast-arg=--radiation-seconds=3600
woof hex forecast ... --physics-suite gfs_v17 --radiation-seconds 3600
```

The first line is the run measured for this release (docs/gfs-v17.md, "Running it"). The hourly radiation is the
suite's own interval; the runs named it as well.

**What it needs.**

- **Start files.** The init door writes the ordinary physics init plus one more file beside it,
  `<physics-init>.gfs_v17.nc`: GFS v17's surface, land, sea-ice and ozone start fields on the mesh, made from the GFS
  analysis (`gfs.tHHz.pgrb2.0p25.f000` and `gfs.tHHz.sfcanl.nc`, including its ozone) and NOAA's public fix files.
  The drag suite's orographic statistics are built once per mesh on the user's machine
  (`rw_mpas_static --gwd-recipe kim2026`) at the door's prepare stage, before any card.
- **NOAA's data files.** RRTMGP's k-distributions and cloud optics, the solar-constant and CO2 tables, GOCART aerosol
  optics, the photochemistry forcing, the C768 soil-colour tiles and the two MERRA-2 aerosol months around the start
  (about 1 GB each) are fetched from NOAA's public bucket into `~/.cache/woof/gfs_v17/` before a card is taken, each
  checked by size and sha256 against woof's pinned list. `WOOF_GFS_RADIATION_DATA=DIR` points at a local copy,
  `WOOF_OFFLINE=1` never fetches, and `python -m woof.core.gfs_radiation_fix --stage --months M1 M2` stages them
  ahead of time for a machine without internet. No file of NOAA's fix set is inside a wheel.
- **Levels.** 55 by default, the door's MPAS grid at 60 km (lid near 11 hPa); `--vertical-spec gfs-v17-l127` on the
  global door gives GFS v17's 127 layers to 79.3 km (run 24 h at 60 km on one 96 GB card and at 120 km on one 32 GB
  card).
- **Time step.** The mesh's own step (360 s at 60 km). TEMPO is called once a step with its own semi-Lagrangian
  sedimentation, as GFS v17's driver runs it when its inner step equals the model step; `--physics
  tempo_inner_seconds=S` sets that inner step. The radiation group runs every 3600 s, the suite's own interval
  (`--radiation-seconds` overrides it): 720 s steps at 120 km, 360 s at 60 km, 180 s at 30 km, 90 s at 15 km.
- **Card memory.** Whole-card peaks measured on one card, default (binary64) GFS physics state: 60 km at 55 levels
  40,923 MiB (a 96 GB card; hours 2 to 6 of a 6 h run 6.82 to 7.07 s each, median 6.94 s); 60 km at 127 levels 84,199 MiB (a 96 GB
  card); 120 km at 127 levels 29,146 MiB (a 32 GB card). With `WOOF_GFS_V17_FP32_POOL=1` (experimental, opt-in: the
  GFS physics state held in binary32, so values change; fast numerics only) 60 km at 55 levels ran on a 32 GB card that had 31,642.6 MiB free
  (26,668 to 29,922 MiB at 360 s steps; 30,548 MiB in a 6 h run at 150 s steps; 1 Dec 2026); since the scalar
  sub-steps of 0.7.4 a 6 h run from GFS 4 Dec 2026 00Z ran out of memory on that card twice, so the door refuses a
  32 GB card for 60 km (0.7.5). The door prices `gfs_v17` from these runs and refuses a card too small for the run by name,
  before the forecast starts. The full table, what each card class holds and the card families measured are in
  docs/gfs-v17.md, "Cards, memory and time".
- **Cards.** One card, or several cards of one host with `--devices` (at 60 km two to four ranks write the one-rank history
  value for value; docs/gfs-v17.md, "Several cards"). The GFS-format files are written on several ranks too (0.7.4).
- **Restart.** `--checkpoint-hours` and `--restart-from` (through `--forecast-arg` on the global door) continue a run
  bit for bit (docs/gfs-v17.md, "Restart").

**Refused by name**, before any card unless said otherwise:

- `--physics tempo_sedi_semi=...` or `--physics tempo_decfl=...`: the suite runs TEMPO's sedimentation as GFS v17
  does (TEMPO's own semi-Lagrangian scheme, factor 10), so a word it would not read is refused.
- A start without the GFS analysis it needs (the pgrb2 file with its ozone, or `sfcanl.nc`), or without the mesh's
  orographic statistics: the start stops naming what is missing.
- A NOAA data file that is missing with `WOOF_OFFLINE=1`, or whose size or sha256 does not match its pin: the start
  stops before a card is taken, naming the file, its URL and the folder it looked in.
- On a 32 GB card, 60 km with the default GFS physics state (the refusal names `WOOF_GFS_V17_FP32_POOL=1`), 60 km with that switch
  (0.7.5: a run with it ran out of memory there part-way through), and
  60 km on 127 levels with either state.
- The coupled ocean (`WOOF_GFS_V17_OCEAN_GRID`, experimental) without woof global or its grid (at the first step),
  over several cards, or on a resume.
- The derivative doors (`woof hex tangent`, `adjoint-test`, `sensitivity`, `param-grad`) with an engine that has
  no GFS v17 derivative package, or with the plan route's words; with `--suite gfs_v17 --mesh MESH --init RUN` they
  run the whole step's window (experimental). What each command checks and reads, and the scheme-level twins, are
  in docs/gfs-v17.md, "Derivatives".

**Not yet measured or not yet right**, each with its detail in docs/gfs-v17.md: forecast skill against observations;
the top layer of the 55-level grid warms over days (its radiation sees an open lid at 11 hPa); in default (fast)
numerics TEMPO's binary32 arithmetic leaves surface rain low against NOAA's Fortran on some columns.

Its schemes, every setting, the start door and data, how each scheme was checked against NOAA's Fortran, and what its
derivatives cover are in docs/gfs-v17.md.

## Front doors

```
woof hex forecast ... --physics-suite rrfs_v2_dev
woof hex forecast ... --physics-suite arwen_mpas_column --physics config_microp_scheme=mp_thompson_aerosols
woof hex forecast ... --physics-namelist namelist.atmosphere
woof hex physics list [--mesh NAME]
woof hex physics resolve --physics-suite NAME [--physics KEY=VALUE ...] [--mesh NAME]
woof hex physics import namelist.atmosphere [--mesh NAME]
```

`--physics KEY=VALUE` takes an MPAS selector (`config_microp_scheme`,
`config_convection_scheme`, `config_pbl_scheme`, `config_sfclayer_scheme`,
`config_lsm_scheme`, `config_gwdo_scheme`, `config_radt_lw_scheme`,
`config_radt_sw_scheme`, `config_radt_cld_scheme`), a WOOF generation selector
(`thompson_version`, `thompson_fork_snow_fall`, `bl_mynn_version`,
`bl_mynn_mixlength`, `mynn_sfclay_variant`, `rrtmg_cloud_optics_form`) or
`config_frac_seaice`. `--convection` given explicitly is the same override as
`--physics config_convection_scheme=...`. A selection behind the column-suite
seam that no profile names is assembled from the option rows and runs as its
own backend row.

Behind the column-suite seam the `auto` cumulus request is decided at the
door from the mesh row's spacing; at 20 km and coarser it selects New
Tiedtke, which the seam carries as its own row (the engine's `cu_physics = 16`
scheme every step, with its cumulus momentum added to the boundary layer's;
`woof.hex.cuda_ntiedtke_column_v841`), as RRFS v2 runs it on its 12 km mesh. A preset that holds the surface layer and PBL (`--preset fast`) was
measured on the frozen suite only and is refused with column-suite physics
unless the cadence is named with `--pbl-cadence`; the receipt of a
column-suite run does not repeat the preset row's YSU/Noah-MP suite as though
it ran.

`--physics-namelist` reads a `namelist.atmosphere`. Every option ends in one
disposition: admitted, ignored as MPAS ignores it (a TEMPO knob when the
microphysics is not TEMPO, a stochastic parameter when stochastic physics is
off), handed to the v8.4.1 dycore namelist door, outside (I/O, decomposition,
restart, printout, soundings, assimilation, the calendar), or refused with the
breakage and the follow-up. Any refusal refuses the run; `--physics` on top of
a namelist is read as if the namelist had said it.

An option the namelist leaves out is read at MPAS's Registry default, as MPAS
runs it, and its disposition says so. A namelist with no
`config_physics_suite` is `mesoscale_reference` (New Tiedtke and Noah, so it
refuses until those are overridden), not hex's default; no radiation interval
is MPAS's 30 min, not hex's 600 s; no `config_frac_seaice` is true. The
defaults are those of MPAS-A v8.4.1, or of the RRFS fork (1d6e370e) for a
namelist naming `hrrrv5`; both are rows in the table (`namelist.registry_defaults`).

A namelist naming a hex suite reads no Registry: that suite's own row decides.
MYNN's mixing switches (`config_mynn_mixscalars`, `config_mynn_mixaerosols`,
`config_mynn_mixnumcon`) are held only when the boundary layer is MYNN, the
only scheme MPAS reads them for.

The namelist's dynamics (`&nhyd_model`, `&damping`, `&limited_area`) must be
the run's own.  `config_dt`, `config_time_integration_order`,
`config_number_of_sub_steps` and `config_monotonic` are taken from the
namelist when their flags (`--dt`, `--time-integration-order`,
`--acoustic-substeps`, `--monotonic`) are absent; the door builds the run's
configuration and refuses, in one message, every other dynamics option it
would not execute, naming the flag that carries it (`config_mpas_cam_coef`
and `config_number_cam_damping_levels` are `--cam-coefficient` and
`--cam-damping-levels`, `config_rayleigh_damp_u` is `--rayleigh-u`,
`config_zd` is `--damping-start-m`). RRFS v2's 12 km namelist therefore runs
with `--cam-coefficient 2.0 --cam-damping-levels 8 --rayleigh-u
--damping-start-m 16000`, its schedule coming from the namelist itself. `config_epssm` is read and ignored, as MPAS-A v8.4.1 ignores it. `woof hex physics import`
prints the verdict per option. RRFS v2's own namelist (rendered) imports
with no refusal: every option is admitted, ignored as MPAS ignores it, handed
to the dycore door or outside. `config_mynn_mixaerosols = 1` is admitted (MYNN's
aerosol-number rates leave the column seam and hex couples them) and TEMPO's
aerosol-aware setting with it.

On the WOOF-ArWen route (`--physics-suite`, e.g. `tempo_edmf`) the eddy sponge
(experimental, off by default; the MPAS suite route refuses it by name) is hex's own option:
`--dynamics config_rayleigh_damp_eddy_levels=N` (with
`config_rayleigh_damp_eddy_timescale_days`, default 1 day) damps the top N
levels' departure from the zonal mean on MPAS's Rayleigh ramp, so tides and
planetary waves near the lid are damped and the zonal-mean jet is not.  It
needs a global mesh.  It does not fix a lid placed too low: on the 45 km
`l127-v2` grid it trades the top level's speed excess for weaker waves
below; `--vertical-spec l127-v3` (lid at 66.3 km) is the grid that removes
the excess.

### Column arithmetic options (experimental, opt-in)

These `--physics` settings choose faster, single-precision arithmetic for one scheme's column. Each is off by
default, each changes the forecast's values, none has been compared with observations, and strict numerics refuses
each one by name.

| setting | suite | what changes | developer word |
|---|---|---|---|
| `config_mynn_math=fast` (default `exact`) | `hrrrv5` | MYNN-EDMF v6.1.1: binary64 operations done in binary32, FMA contraction, CUDA fast exp/log/pow (`woof.hex.mpasphys.rrfs.mynn_math`) | `WOOF_HEX_MYNN_FAST_MATH=1` |
| `satmedmf_precision=single` (default `double`) | `tempo_edmf` | the engine's SA-TKE-EDMF column in binary32 (gpuwm 3.0.8) | `WOOF_SATMEDMF_FAST_FLOAT=1` |
| `gfs_sas_precision=single` (default `double`) | `tempo_edmf` | the engine's GFS SAS column in binary32 (gpuwm 3.0.8) | `WOOF_SAS_FAST_FLOAT=1` |
| `config_tempo_math=mixed` (default `default`), experimental | `hrrrv5` | hex's own TEMPO column (v3.0.3 and v3.2.5): its work area, tables and process rates stay binary32, its saturation, condensation, snow-moment, gamma, nucleation and reflectivity arithmetic is binary64 (`woof.hex.mpasphys.rrfs.tempo_math`). Refused by name in 0.7.0 to 0.7.5 (NaN `refl10cm`); fixed in 0.7.6. It changes forecast values and has not been compared with observations | `WOOF_TEMPO_MIXED_PRECISION=1` |
| `config_tempo_math=exact` | `hrrrv5` | the exact binary64 TEMPO column in fast numerics, for comparison runs | |
| `tempo_precision=mixed` (default `auto`) | `tempo_edmf` | the engine's mixed-precision TEMPO column (gpuwm 3.0.8, `tempo_precision`) | `WOOF_TEMPO_MIXED_PRECISION=1` |

A word selects its option for a run whose setting is the default; `config_mynn_math=exact` named at the door wins
over its word. The words are for development, not for forecasts.

### Non-orographic drag (experimental, opt-in)

```
woof hex forecast ... --physics-suite tempo_edmf --ngw
woof hex forecast ... --physics-suite tempo_edmf --physics config_ngw_scheme=true [--physics config_knob_ugwp_tauamp=PA]
woof hex global --row ROW --cycle CYCLE --vertical-spec l127-v2 --forecast-arg=--physics-suite=tempo_edmf --forecast-arg=--ngw
```

- **What it is.** UGWP v1's non-stationary (non-orographic) gravity-wave drag
  in its MPAS form, the scheme the `hrrrv5` route runs as its `ngw` slot. It is
  the tree's own CUDA port (`woof.hex.mpasphys.ugwp_ngw_v842`, NOAA-GSL/UGWP
  c1c893e, Apache-2.0), which matches the native Fortran word for word on its
  replay decks. On the WOOF-ArWen route (`woof.hex.arwen_ngw`) it takes the step's
  phase-one columns and adds its u, v and potential-temperature rates after
  the orographic drag, as MPAS adds them to the PBL and drag tendencies. It
  runs on the card, every step, on one card and on same-host ranks: two ranks
  on one card wrote the one-card forecast word for word with it on (120 km,
  the row's 55 levels, 2 h, 195,142,116 words).
- **Off by default.** With the switch absent (or `config_ngw_scheme=false`)
  nothing is bound and the forecast is byte-identical to a run without it
  (120 km at 127 levels and 60 km at 55 levels, every value of every frame).
- **The knob.** `config_knob_ugwp_tauamp` is the launch momentum flux in Pa
  (MPAS's key; its Registry default, 0.13e-3, is the default here). It is read
  only with the switch on; given alone it is refused.
- **Where it runs.** It was run on `tempo_edmf` only. The frozen default row
  (`arwen_mpas_column`, which composes hex's own YSU drag) refuses it by name.
  The other suites behind the WOOF-ArWen route's column seams take the same binding
  in phase one and have not been run with it. On an MPAS suite route
  `config_ngw_scheme` is MPAS's own namelist option and that route runs it as
  MPAS does: only inside the UGWP drag suite (`config_gwdo_scheme=bl_ugwp_gwdo`,
  as `hrrrv5` selects). A run there that asks for it without that suite, by
  `--ngw`, by `--physics config_ngw_scheme=true` or by its namelist, is
  refused, because MPAS would switch the drag off and the run would carry the
  switch and no drag.
- **One value.** `--ngw` beside a `--physics config_ngw_scheme=false` or a
  `--physics-namelist` whose `config_ngw_scheme` is `.false.` is refused as two
  values for one option.
- **Known differences from MPAS's call.** The rain that strengthens the
  tropical launch flux is the surface rain the run accumulated over the
  previous step (MPAS passes the last cumulus and microphysics calls' rain);
  MPAS's `rubldiff`/`rvbldiff` and `diag_ugwp` diagnostics are not written.
  The scheme's coefficients are MPAS's (set for RRFS); nothing else was tuned.
- **Restart and local time stepping.** A restart does not carry the previous
  step's rain boundary, so the first drag call after a restart sees no rain and
  a restarted run differs from the continuous one in that step's raining
  (mostly tropical) columns. Neither restart nor local time stepping has been
  run with the drag on.
- **What it costs.** At 120 km and 127 levels on one 32 GB card (40,962
  columns), read from two pairs of runs, off and on back to back on the same
  card: the drag takes 15.8 to 16.2 ms of card time a step (the run's own
  `{"ngw_final": ...}` line at its end), and the median step went from 0.498 s
  to 0.530 s (+6 %) in one pair and from 0.492 s to 0.511 s (+3.7 %) in the
  other. Its first call compiles the kernel for the run's level count: 8 s to
  500 s in these runs (the longest at 55 levels on a loaded host), under a
  second once the kernel store holds it. Its per-thread frame at 127 levels is
  35,312 bytes, so the card's local-memory store grows to about 8.5 GB while it
  runs, and it is kept while the card has room
  (`woof.hex.device_memory_release`): the card peak rose from 19.4 GB to 23.8
  and to 26.5 GB in the two pairs. Device admission charges that store (the
  frame beyond the widest frame it already prices, times the card's resident
  threads, once per rank process on a card), and a card holding several rank
  processes of one member is never priced under that member's measured run
  alone with the drag (55 and 127 levels) plus one store per further process,
  so a run that cannot hold it is refused by name before the forecast starts.
  Two same-host ranks of the 127-level run do not fit one 32 GB card with it
  (each rank process needs its own store at the same moment): give each rank
  its own card.
- **What it has been measured on: one case, and it did not fix what it was
  built for.** 120 km, 127 levels to 45 km with `l127-v2`, GFS 2026-11-25 12Z,
  scored against the GFS 0.25-degree analyses: at 0.13e-3, 1e-3 and 3e-3 Pa
  the 1.5 hPa wind-speed bias at +12 h stays at +1.70 to +1.71 m/s (off:
  +1.71), its RMSE rises with the amplitude (5.83 off, 6.17 at 3e-3), and the
  top-level temperature bias moves toward zero (-1.49 K off, -1.22 K at 3e-3)
  while its RMSE rises (4.32 to 4.45 K). At 5 and 10 hPa every score stays
  within 0.04 of off; at 3 hPa, 3e-3 Pa raises the temperature RMSE at +24 h
  from 2.09 to 2.21 K. The fast top-level speed on that grid is non-zonal
  wind near the lid (the speed bias is positive and the zonal-wind bias
  negative in every scored latitude band), which a drag on the zonal flow does
  not remove. It has not been run on `l127-v3` (the 127-level grid with its
  lid at 66.3 km).

## Inputs a suite needs

* RUC (`sf_ruc`) integrates 9 soil levels: the init must carry them
  (`init_atmosphere` with `config_nsoillevels = 9`); the run checks the init's
  `zs` against RUC's depths.
* The GSL drag (`bl_ugwp_gwdo`) reads the mesh's `<mesh>.ugwp_oro_data.nc`;
  the door looks beside `--grid`, or takes `--orographic-statistics FILE`.
  RRFS publishes that file only for its own meshes, so when it is not there the
  door builds it (`woof.hex.ugwp_oro`, the Rust generator `rw_hex_ugwp_oro`) from
  the 30-arc-second terrain the static reads, on any mesh: global, zoom globe,
  region, point mesh, storm-following member. The country and global doors
  build it at their prepare stage, before any card; the preparation store
  (`WOOF_HEX_PREP_STORE`) keeps it beside the mesh's static (kind `ugwp_oro`).
  By hand: `python -m woof.hex.ugwp_oro --grid G.grid.nc --mesh NAME`.

  The method, from Kim & Arakawa (1995), Kim & Doyle (2005), Beljaars et al.
  (2004) and the GSL drag documentation: per cell, a lat/lon box with the side
  of the cell's nominal spacing (`nominalMinDc / meshDensity**0.25`, else the
  cell's mean `dcEdge`); the terrain minus its 20 km running mean; "ss" from
  that field smoothed at 1.5 km on 30" pixels, "ls" smoothed at 3.5 km on
  2.5' blocks ("ls" = "ss" where a box is under two 2.5' blocks tall, as in
  RRFS's conus3km file); standard deviation, convexity (capped at 10),
  asymmetry and effective length against the box mean in four directions.

  Checked against RRFS's own files on RRFS's own meshes (correlation over land
  cells, and the land mean RRFS / ours):

  | field | conus12km (157,859 cells) | conus3km (2,341,818 cells) |
  |---|---|---|
  | var2dss | 0.996 (40.3 / 40.7 m) | 0.981 (15.7 / 15.3 m) |
  | oa1ss-oa4ss | 0.95-0.96 | 0.82-0.88 |
  | ol1ss-ol4ss | 0.78-0.79 | 0.64-0.77 |
  | conss | 0.77 | 0.55 |
  | var2dls | 0.95 (27.7 / 28.3 m) | = ss |
  | oa1ls-oa4ls | 0.69-0.70 | = ss |
  | ol1ls-ol4ls | 0.47-0.58 | = ss |

  The large-scale fields at 12 km rest on 6-12 2.5' blocks per box, so a
  block's placement moves their counts, and they match less closely than the
  small-scale fields.
* Aerosol-aware Thompson reads `freezeH2O.dat` and `qr_acr_qg_V4.dat`, which no
  wheel carries: run `woof fetch-tables` once. The door refuses before the
  card if they are absent.

## Adding a suite

Add a row to `suites` in the table. A new MPAS spelling of a scheme the seams
carry is a row in `options`. A scheme the seams do not carry is a refused row
naming what breaks and what would lift it. No code path keys on a suite name;
`tests/test_physics_suites.py` holds the table to its schema.
