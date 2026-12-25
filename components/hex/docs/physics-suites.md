# Physics suites

A hex forecast runs one of two kinds of physics. **MPAS-A v8.4.2's own suites**
(`mesoscale_reference`, `convection_permitting`) run through the ported MPAS
physics driver on the MPAS route (`--physics-backend mpasphys`), scheme by
scheme either as native MPAS Fortran or as hex's CUDA port, and are matched
against native MPAS bit for bit: see [the MPAS physics seam](manual/mpas-physics-seam.md)
and [MPAS physics resources](physics-resources.md) for the command and what it builds.

**The default is MPAS physics (0.4.6), chosen by the finest spacing alone (0.8.0).** Every command and every source
reads the same two rows of `src/hexcore/data/profiles/physics-default.v1.json`:

| Finest spacing | What runs |
|---|---|
| under 10 km | the storm physics: `convection_permitting` in correct mode with the `hrrr-like-aerosol` profile, aerosol-aware Thompson with MYNN's cloud in the radiation ([the evidence](regional-gfs-physics-default.md)) |
| 10 km and coarser | `convection_permitting`; a plain global run from a source with a `gfs_v17` start runs `gfs_v17` ([gfs-v17.md](gfs-v17.md)) |

`--physics-mode exact` runs MPAS-A's own `convection_permitting` on every mesh. One option is laid over that set and
changes nothing else: `--physics KEY=VALUE` and `--convection SCHEME` replace the scheme they name. `bl_ysu` brings the
Monin-Obukhov surface layer it reads. A cloud scheme only WOOF-ArWen's physics has (P3, TEMPO, NSSL) runs there with the
set's boundary layer and land. Every command prints the whole set in one line before it starts, with what the run set
itself; a start file without the aerosol fields keeps the suite's own Thompson, and the line says so.

The sunshine and longwave are worked out every 30 minutes at 5 km and coarser and every 10 to 15 minutes on finer
meshes (12 minutes at 3 km), as NOAA's hrrrv5 deck does (`hrrrv5` itself: 15 minutes at 3 and 5 km). Between those calls the sunshine at the ground follows the
sun's angle every step. `--radiation-seconds` sets another interval; exact mode keeps MPAS-A's 30 minutes and holds the
sunshine between calls.

MPAS-A's own default above 10 km, `mesoscale_reference`, runs on the GPU as well (`--physics-suite mesoscale_reference`), at
the cost of `convection_permitting` since 0.4.10 (0.33 s a step for both on a 149,322-cell zoom globe on one 96 GB card;
1.32 s before). The coarse row stays on `convection_permitting` until a scored coarse case against balloons and stations
favours the other. A run of 10 km and coarser on the default says so in its physics line, with the
words that run MPAS-A's own suite instead.

`woof hex physics list` says in plain words what each suite is for, the grid spacings it suits and the model it comes
from; `--json` gives every scheme and option for a program to read. A name that is not a suite is answered with the
nearest one: `--physics-suite hrrr` says `hrrrv5`. NOAA's RRFS v2, the MPAS model that runs as HRRR version 5, is
`hrrrv5`. [One table](hrrrv5-and-noaa.md) says what a plain run of it changes from NOAA's, and `--noaa-settings` runs
NOAA's choices.

MPAS-A's own suites have no TEMPO, NSSL or P3 microphysics. A run that names one of them and no suite
(`--physics config_microp_scheme=mp_tempo`, `mp_nssl2m` or `mp_p3`) runs it on hex's ArWen physics with the default
suite's boundary layer and land, MYNN and Noah, and says so. A run that names the suite is told the words to add. NOAA's
RRFS v2 suite, `hrrrv5`, has TEMPO as its own microphysics and takes NSSL.

RTE+RRTMGP radiation (`--physics config_radt_lw_scheme=rrtmgp_lw`, which brings `rrtmgp_sw`) is not in MPAS-A's
suites either. A run that names it and no suite runs it the same way: on hex's ArWen physics with the default set's
microphysics (aerosol-aware Thompson under 10 km when the start carries the aerosol fields, else Thompson), MYNN and
Noah; convection there follows hex's spacing rule. In 0.7.13 such a run took WSM6, YSU and Noah-MP, the WOOF-ArWen
physics' own set, in their place. A run that names `hrrrv5` with it is told `--physics-suite rrfs_v2_tempo_candidate`,
hex's ArWen physics with the same scheme names (TEMPO, MYNN-EDMF, the MYNN surface layer, RUC, the GSL drag).
Its radiation call costs a fraction of RRTMG's ([the measurement](regional-measurements-2026-09.md#the-forecast-presets-measured-2026-09-27)).
It is not the default: on four 3 h cases its scores were mixed against the reference row.

**`hrrrv5` on a zoom globe.** NOAA's deck has no convection scheme, which is right for its 3 km cells. On a globe whose
cells reach past 5 km (a 96 to 3 km zoom globe), `hrrrv5` runs scale-aware Grell-Freitas in the cells over 5 km and no
scheme in the finer ones, and says so in one line; the coarse cells make convective rain again.
`--physics config_convection_scheme=off` runs NOAA's deck in every cell; exact mode, a region and a named scheme are
unchanged.

**One scheme at a time on `hrrrv5`.** `--physics config_KEY=NAME` changes one scheme of the suite and keeps the rest;
the choices below go with each other. The first name of each row is the suite's own at 3 km.

| what | choices |
|---|---|
| `config_microp_scheme` | `mp_tempo`, `mp_nssl2m`, `mp_thompson`, `mp_thompson_aerosols`, `mp_wsm6`, `mp_kessler` |
| `config_convection_scheme` | `off`, `cu_grell_freitas_li`, `cu_ntiedtke`, `cu_grell_freitas`, `cu_kain_fritsch`, `cu_tiedtke` |
| `config_pbl_scheme` | `bl_mynnedmf`, `bl_ysu` (over `sf_monin_obukhov_rev`, or the classic `sf_monin_obukhov` when named), `bl_myj` (over `sf_myj`), the older MYNN `bl_mynn` (over `sf_mynn`); with YSU or MYJ the cloud fraction is `cld_fraction` unless `config_radt_cld_scheme` names another, since `cld_fraction_mynn` reads MYNN's own cloud, and TEMPO's radii add no subgrid cloud |
| `config_gwdo_scheme` | `bl_ugwp_gwdo`, `off`, `bl_ysu_gwdo` (NOAA's start carries none of its terrain statistics; the run reads the ten of its `--static`, and stops as MPAS does when neither has them), `bl_kim_gwdo` (its statistics are built from the run's mesh, as on every suite) |
| `config_lsm_scheme` | `sf_ruc` (nine soil levels), `sf_noah` (four; `regional`, `country`, `global` and `init` make the start to match) |

NOAA's version of MPAS runs these files of MPAS-A's unchanged, and so does hex. Kessler is the one exception: NOAA's
copy lacks MPAS-A's cap of the saturation vapour pressure at 0.99 of the air pressure, and hex runs MPAS-A's. The
choices are checked to start, to finish and to stay in range; none has been scored against `hrrrv5` as NOAA sets it.
Anything else is refused by name while the run is planned ([what is not connected](mpas-compatibility.md#mpas-schemes-this-release-does-not-run)).

**WOOF-ArWen's physics**, selected with `--physics-suite arwen_mpas_column` (or any
suite below, or a `--physics-backend` row with no suite), is described on this page: a **named suite** plus optional
**overrides**, read from one table,
`woof/hex/data/profiles/mpas-physics-suites.v1.json`. The dycore never reads
it. WOOF-ArWen's physics is graded against observations (MRMS, ASOS), not against
MPAS's physics code.

## The suites

| suite | what runs | seam |
|---|---|---|
| `arwen_mpas_column` (the WOOF-ArWen route's default) | WSM6; hex's convection rule by mesh spacing; YSU over the revised MM5 surface layer; Noah-MP (4 layers); hex's YSU gravity-wave drag; legacy RRTMG with the Xu-Randall cloud fraction | frozen column batch, row `wsm6_column` |
| `arwen_thompson_column` | the default with aerosol-aware Thompson (WRF mp=28) | frozen column batch, row `thompson_aero_column` |
| `rrfs_v2_dev` | a stand-in from before NOAA's own suite ran here: `hrrrv5` is RRFS v2 itself and runs NOAA's code. Shaped after it: aerosol-aware Thompson; no cumulus (New Tiedtke on the 12 km meshes); MYNN-EDMF over the MYNN surface layer; RUC on 9 soil levels; the GSL orographic drag; legacy RRTMG with MYNN's subgrid cloud | column-suite seam, row `mynn_ruc_gsl_column` |
| `tempo_edmf` (experimental, off by default) | TEMPO v3.2.5; the scale-aware TKE moist EDMF boundary layer (SA-TKE-EDMF) over the revised MM5 surface layer; GFS SAS deep and NSCV shallow convection; Noah-MP (4 layers); the GSL orographic drag; RTE+RRTMGP with the Xu-Randall cloud fraction | generic column seam |
| `gfs_v17` (the default of `woof hex global`) | the schemes of NOAA's GFS v17 suite file with TEMPO microphysics and RRTMGP radiation, called each step as GFS's physics group in GFS's order (CUDA ports of ccpp-physics 8b1a00854f), TEMPO after the dynamics; see below and docs/gfs-v17.md | the GFS physics group (`physics_order = "gfs_v17_group"`) |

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

Its sea ice is MPAS's, 3 m thick everywhere, also with another convection scheme or with
`--physics config_microp_scheme=mp_thompson_aerosols`. Other options, `config_gwdo_scheme=off` for one, move the suite to
the generic column seam, where woof's sea ice runs: it grows and melts, and starts at the source's thickness
(docs/init-door.md). `woof hex physics resolve` prints the seam (`frozen` or `engine`), and the run's own line on its sea
ice names the model it has.

### `tempo_edmf`: experimental and unreferenced

`woof hex forecast ... --physics-suite tempo_edmf` (or, on the global door,
`woof hex global --row global-120km --cycle CYCLE --physics-suite tempo_edmf`)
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
- **Time step.** The mesh's own (360 s at 60 km, 720 s at 120 km). Above 150 s
  TEMPO takes its semi-Lagrangian sedimentation, one call per 300 s; the run's
  start says so. To 0.7.13 the default step was held to 150 s.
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

### `gfs_v17`: GFS v17's physics (the global default)

Since 0.7.5 a plain `woof hex global` run takes it, in binary32 since 0.7.6, and since 0.7.12 a plain `woof hex
mesh-plan --global-mesh` run; `run-plan` prices it. On a region or a
country it runs when it is named (`--physics-suite gfs_v17`), and it is experimental there. `woof hex global
--physics-row mpas` runs the earlier default, MPAS-A's `convection_permitting`.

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

**Naming it.** The suite name is the switch wherever it is not the default:

```
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 6 \
    --physics-suite gfs_v17 --radiation-seconds 3600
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
- **Card memory.** A plain run holds its GFS physics state in binary32: 60 km at 55 levels fits one 32 GB card (two 24 h
  runs held 28,262 and 28,306 MiB). With the binary64 state (`WOOF_HEX_FAST_DEFAULT=0`, or `--numerics
  strict`) 60 km at 55 levels held 40,923 MiB and at 127 levels 84,199 MiB, each on a 96 GB card, and 120 km at 127
  levels 29,146 MiB on a 32 GB card. The door prices `gfs_v17` from these runs and refuses a card too small for the run by name,
  before the forecast starts. The full table, what each card class holds and the card families measured are in
  docs/gfs-v17.md, "Cards, memory and time".
- **Cards.** One card, or several cards of one host with `--devices` (at 60 km two to four ranks write the one-rank history
  value for value; docs/gfs-v17.md, "Several cards"). The GFS-format files are written on several ranks too (0.7.4).
- **Restart.** `--checkpoint-hours` and `--restart-from` continue a run
  bit for bit (docs/gfs-v17.md, "Restart").

**Refused by name**, before any card unless said otherwise:

- `--physics tempo_sedi_semi=...` or `--physics tempo_decfl=...`: the suite runs TEMPO's sedimentation as GFS v17
  does (TEMPO's own semi-Lagrangian scheme, factor 10), so a word it would not read is refused.
- A start without the GFS analysis it needs (the pgrb2 file with its ozone, or `sfcanl.nc`), or without the mesh's
  orographic statistics: the start stops naming what is missing.
- A NOAA data file that is missing with `WOOF_OFFLINE=1`, or whose size or sha256 does not match its pin: the start
  stops before a card is taken, naming the file, its URL and the folder it looked in.
- On a 32 GB card, 60 km with the binary64 state or strict numerics, and 60 km on 127 levels with either state.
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
woof hex physics list [--json] [--mesh NAME]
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
`--physics config_convection_scheme=...`.

A scheme that runs with one partner only brings it, and the forecast says so in a line: `config_pbl_scheme=bl_mynn` takes
`cld_fraction_mynn`, another boundary layer over a MYNN suite takes `cld_fraction` and the revised MM5 surface layer, and
RTE+RRTMGP or RRTMG named for one band takes the other band with it. A suite's own setting goes with the scheme it
belongs to: `gfs_v17` with `config_convection_scheme=off` leaves out its `shalconv`. What the command names itself is
never changed. MPAS's CAM radiation (`cam_lw`, `cam_sw`) and Thompson's cloud fraction (`cld_fraction_thompson`) run
here too, in the engine (`ra_lw_physics` and `ra_sw_physics` 3, `icloud` 3).

A selection behind the column-suite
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

`--physics-namelist` reads a `namelist.atmosphere`. One whose `config_physics_suite` is a suite of MPAS's own
(`mesoscale_reference`, `convection_permitting`, `hrrrv5`) runs on the MPAS route, which reads it as MPAS-A does:
MPAS-A 8.4.2's own namelists run unchanged. `woof hex physics import` checks a file by the same rules the forecast
runs it with, on either route, and exits 0 when the forecast would take it.

On WOOF-ArWen's physics every option ends in one
disposition: admitted, ignored as MPAS ignores it (a TEMPO knob when the
microphysics is not TEMPO, a stochastic parameter when stochastic physics is
off), handed to the v8.4.1 dycore namelist door, outside (I/O, decomposition,
restart, printout, soundings, assimilation, the calendar), or refused with the
breakage and the follow-up. Any refusal refuses the run; `--physics` on top of
a namelist is read as if the namelist had said it.

An option the namelist leaves out is read at MPAS's Registry default, as MPAS
runs it, and its disposition says so. A namelist with no
`config_physics_suite` is read as MPAS-A's own default, `mesoscale_reference`, not hex's default; no radiation interval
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
--damping-start-m 16000`, its schedule coming from the namelist itself.
Each has an off form: `--cam-coefficient 0`,
`--no-rayleigh-u` and `--dynamics config_xnutr=0`. `config_epssm` is read and ignored, as MPAS-A v8.4.1 ignores it. `woof hex physics import`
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

### Experiments with storms and low cloud (experimental, opt-in)

Each of these `--physics` settings changes a choice of one scheme that calculations or published measurements speak against.
None has been compared with radar and stations on enough days to be a default, so each is off, and a run without it
compiles the text it always did. `--physics-mode exact` refuses them. They change the forecast's values.

| setting | suite | what changes | what a calculation shows |
|---|---|---|---|
| `config_tempo_drops=experimental` | `hrrrv5` (TEMPO v3.2.5) | Every graupel that melts away leaves a drop, where the scheme keeps fewer the warmer it is; big drops break up at the rate Verlinde and Cotton (1993) fitted, where the scheme allows a tenth of it | More and smaller drops under the melting level: in 6,000 rainy columns of a storm day 7 % more drops in warm air after one step |
| `config_tempo_growth=experimental` | `hrrrv5` (TEMPO v3.2.5) | Rain beside melting graupel evaporates in full (the scheme cuts it to 1 to 99 %); vapour that condenses on melting ice gives it its heat; rain with graupel, hail and snow is read between the entries of the tables; snow rimes at the speed it falls | In the same columns the layers above 0 C cool about a quarter faster. Water and heat close as before |
| `config_mynn_sea_plumes=experimental` | `hrrrv5` (MYNN-EDMF v6.1.1) | Plumes start over the sea at NCAR's thresholds of 20 November 2026, where the air has to be half as unstable at the water and less with height; inside cloud they take in air at 2/height or more | With NCAR's thresholds alone plumes mix the cloud layer two to four times too strongly and clear the low cloud off a cold sea |

```
woof hex forecast ... --physics-suite hrrrv5 --physics config_tempo_drops=experimental
```

### Non-orographic drag (experimental, opt-in)

```
woof hex forecast ... --physics-suite tempo_edmf --ngw
woof hex forecast ... --physics-suite tempo_edmf --physics config_ngw_scheme=true [--physics config_knob_ugwp_tauamp=PA]
woof hex global --row ROW --cycle CYCLE --vertical-spec l127-v2 --physics-suite tempo_edmf --ngw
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
- **Restart.** A checkpoint carries the drag's last rain boundary (its time and
  the accumulated surface rain there), so the first drag call after a restart
  sees the previous step's rain, as the continuous run does; `gfs_v17_drag`
  carries its own the same way. Local time stepping has not been run with the
  drag on.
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

### Calm, cold ground

A start's ground is seldom in balance with the model's first fluxes. MPAS-A's Noah gives the surface of a snow cover no heat
capacity, so it goes to that balance in one step; and in calm air the MYNN surface layer lets the exchange of heat fall to
almost nothing, because the stability of the lowest layer, z/L, may reach 20. Over northern New York on 3 February 2026 the two
together took the snow surface 7.4 C down in the first 18 s and left the 2 m temperature 3.7 C below the stations after an hour.
Correct mode, the default, corrects both in `convection_permitting` and `rrfs_convection_permitting`; `mesoscale_reference` and
`rrfs_mesoscale_reference`, which have Noah with another surface layer, get the first. Exact mode keeps MPAS-A's behaviour.

- **Snow holds heat (RP12).** The top 5 cm of the snow, all of a thinner cover, warm and cool with the surface. The night ends
  in the same balance; the first step no longer jumps to it. Glaciers have the same.
- **Rain and snowfall give the snow their heat once (LB1; LB2 on sea ice).** MPAS-A's Noah counts it twice, at the surface's new
  temperature and at the last step's: 6 mm/h of snowfall 9 C warmer than the surface gave it 32 W/m2 too much, and rain on a
  melting pack in air 1.65 C warmer 11.6 W/m2, 0.12 mm of melt an hour. `--physics-correct-skip=LB1,LB2` leaves both out.
  (`tests/test_snow_takes_precipitation_heat_once.py`)
- **New snow leaves the pack on ice as it is (SD1, SD2).** Noah's land ice and sea ice work out the density of the pack with the
  new snow in it and then set it to 200 kg/m3, whatever fell. The pack keeps the mean of its mass now.
- **Air and ground stay coupled (RP11).** z/L in stable air stays under the limit of NOAA's GFS (`sfc_diff.f`), `0.3 / sqrt(k)`:
  `k` is the grid spacing over 3 km, at most 1, times `sqrt(r g)`, and at least 0.05; `r` goes from 0 at a roughness length of
  0.1 m to 1 at 1 m, and `g` is the green cover, at least 0.1. That is 1.34 over open snow and 0.3 over forest in leaf at 3 km.
  Zheng et al. (2017, doi 10.1175/MWR-D-16-0438.1) describe why a land surface needs such a limit.

One column at 20 m thick layers, air at 268 K and 1 m/s over ground at 258 K, after ten calls:

| Ground | z/L, `mynn` | `gfs` | heat flux (W/m2), `mynn` | `gfs` |
|---|---|---|---|---|
| open snow, roughness 0.02 m | 20 | 1.34 | -2.9 | -12.6 |
| forest in leaf, 1 m | 20 | 0.30 | -5.9 | -63.5 |
| bare forest, 1 m | 20 | 0.53 | -5.9 | -43.8 |

Northern New York from HRRR at 3 km, 3 February 2026 00Z, 60 stations over snow, before and after both (error against the
stations, C; wind in m/s):

| | 2 m temperature, mean error | mean absolute error | 2 m dew point, mean absolute error | 10 m wind, mean absolute error |
|---|---|---|---|---|
| hour 1 | -3.70 to -1.65 | 3.72 to 2.47 | 3.25 to 1.96 | 1.55 to 1.29 |
| hour 3 | -2.71 to -1.48 | 3.51 to 2.84 | 2.58 to 1.77 | 1.69 to 1.39 |
| the night, 12 hours | -1.60 to -0.87 | 3.29 to 2.98 | 2.92 to 2.48 | 1.76 to 1.45 |
| stations with 3 kt or less | -0.89 to -0.28 | 3.09 to 2.92 | 3.05 to 2.64 | 2.04 to 1.56 |
| stations with 7 kt or more | -2.80 to -1.69 | 3.06 to 2.68 | 1.90 to 1.37 | 1.30 to 1.65 |

In the last three hours before sunrise the temperature is no nearer than before (3.40 and 3.46 C at hour 12), and at the stations
with 7 kt or more the wind is 0.35 m/s further off.

Three more nights over snow from HRRR at 3 km, before and after these two and the correction for [cities](#cities), all stations from
hour 1 to the end of the night (mean absolute error; C and m/s):

| | reports | 2 m temperature | 2 m dew point | 10 m wind |
|---|---|---|---|---|
| Wisconsin, 24 January 2026 | 1,244 | 1.85 to 1.77 | 2.01 to 1.65 | 1.54 to 1.27 |
| Kansas, 27 January 2026, windy | 778 | 2.24 to 1.95 | 1.72 to 1.44 | 1.13 to 1.12 |
| Iowa, 16 December 2025 | 993 | 1.96 to 1.94 | 1.82 to 1.73 | 1.59 to 1.27 |

Iowa gains in the evening and loses before sunrise: 1.87 to 1.47 C over the first three hours, 2.50 to 2.84 C at hour 12.

`--physics-correct-skip=RP11,RP12` leaves both out. `WOOF_HEX_STABLE_SURFACE=mynn` gives the MYNN surface layer its own limit
back, and `gfs` gives RRFS's MYNN-SFC, in `hrrrv5` and the `rrfs_v2` suites, NOAA's limit. Those have the RUC land surface and
keep their own by default: near New York the limit made `hrrrv5` 0.23 C worse over the night (2 m temperature, mean absolute
error 3.48 to 3.71 C). `gfs_v17` has this limit already. (`tests/test_stable_surface.py`, `tests/test_noah_ground_v842.py`)

### Cities

MPAS-A's Noah treats a city cell as one slab: ground that conducts 3.24 W/m/K, more than twice any soil's, 5 % green cover and a
leaf resistance of 400 s/m. The surface stays tied to the warm ground below it, so cities stay too warm on clear nights, and little
shades or evaporates by day. Correct mode, the default, corrects this in the suites with Noah: `convection_permitting`,
`mesoscale_reference` and their two RRFS forms (RP10). Exact mode keeps MPAS-A's behaviour.

- **The ground conducts as its own soil does**, and the cell keeps the green cover of its own map, with a lawn's leaf resistance and
  rooting depth and the soil's own water limits. The ground between the green stays built over: it evaporates only when nearly full
  of water.
- **The city gives off its own heat**: per resident of a hectare 0.308 W/m2, plus 0.0102 for every kelvin below 18.2 C and 0.0099 for
  every kelvin above it (Jarvi, Grimmond and Christen 2011, doi 10.1016/j.jhydrol.2011.10.001), for 20 residents per hectare. That is
  6 W/m2 on a mild day and 15 W/m2 at -25 C. Without it, Minneapolis on the night of 24 January 2026 is 0.7 C colder.

Three cases at 3 km from HRRR, 24 h, the default without and with RP10. A station counts as a city station when half or more
of the cells within 6 km are city; day and night follow the model's own sunshine. 2 m temperature, forecast minus station, C:

| | city stations (night, day reports) | city night: mean, mean absolute | city day: mean, mean absolute | all stations, night: mean absolute |
|---|---|---|---|---|
| Dallas and Oklahoma City, 8 December 2026, clear | 10 (139, 100) | +3.11, 3.21 to +0.37, 1.05 | +1.59, 1.60 to +1.23, 1.27 | 1.68 to 1.37 |
| Minneapolis, 24 January 2026, snow | 5 (75, 45) | -0.62, 2.01 to -1.83, 1.89 | +0.39, 0.98 to +0.26, 1.08 | 1.78 to 1.77 |
| Chicago, 6 August 2026 | 8 (84, 107) | -0.51, 0.85 to -0.86, 1.04 | +0.85, 1.53 to +1.10, 1.76 | 1.08 to 1.09 |

The clear winter night loses its warm cities. Where the model already had the cities too cold, on the snowy night and the
summer night, they come out colder still, by 1.2 and 0.35 C, and Chicago's city stations are 0.2 C further off by night and
by day.

`--physics-correct-skip=RP10` leaves it out. (`tests/test_noah_ground_v842.py`)

## Inputs a suite needs

* RUC (`sf_ruc`) integrates 9 soil levels: the init must carry them
  (`init_atmosphere` with `config_nsoillevels = 9`); the run checks the init's
  `zs` against RUC's depths. `init`, `init-source`, `global`, `country`, `regional` and the zoom globe make the start on
  the levels of the suite they are given. A forecast whose suite has other levels than its start makes the start again
  first, with `woof hex init` on the files and choices the start's record names, and says so in one line. The result is
  the start that command makes for the suite. Where a file is gone or has changed, the start was changed after it was made,
  or the analysis of the Great Lakes it has cannot be fetched again (a machine without a network), or it
  is a blend of two sources (`init-source --source hrrr-gfs`), the forecast stops and names the words that make the start directly.

  RUC's snow on land has two forms, named by `WOOF_HEX_RUC_SNOW` for every suite with RUC:

  | form | whose | 1 h after 3 mm of snow at +1.4 C air: skin, bare ground beside it |
  |---|---|---|
  | `hrrr` (default) | the HRRR's WRF branch | +1.0 C, +1.2 C |
  | `ruclsm` (the default with strict numerics) | NOAA-GSL/RUCLSM 8c9f1a8, the same as WRF 4.6.1 | +0.3 C, +1.2 C |

  Where a thin cover melts, `ruclsm` holds the skin of the whole snow tile at freezing, so that a few per cent of snow
  cool the cell. `hrrr` does not, and differs in the cover for a given depth, the snow's conductivity, the albedo of
  a partial cover and the limits on melting. Each matches the Fortran of its name in one column with twelve snow
  amounts over six hours (tests/test_ruc_snow_forms.py). Snow on sea ice is the same in both. A prebuilt RUC device
  image (`MPAS_RUC_DEVICE_IMAGE`) holds and runs `ruclsm`, and is refused with `WOOF_HEX_RUC_SNOW=hrrr`.

  RUC's transpiration has four forms, named by `WOOF_HEX_RUC_TRANSPIRATION` for every suite with this RUC. The pinned
  source (`ruclsm`, the default with strict numerics and with `--noaa-settings`) lets a well-watered canopy transpire
  at 0.8 of the potential rate only past a leaf area of 4, and below that at the land class's plant coefficient
  whatever the leaf area: 0.40 for crops and grass, 0.55 for forest. `leaf` (the default) takes the coefficient times
  the leaf area, never below the coefficient and never above 0.8: the alternative RUC's authors left in the source
  (`module_ruc_land.F90`, `pctot = min(0.8, pc*lai)`). Sparse and dormant plants (leaf area 1 or less) are as
  before, and dry soil still stops every plant (tests/test_ruc_transpiration.py). Over Georgia on 10 July 2025
  (3 km, 12 h, 97 stations) the daytime dew point bias went from -1.97 to -1.66 C and the 2 m temperature bias from
  +1.33 to +1.11 C. A prebuilt RUC device image holds `ruclsm`, and is refused with another form named.

  `crop` (named only) does the same for RUC's crop and natural classes alone (croplands and grasslands on MODIS land
  use), and leaves forest, shrubs and the crop and natural mosaic as they were. `fao56` (experimental, named only) is
  `leaf` with FAO-56's water stress (FAO Irrigation and Drainage Paper 56, table 22: depletion fraction 0.5 to 0.6,
  maize 0.55, soybeans 0.50): a plant transpires at its full rate until half of the root zone's plant-available water
  is gone, where RUC's own rate falls in proportion from field capacity down.

  RUC's water on land has two forms, named by `WOOF_HEX_RUC_WATER` for every suite with this RUC. `whole` (the default)
  closes six gaps of the pinned source (`ruclsm`, the default with strict numerics and with `--noaa-settings`; WRF
  4.6.1 has the same). Rain then equals evaporation, `sfcrunoff`, `udrunoff` and the change of the water in soil, snow
  and canopy. One column, water in mm (tests/test_ruc_water.py):

  | what happens | `ruclsm` | `whole` |
  |---|---|---|
  | 5 mm of patchy snow melt in the sun: reaches the soil, the runoff or the air | 0.4 | 5.0 |
  | an hour of dry wind over 40 mm of snow, 40 % green: leaves the snow, reaches the air | 0.079, 0.048 | 0.047, 0.048 |
  | an hour of dew: leaves the air, gained by the soil | 0.068, 0.113 | 0.069, 0.068 |
  | an hour of sun on wet sandy loam: the soil gives, the air receives | 0.56, 0.35 | 0.35, 0.35 |
  | the same hour on wet sand: leaves the soil at the bottom, in `udrunoff` | 74, 0 | 74, 74 |
  | `sfcevp`, the evaporation since the start | twice | once |

  `udrunoff` falls where water is drawn up from below. The pace of the melt is the snow form's and is the same in both. A
  prebuilt RUC device image holds `ruclsm`.

  Heat between the soil and the skin passes through the plants, for every suite with this RUC, with
  `WOOF_HEX_RUC_GROUND_COVER=1` (the default; `0`, strict numerics and `--noaa-settings` leave it out; woof has the same as
  `GPUWM_RUC_GROUND_COVER`). The pinned RUC joins the skin to the soil 1 cm down with the bare soil's conductivity under any
  plants, 30 to 100 W/m2/K. Now the part of a cell that its plants cover has a conductance of 10 W/m2/K in series with the
  soil's, ECMWF's values for low vegetation (IFS documentation, Part IV, CY43R1, tables 8.1 and 8.2): 85 % of grassland, crops
  and forest, 50 % of shrubs and tundra, and none of towns, deserts, barren tundra and ice. A cell of several classes takes the
  mean of its land by area. The snow-covered part of a cell keeps the pinned path. 2 m
  temperature without and with it, 3 km forecasts from HRRR, mean error and mean absolute error in C: calm Midwest night of 16
  December 2026, 47 airports, hours 1 to 12, 554 reports: +0.92, 1.28 and -0.39, 1.01, with a dew point root mean square error
  of 1.36 and 1.51 (with 85 % in every vegetated cell).

  Four statements of RUC's ground are put right, for every suite with this RUC, with `WOOF_HEX_RUC_GROUND_STEP=corrected`
  (the default; `ruclsm`, strict numerics and `--noaa-settings` keep the pinned source's, which WRF 4.6.1 and the HRRR have
  too). tests/test_ruc_ground_step.py:

  | what | `ruclsm` | `corrected` |
  |---|---|---|
  | vapour of wet ground, against the air's mixing ratio | 0.622 e/p: 1.8 % short at 15 C, 4.4 % at 30 C, 8 % at 40 C on high ground; wet ground in the sun gives 5 to 10 % too little | 0.622 e/(p - e), saturated air's |
  | an hour of night in dry sand 30 cm deep over wet sand, and in wet over dry: heat made or lost at the level between | 8 and 23 W/m2 | under 0.3 W/m2 |
  | an hour of dew: heat that reaches the skin, of the heat the dew sets free | the part that falls on bare soil and through the leaves' pores | all of it |
  | deep soil, 1 to 1.6 m down, after a day: how far rounding alone moves it | 0.06 to 0.10 C (0.2 to 0.6 C after ten days) | 0.001 C |
  | a frosty night over 40 mm of snow, 30 % and 80 % green: heat of the frost that the skin never gets, of 21 and 23 W/m2 | 5 and 14 W/m2; the skin 0.2 and 0.5 C too cold | 0.2 W/m2 |

  Snow, ice and the first step's vapour take the same saturation. The second row is for ground without frost: a column with any
  level below 0 C keeps the pinned heat between its levels, but for the rounding of the fourth row, because there the capacity holds the heat of freezing
  too, and the same division brings most of the heat step `whole` below, which is an option for the reason given there. `whole`
  has all but the first right by itself, with frost in the ground and without.

  RUC's soil and snow keep the heat that enters them, for every suite with this RUC, with `WOOF_HEX_RUC_HEAT=whole`
  (experimental, off by default). Levels, snow and skin are solved together: each flux is taken once and given to both of
  its neighbours, water freezes and thaws at the level that gives or takes the heat, along RUC's own curve of unfrozen water, and snow melts by
  the heat it is given. The flux of heat to the air is that between potential temperatures. The first step of a cold start
  splits each level's water between ice and liquid by the step's own soil (`mosaic_soil`: the mean of the cell's classes),
  once and without heat; `ruclsminit` splits it for the cell's main class. The ground has a snow cover of its own: RUC's
  `snowc` counts snow water, 32 mm for a whole cell in the HRRR form, so 22 mm of new snow, 33 cm deep, cover 0.69, and RUC
  solves the other 0.31 as open ground. The share of the ground under the snow is tanh(4000 h / rho), with the depth h in m
  and the density rho in kg/m3 (Niu and Yang 2007, 1 cm of roughness), and at least `snowc`. From 0.75 on the cell is one
  surface over snow, with `snowc` in its albedo, its emissivity and its melt; a few millimetres of old snow stay patches.
  Sea ice keeps RUC's cover. RUC's levels, conductivities, evaporation and exchange coefficients are as they were. The
  pinned source (`ruclsm`, the default; WRF 4.6.1 has the same) divides the heat that crosses a layer by that layer's own heat capacity, takes latent heat at other places than where ice forms, and in
  patchy snow melts the pack of the whole cell with the heat of the covered part. Its flux to the air is that between the
  temperatures as they are, so ground warms air of its own potential temperature: 11 W/m2 on a plains day with a lowest
  level at 8.7 m. One column after five hours, W/m2 through
  the surface and what soil and snow gained of it (tests/test_ruc_heat.py):

  | case | `ruclsm` | `whole` | skin: `ruclsm`, `whole` |
  |---|---|---|---|
  | 1 C soil, 2 mm of snow, -15 C air | -204, -749 | -296, -295 | -12.4, -9.3 C |
  | 1 C soil, 10 mm of snow, -15 C air | -201, -728 | -302, -298 | -11.4, -9.2 C |
  | 0.85 C bare soil, -5 C air | -234, -13 | -172, -172 | -0.8, -3.6 C |
  | -5 C bare soil, sunny, +2 C air | +325, +91 | +251, +251 | +0.6, +5.1 C |
  | dry soil at noon, 25 C air | +161, +172 | +172, +171 | +49.0, +48.8 C |

  It is off by default because over freezing ground the forecast is not better with it. 2 m temperature of 3 km forecasts from
  HRRR against airports, mean error and mean absolute error in C. woof runs the same heat step; its rows have the plants of
  `GPUWM_RUC_GROUND_COVER` in both columns.

  | Case | reports | `ruclsm` | `whole` |
  |---|---|---|---|
  | woof, Midwest, calm night, 16 December 2026, hours 1 to 12 | 1,298 | -0.09, 1.01 | +1.01, 1.54 |
  | hex, the same night, 47 airports within 200 km, plants in both | 554 | -0.39, 1.01 | +1.18, 1.52 |
  | woof, Kansas, 15 December 2025, first night, hours 1 to 14 | 1,025 | -1.24, 1.43 | -0.55, 1.07 |
  | the day after it, hours 15 to 24 | 734 | -0.48, 1.17 | -1.10, 1.57 |
  | the second night, hours 25 to 30 | 439 | -1.42, 2.02 | -2.00, 2.32 |
  | hex, New York under snow, 3 February 2026, hours 3, 6, 9 and 12, plants in both | 97 | -0.44, 2.68 | -0.62, 2.59 |

  With the heat closed the day-night swing of the 2 m temperature over freezing ground is too small. What makes it small is the
  heat of the water that freezes and thaws in the top centimetres: in columns of three soils under one clear winter sky the
  skin's swing is 9.1 C (ground from +1 C) and 10.6 C (from -3 C), and 11.7 and 12.7 C when that heat is taken out. The pinned
  step loses a part of it. Why the ground at the stations shows less of it (drier top soil, stubble, a warmer start) is open. On the
  Midwest night at 06Z bare ground gave the surface 68 to 77 W/m2, and 60 to 70 with the pinned heat, whose soil was 0.6 to 3 C
  colder 4 cm down. In Kansas at 18Z it took 105 to 130 W/m2, against 66 to 89 into soil that was 1.4 to 4.6 C warmer. Thin new
  snow counts as a whole cover: 27 reports with 5 mm of snow water or more on the Midwest night had a mean error of -3.4 C,
  against +1.1 C.

  On a melting day the two differ less in the snow than in the heat. Columns of grass under 2, 5, 10 and 20 mm of old snow, a
  clear March day of -2 to +8 C, 24 h: hours until less than 0.5 mm of water is left, and W/m2 that soil and snow gain from
  nothing.

  | ground | form | melted after, h | from nothing, W/m2 |
  |---|---|---|---|
  | thawed, +0.5 C | `ruclsm` | 2.6, 3.8, 5.4, 9.0 | 19, 30, 46, 72 |
  | | `whole` | 3.2, 4.3, 5.8, 8.8 | 0, -1, -1, 0 |
  | frozen, -2 C | `ruclsm` | 4.2, 4.7, 6.1, 10.0 | 210, 242, 259, 244 |
  | | `whole` | 3.8, 5.2, 6.8, 11.5 | 0, 0, 0, 0 |

  While the snow melts the skin of `ruclsm` is up to 6 C warmer than that of `whole`. Charging the pack only for the melt of
  its covered part, with the rest of `ruclsm` as it is, is no remedy: snow of 2 to 20 mm then lies longer than the 24 h, and
  on frozen ground under 10 mm or less 73 % or more of the heat from nothing stay. No forecast of a thaw day has been scored against stations.

  It needs `WOOF_HEX_RUC_WATER=whole`. The state's `keepfr3dflag` holds the
  part of each level's temperature that a 32-bit kelvin drops. A prebuilt RUC device image holds `ruclsm`.

  3 km `hrrrv5`, 230 km regions, 12 h, against METAR stations within 190 km at 0, 3, 6, 9 and 12 h: mean absolute error
  of 2 m temperature and dew point, C, mean error in brackets.

  | Start | Stations | `ruclsm` | `leaf` | `crop` | `fao56` |
  |---|---|---|---|---|---|
  | IFS, Iowa, 28 July 2026 12Z | 43 | 3.26 (+3.17), 3.33 (-3.26) | 2.58 (+2.47), 2.60 (-2.48) | 2.74 (+2.65), 2.77 (-2.67) | 1.70 (+1.54), 1.67 (-1.33) |
  | GFS, Iowa, 28 July 2026 12Z | 43 | 1.45 (+0.30), 3.80 (-3.75) | 1.22 (-0.40), 2.88 (-2.81) | 1.33 (-0.23), 3.07 (-3.01) | 1.43 (-1.25), 1.89 (-1.65) |
  | HRRR, Iowa, 28 July 2026 12Z | 43 | 2.14 (+1.99), 2.86 (-2.78) | 1.65 (+1.40), 2.02 (-1.88) | 1.79 (+1.55), 2.24 (-2.09) | 1.15 (+0.65), 1.23 (-0.79) |
  | IFS, eastern France, 7 July 2026 06Z | 21 | 1.28 (-0.59), 1.73 (-0.54) | 1.55 (-0.90), 1.85 (+0.18) | 1.41 (-0.73), 1.70 (-0.20) | 2.12 (-1.53), 2.57 (+1.64) |
  | GFS, Arkansas, 12 August 2026 12Z | 29 | 1.25 (-0.72), 2.07 (-1.02) | 1.56 (-1.18), 2.06 (-0.50) | 1.34 (-0.91), 1.97 (-0.81) | 2.39 (-2.16), 2.44 (+0.66) |
  | GFS, Spain, 24 June 2026 06Z | 7 | 1.31 (+0.11), 2.10 (-0.05) | 1.39 (+0.02), 2.34 (+0.20) | 1.30 (+0.15), 2.20 (-0.00) | 1.55 (-0.28), 2.57 (+0.85) |

  From HRRR's own start, with HRRR's own soil water, the Iowa dew point was as low as from ECMWF and GFS: the dry
  afternoon comes from the transpiration, not from the water a start hands over. `leaf` takes 0.73 to 0.92 C off the
  Iowa dew point error and costs 0.08 to 0.31 C of 2 m temperature on the French, Arkansas and Spanish days. `crop`
  takes 0.56 to 0.73 C off the Iowa error and moves those days by 0.13 C or less. `fao56` closes most of the Iowa gap
  and is the worst of the four on the other three days.

  The two stand-ins, `rrfs_v2_dev` and `rrfs_v2_tempo_candidate`, run WOOF-ArWen's own RUC, and the setting names the same two
  forms there (woof's `ruc_snow`: `wrf_45` for `hrrr`, `wrf_461` for `ruclsm`). They read the monthly
  leaf area of the static file, as `hrrrv5` does, and the land-use table's where the static carries none.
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
  cell's mean `dcEdge`); "ss" from the terrain minus its 20 km running mean,
  smoothed at 1.5 km on 30" pixels; "ls" from the unfiltered terrain on 2.5'
  blocks, minus the terrain the grid itself resolves (the means of the box and
  its eight neighbours, interpolated to each point), as MPAS-A's
  `mpas_gsl_oro_data_lg_scale.F` makes it ("ls" = "ss" where a box is under
  two 2.5' blocks tall, as in RRFS's conus3km file); standard deviation,
  convexity (capped at 10), asymmetry and effective length against the box mean
  in four directions. Through 0.7.13 "ls" too came from the 20 km filtered
  terrain, which left a 120 km cell a third of its mountains; a file made then
  is made anew when a run needs it.

  The box is the one whose middle lies nearest the cell. Until 0.8.0 a box of an
  even number of pixels lay half a pixel (about 0.45 km) north and east of it,
  as on 46 to 53 % of the cells of three meshes checked (3 km, 1 km, 15 to 3 km).
  Files made then are made anew too. Files from RRFS or MPAS-A are used as they
  are.

  The file also carries `elvmax`, the highest 30" terrain in the same box. The
  GFS v17 form of the drag blocks the flow below it, measured from the mesh's
  own surface.

  Checked against RRFS's own files on RRFS's own meshes (correlation over land
  cells, and the land mean RRFS / ours):

  | field | conus12km (157,859 cells) | conus3km (2,341,818 cells) | MPAS-A 8.4.2, 120 km globe (40,962 cells) |
  |---|---|---|---|
  | var2dss | 0.996 (40.3 / 40.7 m) | 0.981 (15.7 / 15.3 m) | 0.997 (58.3 / 55.2 m) |
  | oa1ss-oa4ss | 0.95-0.96 | 0.82-0.88 | 0.89-0.94 |
  | ol1ss-ol4ss | 0.78-0.79 | 0.64-0.77 | 0.94-0.95 |
  | conss | 0.77 | 0.55 | 0.98 |
  | var2dls | 0.995 (28.2 / 28.6 m) | = ss | 1.000 (135.2 / 135.4 m) |
  | oa1ls-oa4ls | 0.86-0.89 | = ss | 0.997 |
  | ol1ls-ol4ls | 0.88-0.91 | = ss | 0.99-1.00 |
  | conls | 0.83 | = ss | 0.99 |

  The third column is MPAS-A's own file for its x1.40962 mesh, native / ours.
  The large-scale fields at 12 km rest on 6-12 2.5' blocks per box, so a
  block's placement moves their counts there.
* Aerosol-aware Thompson reads `freezeH2O.dat` and `qr_acr_qg_V4.dat`, which no
  wheel carries: run `woof fetch-tables` once. The door refuses before the
  card if they are absent.

## Adding a suite

Add a row to `suites` in the table. A new MPAS spelling of a scheme the seams
carry is a row in `options`. A scheme the seams do not carry is a refused row
naming what breaks and what would lift it. No code path keys on a suite name;
`tests/test_physics_suites.py` holds the table to its schema.
