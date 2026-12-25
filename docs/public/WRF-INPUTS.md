# Use existing WPS or WRF inputs

Native WOOF-ArWen preparation remains the recommended path for new forecasts. Existing
WPS and `real.exe` scripts can also hand their files to the same WOOF-ArWen forecast
runtime.

After `real.exe`, keep `wrfinput_d0*`, `wrfbdy_d01`, and the producing
`namelist.input` together:

```console
woof run --wrfinput wrf-run --outdir forecast
```

To continue a WRF run from a restart file, keep `wrfrst_d0*_<time>` (any
suffix), `wrfbdy_d01` and a `namelist.input` together, and name the file:

```console
woof run --restart-from wrf-run/wrfrst_d01_2019-11-26_23:00:00 --outdir forecast
```

A run directory whose `namelist.input` says `restart = .true.` restarts
from wrf.exe's own file name with plain `woof run --wrfinput wrf-run` (or
`woof run wrf-run`). The state, soil and snow, held radiation, PBL and
cumulus persistence, accumulators and clock come from the file; moist theta
is converted to WOOF-ArWen's dry theta. A file from a run on WRF's adaptive time
step continues on it: the clock takes the file's time and step count, and the
first step is the last one WRF chose. The run ends where the namelist ends;
`--run-seconds` sets the window after the restart instant. State the file
holds for a scheme WOOF-ArWen cannot continue, or a scheme that differs from the
one that wrote it, is refused by name. NCAR's v4.4 benchmark folders
(https://www2.mmm.ucar.edu/wrf/users/benchmark/v44/, for example
`v4.4_bench_conus12km.tar.gz`, 517 MB, 3.2 GB unpacked) run as shipped.

To time a run the way WRF's `rsl.out` reports it, add `--benchmark`:

```console
woof run --benchmark --restart-from v4.4_bench_conus12km/wrfrst_d01_2019-11-26_23:00:00.gnu --outdir woof-restart
```

A benchmark run draws no products and runs no post-run verification. It
ends with one summary, also written to `woof-restart/benchmark-timing.json`:

- **read:** the input import.
- **init:** device restore, physics initialization and the first frame.
- **first step.**
- **steps:** the remaining steps, with their median and mean.
- **write:** from the last step until the last history frame is on disk.
- **finish:** the run receipt and certification capsule, and the worker's exit.
- **total:** from process start, so interpreter start-up and card selection
  are inside it, as they are inside `time woof run ...`.

On a warm start the run line and the step totals count only this run's
steps (for NCAR's 1 h restart leg, 50 steps from step 550). The `Timing for
main` lines keep WRF's own step numbers.

After WPS `metgrid.exe`, keep `met_em.d0*.nc` and the intended
`namelist.input` together. WOOF-ArWen performs its native initialization:

```console
woof run --met-em metgrid-run --outdir forecast
```

Explicit `eta_levels` are preserved exactly. When they are absent, native
initialization generates the requested `e_vert` grid with WRF's automatic
algorithm. Both `auto_levels_opt = 1` and `2` are supported; `max_dz`, `dzbot`,
`dzstretch_s`, and `dzstretch_u` retain their namelist values. Omitted controls
take the WRF defaults (option 2, 1000 m, 50 m, 1.3, and 1.1). The resolved
grid and control values are recorded with the forecast. `--vertical-grid native`
explicitly chooses WOOF-ArWen's native profile instead when no eta list is given.

Native model-level mappings can declare `model_top_pressure_pa`, the interface
above the highest mass level. This lets a native analysis initialize the model
on its own eta ladder and lid. Each target mass level must still be supported
by the decoded pressure column. A declared numerical divergence from WRF real's
strict top test co-locates a target with the highest source mass level when
the target lies above it by at most 2^-16 (1.53e-5) times that source pressure.
The gap is physical as well as numerical: the native top level is a full
pressure that carries the water vapour of its top half-layer, while the target
is the same level's dry pressure, and WRF's moisture integration leaves the top
level undried. At HRRR's 1731.475 Pa top mass level above a 1500 Pa lid this
is 231.475 Pa times the top-level vapour mixing ratio, plus GRIB and FP32
rounding: 0.00061 Pa on 2026-10-03 00Z and 0.00085 Pa on 2025-03-14 06Z, the
second past the earlier four-FP32-epsilon bound. 2^-16 holds a top-level vapour
mixing ratio up to 1e-5 kg/kg and is about 0.1 m in height. The target takes
the source endpoint value and no atmospheric layer is extrapolated. A target
further above the source top is refused, because its values would have to be
invented above the analysis. WRF real.exe has no top tolerance to copy here: it
refuses this start earlier, because its `find_p_top` takes the highest pressure
on the top source level and requires `p_top_requested` to be at least that.
The preprocessing receipt records
`native-pressure-top-colocation-relative-2pow-16-v2`.

Every WRF door, `import-namelist` included, keeps WRF's RRTMG when radiation
scheme 4 is selected. Changing it to RTE+RRTMGP requires `--rrtmg-variant rte-rrtmgp`. Other unsupported
controls fail with the missing capability named; the adapter does not silently
replace explicit physics. `--run-seconds 600` shortens a run within its supplied
forcing coverage.

A met_em or WRF-input domain bigger than the card streams through host memory
with `--tiles`, the switch `woof downscale --tiles` already has:

```console
woof check --met-em metgrid-run --tiles auto
woof run --met-em metgrid-run --tiles auto --outdir forecast
woof run --wrfinput real-run --tiles auto --outdir forecast
```

`--tiles auto` writes `[tiles] mode = "auto"` into the run's configuration, so
a domain the card cannot hold is kept in pinned host RAM and stepped through the
card a tile at a time, and a domain that fits runs resident; `--tiles on` always
streams. It is the `[tiles]` table a TOML run reads (see
[TILES.md](TILES.md)), written by the same function `woof import-namelist
--tiles` writes it with. A streamed met_em domain is restored straight into the
host store, as a prepared TOML run's is, and so is a single domain started from
WRF input files, which also takes that road by itself when the card cannot hold
it. A WRF-input run with nests, a digital filter, an analysis or a WRF restart
still restores its domain on the card and streams beside it. Without the flag no
table is written. `woof check --met-em DIR --tiles MODE` prices the
streamed run. On a card shared with other work, `--tiles-vram-gib GIB` adds the
table's `vram_budget_bytes`, so the tile planner uses that much card memory
instead of all the card's free memory. `--tiles on` is refused with the digital
filter (`dfi_opt`), which runs with every domain held whole on the card, and
with `sst_update = 1`, which reads its sea-surface temperatures for the whole
domain at once; `auto` still runs both on a card that holds them.

Both routes use WOOF-ArWen's shared clocks, physics setup, output, health checks, and
restart machinery. Input hashes, actual humidity/soil interpretation, selected
physics, and initialization choices are recorded under `forecast/input`; users
do not copy hashes into a launch command. The metgrid path prices initialization
and forecast memory separately before preparing a state.

Metgrid soil can contain depth-node stacks (`SOILT`, `SOILM`, `SOIL_LEVELS`) or
layer stacks (`ST`, `SM`, `SOIL_LAYERS`) with the corresponding WPS layer names.
The actual depths must support the selected land model's target geometry.
Flagged analyzed mass categories are retained according to the active physics
package. Flagged number concentrations (QNI, QNC, QNR, QNWFA, QNIFA) are
initialized natively for every package that transports them and are discarded,
as an inactive WRF species is, by a package that does not. The one flagged field
with no species in this build is QNBCA: under `mp_physics = 28` the door refuses
`FLAG_QNBCA = 1` by name, so regenerate the met_em without QNBCA. Likewise, a request for WRF's sea-level-pressure reconstruction is
distinct from the implemented source-pressure/terrain reconstruction.

### What an ERA5 met_em needs, and what is optional

What `woof run --met-em` needs in a met_em (the surface-pressure rules are
`real.exe`'s, the same in WRF 4.6.1 and 4.8.0):

- **Required:** the pressure-level `TT`, `GHT`, `UU`, `VV` and `RH` (or
  `SPECHUMD`), the surface pseudo-level metgrid writes from the 2 m and 10 m
  fields, `PSFC` (ERA5 `surface_pressure`), and the geogrid fields metgrid
  copies in (`HGT_M`, `LANDMASK`, `LU_INDEX`, the soil categories and monthly
  fields). For the land model: `SKINTEMP`, `LANDSEA`, and the soil layers
  (`ST000007`/`SM000007` and the three deeper ERA5 layers become metgrid's
  `ST`/`SM` stacks).
- **Either `SOILHGT` or `PMSL`.** `real.exe` forms the surface pressure on the
  WRF terrain from the driving model's surface pressure and terrain (`sfcprs3`,
  or `sfcprs2` with `sfcp_to_sfcp = .true.`), or, when the driving model's
  terrain is absent, from the sea-level pressure (`sfcprs`). With neither, both
  `real.exe` and WOOF-ArWen stop.
- **Optional: `SOILHGT`, the driving model's terrain.** ERA5 supplies it only
  through its invariant surface geopotential (parameter 129 on the surface),
  which ungrib turns into `SOILHGT`. A met_em made without it starts as
  `real.exe` starts it: surface pressure from `PMSL` through `sfcprs`, and the
  skin and soil temperatures are not adjusted for the height difference between
  the ERA5 terrain and the WRF terrain. The run log says so in one line.
  `smooth_cg_topo = .true.` needs `SOILHGT`, as it does in WRF.

To give the run the driving model's terrain, ungrib the ERA5 surface
geopotential once and hand it to metgrid as a constant:

```text
# 1. a GRIB file holding only the ERA5 surface geopotential (single levels,
#    'geopotential', one time; it does not change), then ./link_grib.csh it
# 2. ungrib it alone, with start_date = end_date = that time:
&share  start_date = 'YYYY-MM-DD_HH:00:00', end_date = 'YYYY-MM-DD_HH:00:00' /
&ungrib prefix = 'ERA5_INV' /
# 3. put the run's dates back and run metgrid as before, with one line added:
&metgrid fg_name = 'FILE', constants_name = 'ERA5_INV:YYYY-MM-DD_HH' /
```

The met_em then carries `SOILHGT` with `FLAG_SOILHGT = 1`.

Moving nests need forcing and static coverage at their future positions. A
directory containing only initial footprints cannot supply that coverage;
prepare a native statics corridor for those requests. These rectangular WRF
files do not establish compatibility with other mesh layouts.

## `use_theta_m` on the WRF doors

`use_theta_m = 1` (experimental) selects moist potential temperature for dynamics. Physics and physical-temperature products use dry theta. `T` in history remains dry theta minus 300 K; `THM` holds the selected prognostic minus 300 K. Set `use_theta_m = 1` in the namelist or shared TOML configuration, or `RunConfig(use_theta_m=1)` in Python. The engine's own configuration default remains 0. Both choices use fast numerics by default.

An omitted namelist key takes the default of the declared WRF version: WRF 4 defaults to 1 and WRF 3.9 defaults to 0. `run --wrfinput` reads the version from the files' `TITLE`; `import-namelist` assumes WRF 4 unless given `--wrf-version 3`. The log and import receipt record the resolved value and its source.

For a requested value of 1, `run --wrfinput` requires matching `USE_THETA_M = 1` metadata and native `THM`, retains that prognostic directly, and retains moist boundary thermal fields. Missing or mismatched selected-variable inputs are refused explicitly. At 0 the existing dry conversion and arithmetic are retained.

Companion exports declare the selected value in `USE_THETA_M`. `T` is dry under both choices, `THM` is the selected prognostic, and boundary `T_B*` couples that prognostic to dry column mass. Use the same setting in stock WRF. Older exports written by 2.8.4 or earlier declared 1 over dry boundary rows and should be written again ([WRF-INTEROP.md](WRF-INTEROP.md)).

The moist route has completed a one-hour forecast matching all 190 common floating fields of native strict WRF 4.6.1 at every history time in the documented configuration. See `docs/dev/theta-m-port-audit.md` for that configuration, source coverage and concrete limits. This strict comparison does not change the fast default. Hydrostatic integration and digital filtering remain unavailable because their required solves and filter are absent.

A moist-theta engine checkpoint continues identically to an uninterrupted run in the tested configuration. Strict continuation from a native WRF restart file completes in the tested configuration with either thermal setting, but neither setting reproduces native continuation word for word. The source audit records this existing restart limitation and separates it from the engine checkpoint proof.

The first `wrfbdy_d01` record of an export is the coupling of the exported `wrfinput_d01` itself, as `real.exe` always writes it. A preparation whose start state comes from a separate analysis (`--initial-inputs`) built its boundary from the boundary source, so that first record and its tendency are rewritten the way WRFDA's `da_update_bc` rewrites them after an analysis: the values become the new start's coupling and the tendency still reaches the prepared boundary at the end of the first interval; later records are the prepared ones unchanged. When the preparation forces the Thompson-aerosol numbers at the boundary (`mp_physics = 28` with aerosols from input), `QNWFA_B*` and `QNIFA_B*` carry those tables; run WRF with `use_aero_icbc = .true.` to use them. Exports written by 2.8.6 or earlier with `--initial-inputs` held another atmosphere in that first record (stock WRF's outer row jumped by up to 10 m/s and 8 K in its first minute on a 3 km RAP crop, and `run --wrfinput` refused the pair), and mp 28 exports held zero aerosol tables; write them again.

What the files hold: WRF 4.0 through 4.7.1 `real.exe` writes `wrfinput` `T` as dry theta-300 under both settings and `THM` as the prognostic (moist theta-300 under `use_theta_m = 1`, equal to `T` otherwise), and `wrfbdy` `T_BXS` and its siblings couple the prognostic with dry column mass. At option 0 WOOF-ArWen reads dry initial `T` and converts a moist boundary with its own vapour and mass. At option 1 it retains native `THM` and moist boundary values. Import checks that the first boundary record equals the coupling of the initial file's selected representation. A stock WRF 4.6.1 pair passes at both settings bit for bit. A `real.exe` build that fuses multiply-adds rounds that rebuild differently; the difference is bounded by a few FP32 steps of the full theta (a few hundred K) times the column mass, and the check allows that bound at each point. The refusal `wrfbdy T west does not match initial wrfinput_d01` states what was compared and how far apart the two files are, and names the case where the boundary holds dry theta under `USE_THETA_M = 1`: WRF 3.7 to 3.9.1.1 `real.exe` wrote that (`use_theta_m` entered the namelist in 3.7; no `THM` variable; its solver converted at run time), WRF 4.x never does. `use_theta_m = 0` in the producing namelist remains a fine setting: the files then hold dry theta everywhere and the import applies no vapour conversion.

## `fine_input_stream` on the WRF doors

`fine_input_stream = 2` is WRF's delayed-nest-start stream: the nest takes only its static and masked land-surface fields from its own input and interpolates the rest from the parent. `import-namelist`, `run --wrfinput` and `run --met-em` all accept it and announce it at the terminal as a declared divergence, except for a delayed nest on `run --met-em`, which is started as WRF starts it (below). The delayed child starts at its declared start time either way; what differs is where its masked surface state comes from, which in WOOF-ArWen is the child's own-grid analysis rather than a `real.exe` `wrfinput`.

On `woof run --met-em` (and `woof check --met-em`) a nest that starts later
than d01 is started as WRF starts it. Run metgrid with that domain's
`namelist.wps start_date` at its start, keep the `met_em.d02.*` it writes beside
d01's files, and set the domain's `start_*` in `namelist.input` to that time:

```text
namelist.wps    start_date = '2026-03-02_12:00:00','2026-03-02_15:00:00',
namelist.input  start_hour = 12, 15,
                fine_input_stream = 2, 2,
```

Both commands then print, before anything is prepared, when each late nest
starts and what it is born from:

- with `fine_input_stream = 2`, when d01 reaches the nest's start, the whole
  nest is interpolated from d01's state at that time and moved onto its own
  met_em terrain with WRF's column-mass adjustment (`adjust_tempqv` and the
  base-state re-derivation of `start_domain`); its land use, soil, skin,
  canopy water, snow and sea ice come from its met_em file at that time. The
  start need only be a d01 step. One difference from `wrf.exe`: the nest's outer
  rows keep its own terrain instead of being blended toward d01's, because
  every nest on this door stands on its unblended met_em terrain, and a resumed
  run must rebuild exactly that ground;
- with `fine_input_stream = 0`, every field comes from the nest's own met_em at
  its start, which must then be a forcing time (a multiple of
  `interval_seconds` after d01's start).

The run writes `nest-births.json` beside the history: for each late nest its
time, its stream, the met_em file it read, the terrain shift and the digest of
the parent state it was born from. A run stopped before or after the birth
resumes with `--restart`; after the birth it continues in its own `--outdir`,
where d01 keeps the strip of the nest's box. With `--tiles`, or on a card too
small for the tree, d01, the nest or both stream, and the nest is born into its
host store a slab at a time.

A column that mixes the two (`fine_input_stream = 2, 2, 2`, d02 starting with
d01 and d03 later) is recorded apart: d03 as honoured, d02 as the divergence
above. Refused by name before anything is prepared: a nest with no met_em file
at its start, for example `d02: namelist.input starts this domain at
2026-03-02_13:00:00, so it needs .../met_em.d02.2026-03-02_13:00:00.nc, which is
not there` (files before the start are left out); a nest that starts before its
parent, between two parent steps, or at or after the end of the run, also when
`--run-seconds` shortens it; and a `fine_input_stream = 0` nest off a forcing
time. `fine_input_stream = 0`, WRF's other defined value, is what WOOF-ArWen already does for every domain and is recorded without a divergence. An index WRF does not define is refused by name, with both defined values stated. The RW-WPS support report and the importer read this answer from one function, so a namelist pair the report passes is a pair the importer imports.
