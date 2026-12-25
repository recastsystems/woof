# Hex global: one command

```
woof fetch-geog      # once per machine: the geography every static needs
woof hex global --row global-120km --cycle 2026-10-11T12 --work-dir RUN
```

`--row` names any row of the table under *Rows*; the 120 km rows are the measured ones.

The static stage takes the ready static of the 240, 120, 60 and 30 km meshes (19 MB, 75 MB, 299 MB and 1.2 GB, pinned by
SHA-256 in the mesh's row) from the mirror. Where the mirror does not serve it, for the 15 and 10 km meshes, and with
`--geog`, it builds the static on your machine, which needs the geography archive. `woof fetch-geog` stages it once
(about 2.2 GB to download with gpuwm 3.1.0, 2.7 GB with an older one, and about 32 GB on the disk, by default in
`~/.local/share/woof/WPS_GEOG`, where the static stage looks); `--geog DIR` names an archive you already have. Without a ready static or the geography, the command stops at its static stage, exit 2, with "no geography
root". The ready statics are MPAS-A's own form; the forecast moves their two albedo fields into place from a table in the
package, without the geography ([where albedo lies](manual/04-meshes-and-static.md#where-albedo-and-the-drag-statistics-lie)).

The land-use and soil data have false water beside 180 degrees, and so have the ready statics: on the 30 km globe 19 land cells
of Chukotka and Fiji are sea in the file, and 18 more have another soil; on the 60 km globe one and eight, on the 120 and 240 km
globes one cell's soil layers. The package holds the right values of those cells (`published-static-repairs.v1.json`) and the
start is made with them; the init stage says so in one line and the start's receipt under `published_static`. The file itself is
not changed. `WOOF_HEX_PUBLISHED_STATIC=stored` leaves the cells as they are in the file. Strict numerics and
`--forecast-arg=--physics-mode=exact` do the same, since MPAS-A's own static has that water. A start made by an older version is kept
as it is; `--rebuild-init` makes it again.

The ready statics count a blank pixel of the satellite's plant cover as bare ground, so towns and glacier edges hold too few plants.
The package holds a factor for each cell this changes (`data/published-plant-cover`), and the start is made with it, in the same line and
under the same switch ([repairs of the start](start-corrections.md#the-plant-cover-of-towns)).

`woof hex global` runs a whole global forecast from one row of
`woof/hex/data/global-runs.v1.json` and one cycle. It composes the doors this
package already has and adds none of its own numerics:

| stage | what it does | door |
|---|---|---|
| mesh | fetches the NCAR-published quasi-uniform mesh the row names, once, into the mesh cache; refuses an archive or grid whose SHA-256 is not the pinned one | (fetch) |
| static | the mesh's ready static from the mirror, or a build from that grid, once: `rw_mpas_static --native-init --native-gwd-static` (the MPAS-A v8.4.2 init_atmosphere static stream and its native gravity-wave-drag statistics), and registers the pair as a runtime mesh row so the forecast binds it with its bytes pinned | `rw_mpas_static` |
| init | the row's source (GFS by default; any `init-source --list` row) at the cycle | `init-source` |
| forecast | the forecast door, on as many of this machine's free cards as pay for themselves: a further card where each keeps about 65,000 columns of 55 levels (60 km takes two, 30 km eight, 120 km one), more where only that holds the run. A card another program uses is left alone, and the run prints its choice (`--devices` names cards instead) | `forecast` |
| products | the standard product set through the Rust renderer | `products` |
| export | the history on a regular lat-lon grid as NetCDF, without drawing | `export` |
| score | only with `--score` (or `--stage score` for a finished run): the observation scorecard over the whole globe, scored on the CPU inside the command; radiosondes from GDAS prepBUFR while NOMADS has the cycle, then from the IGRA2 year-to-date snapshot that covers the run (every case since 2021; only the run's soundings are kept), then the per-station IGRA2 files (`rw_igra2`), so a past case scores too | `score` |

The command also takes the forecast command's own flags as written: `--physics-suite`, `--physics KEY=VALUE`, `--dt`,
`--convection`, `--radiation-seconds`, `--checkpoint-hours`, `--restart-from` and the others `woof hex forecast --help`
lists, except the ones it sets itself from the row (the mesh, the start, the times and the output folder). The regional,
country, mesh-plan, moving and ensemble commands do the same. The older spelling, `--forecast-arg=--dt=300`, still works
and is the only one versions before 0.8.0 read.

A stage with nothing to do says so in the log and in `events.jsonl`, with the
digest that made the skip safe: a second cycle on the same mesh reuses the
cached grid and static.

## Rows

| row | mesh | cells | physics of a plain run | `--physics-row mpas` |
|---|---|---|---|---|
| `global-120km` | x1.40962 | 40,962 | `gfs_v17` | MPAS: convection_permitting |
| `global-60km` | x1.163842 | 163,842 | `gfs_v17` | MPAS: convection_permitting |
| `global-30km` | x1.655362 | 655,362 | `gfs_v17` | MPAS: convection_permitting |
| `global-15km` | x1.2621442 | 2,621,442 | `gfs_v17` | MPAS: convection_permitting |
| `global-10km` | x1.5898242 | 5,898,242 | `gfs_v17` | MPAS: convection_permitting |
| `global-*-morrison` (120, 60, 30, 15 and 10 km) | as above | | the Morrison suite: Morrison, Grell-Freitas, YSU, revised MM5, Noah, RRTMGP | |
| `global-120km-high-top` | x1.40962 | 40,962 | 80 layers to 50 km (about 1 hPa); `woof hex global` runs it with `gfs_v17` and RRTMG radiation, `woof hex s2s` with ArWen physics (docs/s2s-high-top.md) | |

Since 0.7.5 a plain run (no suite, namelist or physics option and no `--physics-row`, on a row whose physics names
no overrides) from a source with a `gfs_v17` start, `gfs` (the default source) among them, runs GFS v17 physics
(`gfs_v17`, docs/gfs-v17.md) in binary32 (docs/fast-mode.md); its first line names the suite and the way back.
`WOOF_HEX_FAST_DEFAULT=0` keeps the binary64 column state, slower and with more card memory. `--physics-row mpas` runs
the row's `mpas` arm, MPAS-A's own suite for the mesh from `src/hexcore/data/profiles/physics-default.v1.json` (the
default before `gfs_v17`), at the forecast door's own step for that suite. `--physics-row arwen` runs WOOF-ArWen
physics (the arm every row ran before 0.4.6, with its long-step cap). `woof hex global --list` prints the
suite a plain run of each row takes.

A suite whose init has its own producer (`hrrrv5`, `rrfs_*`: RUC on nine soil levels and the suite's own static),
named with `--physics-suite SUITE`, is named to the init too, with `--geog` when given (with none,
init-source stages the geography it reads); its start is written to `init/SUITE/`, beside the row's own.

On the `mpas` arm the history's `q2` and `qsfc` can be negative over high snow
and sea ice, as in native MPAS-A v8.4.2, whose Noah land surface writes `qsfc`
and whose surface diagnostics write `q2` with no floor. Correct and exact modes
give the same cells (120 km globe, hours 1 and 2: `q2` below 0 in 40 to 58 of
40,962 cells, minimum -5.7e-4 kg/kg; `qsfc` in 312 to 423, minimum -1.5e-3).

`--physics-row` swaps the physics arm of any row. A new resolution, mesh or
physics arm is a row in the table, not a code path.

## Sea temperature and sea ice

A plain `gfs_v17` run longer than 24 hours reads the sea temperature and sea ice of its source's own forecast, six-hourly
to the run's last hour (`init-sources.v1.json`, `surface_series.forecast`); a source without such records takes GFS's
forecast of the same cycle, and past GFS's last hour CFS's. The door prints which one it reads before the forecast
starts, writes it into `global-plan.json` under `sea`, and keeps the records in `surface_series.nc` in the run folder.
[What a record changes](gfs-v17.md#sea-temperature-and-sea-ice-through-the-run) is in docs/gfs-v17.md.

`--sea start` keeps the start's sea temperature and ice to the last hour, as every run did up to 0.7.13. A run keeps them
too, and its words say why, when it is 24 hours or shorter, on strict numerics, on another suite, or when the records
cannot be had; `--sea forecast` asks for the records by name, and then a failed download stops the run before a card is
used. A coupled ocean (`--ocean-mode`) and a series given with `WOOF_HEX_SURFACE_SERIES` go before both.

## Step

This section is about the MPAS and WOOF-ArWen arms (`--physics-row`); the `gfs_v17` default's settings are in
docs/gfs-v17.md.

A row runs at the mesh's own step (MPAS's 6 s per km, rounded down to divide
the hour and the history interval: 720 s at 120 km, 360 s at 60 km, 180 s at
30 km, 90 s at 15 km) unless its physics arm caps it. The step need not divide
the 30 min radiation interval: MPAS physics calls radiation on the first step
at or after its time, ArWen physics on the nearest whole number of steps. Both shipped arms run
YSU and carry a 300 s cap (`max_dt_seconds` in the table, with the measured
reason in `max_dt_why`). The cap binds only on an engine that lacks the fix
for its defect: `max_dt_retired_by_engine` names the engine algorithm
identities that carry it, and when the installed engine has all of them the
row runs the mesh's own step. On gpuwm 2.9.0, which has neither bound, the
120 km and 60 km rows run at 300 s. The plan records the step, whether the cap
bound, and either the identities that retired it (`cap_retired`) or the ones
the engine lacks (`engine_lacks`), under `step` in `global-plan.json`;
`--dt ...` still overrides it.

The forecast door applies the same cap to its own default step whenever a run
selects YSU (`woof.hex.global_door.default_step_cap`), so a bare
`woof hex forecast` on these meshes takes 300 s on gpuwm 2.9.0 and says so on
start; an explicit `--dt` or a namelist `config_dt` runs as given.

TEMPO over an WOOF-route suite (`tempo_edmf`, `rrfs_v2_tempo_candidate`, or
`--physics config_microp_scheme=mp_tempo`) runs the mesh's own step. Above
150 s it takes TEMPO's semi-Lagrangian sedimentation, one call per 300 s
(`microphysics_long_steps` in the table), and the run's start names both.
Measured on one `tempo_edmf` forecast at 60 km from the GFS analysis of 5 May
2025 00 UTC, 22 h in, at 360 s and at the 150 s step it was held to before 0.8.0: 2 m
temperature RMS error 3.36 and 3.35 K and 10 m wind 2.29 and 2.28 m/s against
about 3,600 surface stations; global mean rain 2.56 and 2.45 mm; the two
forecasts are 0.16 K RMS apart at 500 hPa.

Every forecast row saves a frame an hour (the 15 and 10 km rows and every zoom
globe saved one every three hours until 0.8.0), or, when an hour does not
divide the run, at the longest part of an hour that does. The plan prints the
frames, their size and the free disk before anything is built.

A history interval (`--history-every-minutes`) must be a whole number of the
step the forecast door will run. A default step moves down to fit it, to no
less than half its length: 15 km with 5-minute history runs 75 s, not 90 s. The global door reads that step from the
flags it hands the forecast door (`woof.hex.global_door.forecast_door_step`):
the suite's radiation interval (`gfs_v17`: 720 s at 120 km, 360 s at 60 km,
90 s at 15 km), the YSU and Grell-Freitas caps, and an explicit `--dt`. An
interval that is not a whole number of steps is refused before any stage,
naming the step; the plan's `step` records it, with `forecast_door` saying
which cap set it when it differs from the global door's own.

Why: at long steps YSU puts single layers at the boundary-layer top that are
5 to 25 K hotter than the layers above and below. On the 120 km globe over
24 h that happened in 3.2 cells per frame at 600 s (worst +24 K), 0.5 at
360 s (worst +23 K) and 0.2 at 300 s (worst +5 K), against 0.1 to 0.2 (worst
+6 to +8 K) in native MPAS-A's own mesoscale_reference runs. With Morrison and
Grell-Freitas one such layer ran away to 381 K in 6.5 h. At 300 s the scores
against sondes and the GFS analysis are the same as at 600 s and the maps
show the same weather.

The cause is two explicit tendencies applied over the whole step that
overshoot their donor layers. YSU's boundary-layer-top heat and vapour
entrainment reaches across several layers at a long step, so the receiving
layer gets more vapour than its donors hold, and microphysics condenses it and
heats that layer; MPAS's own YSU carries the same term. New Tiedtke can ask a
thin layer for more water than it holds: on the 120 km globe at +18 h a layer
over Tibet holding 2.18 g/kg was asked for 4.44 g/kg, and the layer above
became 7.9 K hotter than both neighbours. The engine bounds both: YSU's
entrainment by its donor Courant number (identity
`ysu-wrf-v4.8.0-entrainment-courant-v2`), and New Tiedtke's rates per column so
that no layer loses more water than it holds (identity
`new-tiedtke-wrf461-cumastrn-donor-bound-v2`). Strict reproduction
(`GPUWM_WRF_EXACT=1`) keeps upstream behaviour for both. With both bounds the
`global-120km` row at its own 600 s step showed no hot layer below level 30
over 24 h (13 with neither, 1 with the YSU bound alone), and its maps show the
same weather as before. The WOOF-ArWen arm's cap retires on such an engine. The
Morrison arm runs Grell-Freitas instead of New Tiedtke and keeps its cap. Its own
rows were run for 24 h from GFS 2025-01-19 12Z on a test build of the woof that became 3.1.0, which carries
the YSU bound and Grell-Freitas `grell-freitas-wrf461-gfdrv-corrected-k22-v2`.
Layers more than 5 K hotter than both neighbours below level 30, per hourly
frame: at 120 km 0.92 at 720 s, six seconds per kilometre (13 of 25 frames,
worst +13.2 K), 0.28 at 600 s, the step the mesh takes with radiation every
30 minutes (6 of 25 frames, worst +7.9 K), 0.04 at 450 s and at 360 s (one
frame each), none at 300 s; at 60 km 0.12 at the mesh's own 360 s (3 of 25
frames) and 0.08 at 300 s (2 of 25). The 720 s and 300 s runs show the same
weather at +24 h.

## Machine surface

Under `--work-dir`:

- `global-plan.json`: the run plan (row, paths, every stage's argument vector,
  the card estimate and, where a measurement exists, the wall estimate).
  `woof hex run-plan ...` prints it and runs nothing.
- `status.json`: rewritten atomically on every transition (schema
  `gpuwm-hex-status-v1`: command, row, stage, stage_index, stage_count, step,
  step_count, started_utc, updated_utc, eta_s, state, reason). `state` is one of
  `running`, `done`, `failed`, `refused`, `stopped`; a refusal is an answer, not a crash, and `stopped` is Ctrl-C or
  SIGTERM.
- `events.jsonl`: one JSON object per event (schema `gpuwm-hex-events-v1`):
  start, stage-start, stage-skip with its reason, step, stage-end, done,
  failed, refused, stopped.
- `global.log`: the same events as text.
- `global-output.log`: every line the stages and their programs print. The screen shows each stage and its time, each
  forecast hour, warnings and refusals, and at the end the map page; `WOOF_HEX_SCREEN=full` shows everything there
  instead. `regional` and `country` do the same with `regional-output.log` and `country-output.log`.
- `global-receipt.json`: per-stage return codes and seconds.

Ctrl-C, or SIGTERM from a host, stops the run: a forecast ends at its next step boundary with the frames it wrote
complete, the files above say `stopped` with the stage, one line is printed, and the exit status is 130 or 143. A second
Ctrl-C ends everything at once. `regional`, `country`, `mesh-plan --run`, `s2s` and `hillclimb edit` do the same.

`woof hex sources --json` lists every init source and every global row for a
workspace to offer.

## Measured

The plain `global-120km` command runs `gfs_v17` with its binary32 state (the default since 0.7.6). The door asks
13,112 MiB free, and a 6 h run reached 11,872 MiB on a 16 GB card (8 Dec 2026). `WOOF_HEX_FAST_DEFAULT=0`
or `--numerics strict` runs the binary64 state: one forecast hour of it held 19,169 MiB at its peak and the door asks
20,002.4 MiB, a 24 GB card. The plain `global-240km` command held 6,930 MiB for 6 h (20 Dec 2026) and asks 7,623 MiB, a
10 GB card. On that card's host (31 GB of memory) the 6 h run was stopped twice by the host's out-of-memory killer
on 0.7.6; a 24 h run with the coupled ocean completed there. From 0.8.0 the door checks the computer's free memory
before the mesh and any download, and the kernel compiles leave the forecast's own part free (`host_memory` in the plan:
about 8 GB at 240 km, 11 GB at 120 km, 18 GB at 60 km and 45 GB at 30 km with `gfs_v17`; the MPAS suites hold 5 GB at
120 km, 15 GB at 60 km and 52 GB at 30 km). The `gfs_v17` figures are peaks of runs of one or two hours, reached in the
first steps: 7,884 MiB, 11,274 and 13,622 MiB on two computers, and 18,284 to 21,356 MiB; the 30 km one is worked out.

The figures below were measured on 0.4 to 0.6 builds, when the bare command ran MPAS `convection_permitting` (now
`--physics-row mpas`).

`global-120km`, GFS 2026-10-11 12Z, 24 h, one 16 GB card: mesh 2 s,
static 59 s, init 92 s, forecast 263 s door time (144 steps of 600 s), products
24 s, export 5 s; 7.5 minutes for the whole command. The door's predicted peak
was 7,853 MiB.

At the 300 s step (the YSU arms' cap) the same day's forecast took 133 s of
door time on the same card with a warm kernel cache (288 steps); the 263 s
above included the first run's kernel compilation.

The same row and cycle on one 32 GB card, from a fresh install in an empty
home with a geography archive named with `--geog` (a 0.6.1 build, 17 Nov 2026): 4
minutes for the whole command (mesh 7 s, static 27 s, init 48 s, forecast 128 s
with the prebuilt kernel pack fetched, products 13 s, export 17 s). On a later
pre-release build of 0.6.1 from a fresh `[gpu]` install, after `woof fetch-geog`
and with no `--geog`, the command returned in 3 min 36 s with the mesh already
cached from an earlier attempt (static 32 s, init 42 s, forecast 106 s,
products 16 s, export 19 s).

The command returns when the export is done, and nothing is left running. Its
last line is the command that compares the run with observations and with the GFS
and IFS forecasts, with what that downloads (3.0 GB for this run; 1.7 GB lay
on the disk at a time). `--score` does it as the last stage of the same command. See [the scorecard](forecast-observation-scorecard.md).

## A run stopped and resumed

`woof hex resume RUN`, or the same `global` command again, continues a stopped run from its newest checkpoint in the
same `forecast/` folder. Every hour before the checkpoint stays, so the maps, the export and the scoring cover the
whole forecast. A run keeps a checkpoint without being asked ([other-commands.md](other-commands.md));
`--forecast-arg=--restart-from=<checkpoint>` names another one. Hours that 0.7.13 or earlier left in a
`forecast.resumed-from-<time>` folder are linked back into `forecast/`; a link takes no space of its own.

## Export

```
woof hex export RUN/forecast --out RUN/export [--window global|region:...] [--field-set full|surface]
```

writes each history frame as a WRF-shaped NetCDF file (`wrfout_d01_<valid>`)
on the window, filed as `<out>/<view>/<valid-day>/`, through the same
`rw_mpas_convert` the render door runs, and keeps the converter's receipt as
`export-receipt.json`. `--remap product` (default) interpolates the state
linearly and remaps accumulations conservatively. The files are compressed
netCDF-4; `--nc-format cdf5` or `cdf2` writes an uncompressed classic file for a
program that reads nothing newer, and the receipt names the format written.

`--grib2` also writes the frames as GRIB2, to `<out>/<view>/grib2/`: a
`wrfsfc` file (surface, column and single-level fields) and a `wrfprs` file
(37 pressure levels, 100 to 1000 hPa) a valid time, and a `manifest.json` that
names every message and every field left out, with the reason. A `--field-set
surface` export gives `wrfsfc` alone. The exporter is the engine's (`woof
export-grib2`). `woof hex global --grib2` does it in the export stage, and
`woof hex forecast --grib2` exports the finished run into `<out>/export`.
Every run's history carries what those files read of the surface since 0.8.0:
the friction velocity (the gust and the boundary layer height are derived with
it), the vegetation type, the vegetation fraction and its annual minimum and
maximum, and on the default suite the 2 m potential temperature, roughness,
snow cover, leaf area, canopy water and ground heat flux too. A history written
by an earlier version has none of them to export.

Several windows can share one `--out`, one command each, for example the
parents of two WOOF-ArWen domains:

```
woof hex export RUN/forecast --out RUN/export --window region-latlon:46.5,-121.25,2900,2600 --view west
woof hex export RUN/forecast --out RUN/export --window region-latlon:43.3,-83.25,2900,2500 --view east
```

The first window keeps the names a single export has: `export-receipt.json`
and the column store `columns/`. Every other view's are named for it:
`export-receipt.east.json` and `columns.east/`. Each receipt's `window`,
`view` and `columns.out` name its own window, folder and store. A window given
no `--view` whose default folder (`region`, `global`) another window already
holds is filed under that name with `-w2` added (then `-w3` ...). A `--view`
named for a folder that holds another window's frames is refused unless
`--overwrite` replaces them.

On a variable-resolution mesh (a zoom globe), `--window global` writes each
region at the detail the model has there, the way WRF writes a parent and its
nests: `wrfout_d01` is the whole sphere at the outer mesh's spacing (0.75
degrees for 96 km cells), `d02` onward are lat-lon boxes over each ring at that
ring's spacing (48, 24, 12 and 6 km rings at 0.4, 0.2, 0.1 and 0.05 degrees),
and the last domain is the refined core at its own spacing (0.025 degrees for
a 3 km core). Every file is a regular lat-lon grid, so each carries the 1-D
coordinates `lat`, `lon`, `Time`, `bottom_top`, `bottom_top_stag` and
`soil_layers_stag` as the single whole-sphere file did, and any of them can be
a WOOF-ArWen domain's parent; only a core no lat-lon box holds at its spacing (one
reaching a pole) keeps the refined-core maps' Lambert grid. The receipt's
`stack` lists each grid. A 6 h zoom globe with a
550 km, 3 km core wrote 3.1 GB this way in 32 s, where the whole sphere at the
core's spacing wrote 51 GB in 2 min 43 s; a uniform mesh keeps one grid.

`--follow` exports each frame as the forecast closes it; a one-shot export
afterwards takes the frames the follower wrote (`export-ready.jsonl`) instead
of converting them again. The zoom-globe door (`mesh-plan --run`) starts that
follower itself when `WOOF_HEX_EXPORT_LIVE` holds the export's flags as a JSON
list, e.g. `["--out", "RUN/export", "--window", "global", "--field-set", "surface"]`.

## An ensemble's own maps

`woof hex global --members SPEC` draws each member's maps, then the maps of the ensemble (mean, spread, minimum and
maximum, chance of a threshold, postage stamps and the rest) and its soundings (the mean, and all the members with their
10th to 90th percentile envelope, in `soundings/`) into `RUN/ensemble-products`:

    woof hex global --row global-60km --source gefs --cycle 2026-12-15T12 --hours 6 --members 1-5 --work-dir RUN

The step needs two members with a forecast; with fewer it says so and the run ends as usual. `--skip ensemble-products`
leaves it out. `--ensemble-percentiles` (experimental, off by default) adds the 10th, 25th, 50th, 75th and 90th
percentiles of precipitation, 10 m wind and gust. The percentiles need at least five members; with
fewer the command says so before a member runs and draws the other maps. If the maps step fails, the members'
forecasts and maps stay, the last line says why, and the exit code is the step's. `--stage products`, or
`woof hex products --ensemble RUN`, draws them from finished forecasts: maps newer than every member's frames are kept,
older ones are set aside in `RUN/ensemble-products.before-<UTC>`.

## Every cycle: `--cycle latest` and `woof hex global-cycle`

`--cycle latest` picks the init source's newest cycle that is due, from the
source row's `posting` block in `data/init-sources.v1.json` (its cycle hours
and measured posting lag: GFS 211 min, GEFS 222, ICON 158, AIFS 326, IFS ENS
384, IFS HRES 450), and confirms it by asking the source's own product URLs.
A cycle that is due but not posted yet is waited for (`--max-wait-minutes`,
default 120; `--poll-seconds`, default 60), never replaced by an older one.
A newer cycle that posted early is taken. The plan records the choice under
`cycle_resolution`.

    woof hex global-cycle --row global-60km --store STORE            # the latest cycle, once (cron)
    woof hex global-cycle --row global-60km --store STORE --forever  # each cycle as it posts

The driver runs `woof hex global` for each cycle in its own process, with the
flags it was given, into the parent store. `--work-dir`, `--lead-hours`,
`--from-last-hour` and `--staged` belong to one run and are refused:

| Path | What |
|---|---|
| `STORE/<row>/cycles/<YYYYMMDDHH>/` | the cycle's run folder (the door's layout) and `cycle.json`, listing its published frames by valid time and lead hour |
| `STORE/<row>/latest`, `latest.json` | the newest finished cycle; an older cycle run by hand never moves it back |
| `STORE/<row>/feed.json` | the status feed: driver state, the cycle running and its stage, the next cycle and when it is due, every cycle in the store, skipped cycles, what retention removed |
| `STORE/<row>/events.jsonl` | append-only events |

`--keep N` (default 4) finished cycles stay; older cycle folders the driver
made are deleted after each finished cycle. One driver holds a store row at a
time (`driver.lock`). A cycle already finished in the store is not run again
unless `--rerun`; a failed cycle is not retried in a loop, the schedule moves
on to the next cycle.

## History compression on every core

History frames are netCDF-4 with shuffle and deflate, which every netCDF-4
reader opens. The default codec is `deflate-fast` (libdeflate, level 1) on
both physics routes. `--history-codec deflate` writes zlib: level 4 on the
MPAS-physics route, level 1 on the WOOF-physics route. The values are the
same word for word; on the MPAS-physics route zlib takes 1.7 to 2.0 times the
processor work for a file about 1 to 1.6 percent smaller. `--numerics strict` and
`--physics-mode exact` keep zlib.

An MPAS-physics run writes the monthly ozone climatology (`ozmixm`, `pin`) in
its first history file only: it never changes in a forecast and is 21 to 27
percent of a file. Each later file names the first in its
`static_fields_file` attribute. `--history-ozone every` puts it in all files.

Inside the background history writer, `woof.hex.history_deflate` hands every
chunk to the Rust library `rust/history-deflate`, which compresses them on
worker threads ahead of HDF5. With `--history-codec deflate` it gives HDF5
the stream its own deflate would have made, so each file is the same bytes.
Measured on a 16-CPU host (8 workers): a 15 km
sized frame (2,621,442 cells, 11.8 GB raw) took 143 s on one thread and 53 s
this way, identical sha256; the rest of the 53 s is netCDF's own serial work
(the array transpose, HDF5's chunk copy and shuffle) and the 4.9 GB write.
`WOOF_HEX_HISTORY_DEFLATE=off` writes the single-thread way;
`WOOF_HEX_HISTORY_DEFLATE_THREADS` sets the worker count.

### Morrison precipitation validation

The four Morrison rows use the engine's native signed fallout buckets. Their
rain, snow and graupel accumulations and increments must remain finite, but may
be slightly negative or decrease. Hex preserves those native values. Other
schemes and extra buckets retain nonnegative, nondecreasing accumulation checks.
All schemes still validate finite volume fields and the surface snow ratio.
Validation errors and physics receipts name the selected scheme.
