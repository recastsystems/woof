# Hex global: one command

```
woof fetch-geog      # once per machine: the geography every static needs
woof hex global --row global-120km --cycle 2026-10-11T12 --work-dir RUN
```

`--row` names any row of the table under *Rows*; the 120 km rows are the measured ones.

The static stage builds the mesh's static on your machine, the published meshes' included, so it needs the
geography archive. `woof fetch-geog` stages it once (with gpuwm 3.0.3: 16 datasets, about 2.5 GiB to download and
about 31.3 GiB unpacked, by default into `~/.local/share/woof/WPS_GEOG`, where the static stage looks); `--geog DIR`
names an archive you already have. Without either, the command stops at its static stage, exit 2, with "no geography
root".

`woof hex global` runs a whole global forecast from one row of
`woof/hex/data/global-runs.v1.json` and one cycle. It composes the doors this
package already has and adds none of its own numerics:

| stage | what it does | door |
|---|---|---|
| mesh | fetches the NCAR-published quasi-uniform mesh the row names, once, into the mesh cache; refuses an archive or grid whose SHA-256 is not the pinned one | (fetch) |
| static | builds the native static from that grid, once: `rw_mpas_static --native-init --native-gwd-static` (the MPAS-A v8.4.2 init_atmosphere static stream and its native gravity-wave-drag statistics), and registers the pair as a runtime mesh row so the forecast binds it with its bytes pinned | `rw_mpas_static` |
| init | the row's source (GFS by default; any `init-source --list` row) at the cycle | `init-source` |
| forecast | the forecast door; it picks how many cards the mesh needs from its own capacity rows and spreads it over them (`--devices` names cards instead) | `forecast` |
| products | the standard product set through the Rust renderer | `products` |
| export | the history on a regular lat-lon grid as NetCDF, without drawing | `export` |
| score | the observation scorecard over the whole globe, scored on the CPU; radiosondes from GDAS prepBUFR while NOMADS has the cycle, then from the IGRA2 year-to-date snapshot that covers the run (every case since 2021; only the run's soundings are kept), then the per-station IGRA2 files (`rw_igra2`), so a past case scores too | `score` |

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
(`gfs_v17`, docs/gfs-v17.md) with its binary64 column state; its first line names the suite and the way back.
`GPUWM_FWD_SPEED=1` (experimental) runs it in binary32, faster and with less card memory. `--physics-row mpas` runs
the row's `mpas` arm, MPAS-A's own suite for the mesh from `woof/hex/data/profiles/physics-default.v1.json` (the
default before `gfs_v17`), at the forecast door's own step for that suite. `--physics-row arwen` runs WOOF-ArWen
physics (the arm every row ran before 0.4.6, with its long-step cap). `woof hex global --list` prints each row's
arm (`physics=mpas` for the plain rows), not the `gfs_v17` default a plain run takes.

A suite whose init has its own producer (`hrrrv5`, `rrfs_*`: RUC on nine soil levels and the suite's own static),
named with `--forecast-arg=--physics-suite=SUITE`, is named to the init too, with `--geog` when given (with none,
init-source stages the geography it reads); its start is written to `init/SUITE/`, beside the row's own.

On the `mpas` arm the history's `q2` and `qsfc` can be negative over high snow
and sea ice, as in native MPAS-A v8.4.2, whose Noah land surface writes `qsfc`
and whose surface diagnostics write `q2` with no floor. Correct and exact modes
give the same cells (120 km globe, hours 1 and 2: `q2` below 0 in 40 to 58 of
40,962 cells, minimum -5.7e-4 kg/kg; `qsfc` in 312 to 423, minimum -1.5e-3).

`--physics-row` swaps the physics arm of any row. A new resolution, mesh or
physics arm is a row in the table, not a code path.

## Step

This section is about the MPAS and WOOF-ArWen arms (`--physics-row`); the `gfs_v17` default's settings are in
docs/gfs-v17.md.

A row runs at the mesh's own step (MPAS's 6 s per km, rounded down to divide
the 30 min radiation interval: 600 s at 120 km, 360 s at 60 km, 180 s at
30 km, 90 s at 15 km) unless its physics arm caps it. Both shipped arms run
YSU and carry a 300 s cap (`max_dt_seconds` in the table, with the measured
reason in `max_dt_why`). The cap binds only on an engine that lacks the fix
for its defect: `max_dt_retired_by_engine` names the engine algorithm
identities that carry it, and when the installed engine has all of them the
row runs the mesh's own step. On gpuwm 2.9.0, which has neither bound, the
120 km and 60 km rows run at 300 s. The plan records the step, whether the cap
bound, and either the identities that retired it (`cap_retired`) or the ones
the engine lacks (`engine_lacks`), under `step` in `global-plan.json`;
`--forecast-arg=--dt=...` still overrides it.

The forecast door applies the same cap to its own default step whenever a run
selects YSU (`woof.hex.global_door.default_step_cap`), so a bare
`woof hex forecast` on these meshes takes 300 s on gpuwm 2.9.0 and says so on
start; an explicit `--dt` or a namelist `config_dt` runs as given.

TEMPO picked over an WOOF-route suite carries its own cap, 150 s
(`microphysics_step_caps` in the table, `woof.hex.global_door.microphysics_step_cap`).
The forecast door's default step takes it, and an explicit `--dt` above it
stops before the run and says why. On the 120 km globe (GFS 2026-11-09 00Z),
TEMPO over `arwen_mpas_column` at the mesh's 600 s step stopped within 40
minutes; at 300 s its rain water reached 0.16 kg/kg after an hour and was
still growing; at 150 s it ran 6 h with rain water under 0.6 g/kg and
reflectivity under 39 dBZ. The likely cause, not yet measured, is that the
WOOF-ArWen column steps TEMPO once over the whole model step where MPAS-A
sub-steps its microphysics. The cap goes when the engine names the fix
(`max_dt_retired_by_engine`). MPAS-A's own suites run TEMPO on the MPAS
route and are not capped.

A history interval (`--history-every-minutes`) must be a whole number of the
step the forecast door will run. The global door reads that step from the
flags it hands the forecast door (`woof.hex.global_door.forecast_door_step`):
the suite's radiation interval (`gfs_v17`: 720 s at 120 km, 360 s at 60 km,
90 s at 15 km), the YSU and Grell-Freitas caps, TEMPO's 150 s cap on an
WOOF-route suite (`tempo_edmf`, `rrfs_v2_tempo_candidate`, or
`--physics config_microp_scheme=mp_tempo`), and an explicit `--dt`. An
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
Morrison arm runs Grell-Freitas instead of New Tiedtke and keeps its cap until
its own row has been run at the long step on such an engine.

## Machine surface

Under `--work-dir`:

- `global-plan.json`: the run plan (row, paths, every stage's argument vector,
  the card estimate and, where a measurement exists, the wall estimate).
  `woof hex run-plan ...` prints it and runs nothing.
- `status.json`: rewritten atomically on every transition (schema
  `gpuwm-hex-status-v1`: command, row, stage, stage_index, stage_count, step,
  step_count, started_utc, updated_utc, eta_s, state, reason). `state` is one of
  `running`, `done`, `failed`, `refused`; a refusal is an answer, not a crash.
- `events.jsonl`: one JSON object per event (schema `gpuwm-hex-events-v1`):
  start, stage-start, stage-skip with its reason, step, stage-end, done,
  failed, refused.
- `global.log`: the same events as text.
- `global-receipt.json`: per-stage return codes and seconds.

`woof hex sources --json` lists every init source and every global row for a
workspace to offer.

## Measured

The plain `global-120km` command runs `gfs_v17` in binary64: one forecast hour held 19,169 MiB at its peak on one
card, a 32 GB card class (README, five-minute quickstart). On a 16 GB RTX 5070 Ti (8 Dec 2026) the door refuses it
before the forecast (it needs 20,002.4 MiB free; the card had 15,610.5). That card takes `GPUWM_FWD_SPEED=1` or
`WOOF_GFS_V17_FP32_POOL=1` (the binary32 state; the door asks 13,120.8 MiB free, 13,112 from gpuwm 3.0.18, and a
6 h `GPUWM_FWD_SPEED=1` run reached 11,872 MiB on the card), or `--physics-row mpas`, which runs the MPAS suite
measured below. On that host (31 GB of memory) the 6 h binary32 run was stopped twice by the host's out-of-memory
killer; a 24 h binary32 run with the coupled ocean completed there.

The figures below were measured on 0.4 to 0.6 builds, when the bare command ran MPAS `convection_permitting` (now
`--physics-row mpas`).

`global-120km`, GFS 2026-10-11 12Z, 24 h, one RTX 5070 Ti (16 GB): mesh 2 s,
static 59 s, init 92 s, forecast 263 s door time (144 steps of 600 s), products
24 s, export 5 s; 7.5 minutes for the whole command. The door's predicted peak
was 7,853 MiB.

At the 300 s step (the YSU arms' cap) the same day's forecast took 133 s of
door time on the same card with a warm kernel cache (288 steps); the 263 s
above included the first run's kernel compilation.

The same row and cycle on one RTX 5090 (32 GB), from a fresh install in an empty
home with a geography archive named with `--geog` (a 0.6.1 build, 17 Nov 2026): 4
minutes for the whole command (mesh 7 s, static 27 s, init 48 s, forecast 128 s
with the prebuilt kernel pack fetched, products 13 s, export 17 s). The command
returns when the export is done and its last line says that scoring is still
running; the scorer then works on the CPU (about 9 minutes fetching the globe's
surface-station list, once, at the archive's pace; then the 25 hourly report
windows one at a time), and the scorecard's status leaves QUEUED when it ends.
On a later pre-release build of 0.6.1, same row, cycle and card, the scorer
ended 26 minutes after the command returned and the run folder was 13 GB; on
the same build from a fresh `[gpu]` install, after `woof fetch-geog` and
with no `--geog`, the command returned in 3 min 36 s with the mesh already
cached from an earlier attempt (static 32 s, init 42 s, forecast 106 s,
products 16 s, export 19 s).

## Export

```
woof hex export RUN/forecast --out RUN/export [--window global|region:...] [--field-set full|surface]
```

writes each history frame as a WRF-shaped NetCDF file (`wrfout_d01_<valid>`)
on the window, filed as `<out>/<view>/<valid-day>/`, through the same
`rw_mpas_convert` the render door runs, and keeps the converter's receipt as
`export-receipt.json`. `--remap product` (default) interpolates the state
linearly and remaps accumulations conservatively.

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

`woof hex global --members SPEC` draws each member's maps. The maps of the ensemble (mean, spread, chance, postage
stamps and the rest) are a second command, `woof hex products --ensemble RUN`, or one flag on the first:

    woof hex global --row global-60km --source gefs --cycle 2026-12-15T12 --hours 6 --members 1-5 \
        --ensemble-percentiles --work-dir RUN

`--ensemble-percentiles` (experimental, off by default) draws the ensemble maps after the members' own stages, into
`RUN/ensemble-products`, with the 10th, 25th, 50th, 75th and 90th percentiles of precipitation, 10 m wind and gust. The
percentiles need gpuwm 3.0.16 and at least five members; if either is missing the command says so before a member runs
and draws the other maps. If the maps step fails, the members' forecasts and maps stay, the last line says why, and the
exit code is the step's. `--stage products` draws them again from finished forecasts.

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

History frames are netCDF-4 with shuffle and zlib level 1. Inside the
background history writer, `woof.hex.history_deflate` hands every chunk to the
Rust library `rust/history-deflate`, which compresses them on worker threads
ahead of HDF5 and gives HDF5 the stream its own deflate would have made, so
each file is the same bytes. Measured on a 16-CPU host (8 workers): a 15 km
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
