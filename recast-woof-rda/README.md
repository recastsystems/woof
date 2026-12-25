# recast-woof-rda: WOOF's native programs, and WOOF-RDA

This package holds two things. The first is the set of prebuilt programs
[WOOF](https://pypi.org/project/recast-woof/) reads GRIB and NetCDF, downloads, draws maps and writes
its output with. `pip install recast-woof` brings the matching version of this package by itself. The
wheel for Linux x86-64 (glibc 2.28 or newer) holds the programs; on any other system pip installs a
wheel without them, and `woof doctor` names the command that builds each one from source.

The second is WOOF-RDA, described below.

## WOOF-RDA

Rapid data assimilation on GPUs for Recast WOOF: Level II weather radar and surface station reports
brought into a WOOF-HEX-A forecast by 4D-Var, then a forecast with maps.

**Experimental.** Nothing of WOOF-RDA runs until `woof rda` is called. It is in every WOOF install from 1.2.12 on.

See [Regional gradient checks and their limits](https://github.com/recastsystems/woof/blob/main/recast-woof-rda/ADJOINT.md) for the measured scope of each derivative.

## Install

```bash
python3 -m venv ~/woof-env                 # an environment of its own
. ~/woof-env/bin/activate
pip install "recast-woof[gpu]"            # brings recast-woof-rda at the same version
woof rda --help                            # the same program as: woof-rda --help
woof rda doctor --engine fast --gpu 0
```

WOOF carries its own engines and pins their kernel packages, so `gpuwm` and `gpuwm-hex` go into another environment.

It runs on WOOF's own hex engine (`woof.hex`, inside `recast-woof` at the same version) and draws its
maps with WOOF's Rust renderer (`rw_mpas_convert`, `rw_wrfbatch`), which come with this
package (`woof fetch-bridges` stages them where the installed wheel has none).

## Engines

| Engine | Analysis | Forecast | Card |
|---|---|---|---|
| `fast` | Incremental 4D-Var with a small inner model (wind, warmth, vapour, rain, snow and graupel carried by a first-order upwind scheme, with buoyancy and the Earth's rotation, but no pressure, no heat from condensation and no clouds; a TEMPO reflectivity operator), Level II reflectivity and radial velocity, then a surface-station step | WOOF-HEX-A `hrrrv5`, +2 h, maps every 15 min | one card with 28.6 GiB free (32 GB class) |
| `4dvar` | 4D-Var through WOOF-HEX-A's compiled adjoint of the MPAS-A dynamical core and a TEMPO microphysics twin; the inner loop's boundary layer, land and radiation are simplified linearised stand-ins, not adjoints of the `hrrrv5` schemes | WOOF-HEX-A `hrrrv5`, +3 h | one card sized from the mesh receipt; the tape goes to host memory beyond `--max-vram-gib` (measured: one 32 GB card at 125,667 cells x 59 levels, card peak 29.2 GiB at `--max-vram-gib 28.2`, 98 GiB of host memory) |
| `global_4dvar` | Multi-rank global 4D-Var for starts of the `gfs_v17` suite; the model inside its window is WOOF-HEX-A's dynamical core with simpler physics and has none of the suite's vertical mixing, land or cumulus schemes (Python modules, a plan command and the driver module `native_15km_8gpu_4dvar`, two or more ranks on any global mesh; no `woof rda` run command) | | measured in 1.2.7: the 60 km globe as two ranks on one 96 GB card, the 15 km globe as eight ranks on eight 96 GB cards at the default budget of 60 GiB a rank |

No analysis reads MRMS; every cycle receipt lists the files it opened. Card numbers (`--gpu`, `--gpus`) count
the cards `CUDA_VISIBLE_DEVICES` leaves visible, as CUDA does.

## One cycle of the fast engine, end to end

```bash
# 0. Once: the static geography the mesh stage reads (or pass --geog DIR to step 1)
woof fetch-geog --datasets mesh
# 1. A 3 km regional mesh with its HRRR start and boundaries for the hrrrv5 suite, with WOOF-HEX-A
#    (one stage per call; the boundaries must reach the analysis time plus 2 h)
for s in mesh intermediate init lbc; do
  woof hex regional --point 35.8,-88.5 --radius-km 421.423 --background-km 12 --fine-dx-m 3000 \
    --source hrrr --cycle 2025-03-15T17 --hours 4 --forecast-arg=--physics-suite=hrrrv5 \
    --work-dir work --stage $s
done
# 2. The mesh receipt the engines read
woof rda mesh-receipt --work-dir work --out mesh_receipt.json
# 3. Observations for the 60 minutes before the analysis: Level II volumes from the public AWS Open Data
#    bucket unidata-nexrad-level2, surface reports from the Iowa Environmental Mesonet, and the HRRR wind
#    the velocity dealiasing starts from (AWS Open Data)
woof rda build-obs --t0 2025-03-15T18:00:00Z --bounds=-94.12,-82.88,32.10,39.50 --window-min 60 --out-dir obs
# 4. Analysis, forecast and maps on one card
woof rda run --engine fast --mesh-receipt mesh_receipt.json --obs-dir obs \
  --start 2025-03-15T18:00:00Z --center=35.8,-88.5 --bounds=-94.12,-82.88,32.10,39.50 --gpus 0 --out-dir run
```

What a cycle writes under `--out-dir` (`fast`; the `4dvar` engine writes the same files in `--out-dir` itself,
with maps every 15 minutes to +3 h when `--bounds` gives the map window):

| File | What |
|---|---|
| `status.json` | stage, valid time, observations used by kind and count, failure reason (plain words) |
| `cycles/<cycle>/done.json` | written when the cycle's maps are out |
| `cycles/<cycle>/public/forecast/fNNN/{refl10cm_max,t2m,w10m}.png` | maps at +0, 15, 30, 60, 120 min, drawn by WOOF's Rust renderer; grey is the ground outside the forecast |
| `cycles/<cycle>/public/manifest.json` | the maps and their valid times |
| `cycles/<cycle>/cycle_receipt.json` | recipe and its SHA-256, files opened, stage times, card memory |

A failure ends with one line on stderr, `REFUSED (rc=N): ...` for a refusal or `ERROR (rc=1): ...` otherwise,
and `status.json` says `failed` with the reason.

## One cycle of the 4dvar engine

From a `woof hex regional` work folder (here started with `--source rrfs`) and a `build-obs` folder for the
analysis time: a control forecast over the window on the same mesh, then the analysis, its forecast and maps on
one 96 GB card. The control's paths are the mesh receipt's fields `mesh_rows_json`, `mesh_row`, `grid_nc`,
`static_nc`, `init_nc` and `lbc_dir`.

```bash
woof rda mesh-receipt --work-dir work --out mesh_receipt.json
GPUWM_HEX_MESH_ROWS=<mesh_rows_json> woof hex forecast --mesh <mesh_row> --grid <grid_nc> --static <static_nc> \
  --init <init_nc> --lbc-dir <lbc_dir> --start-time 2026-12-10_03:00:00 --hours 1.5 --dt 18 \
  --radiation-seconds 180 --history-every-minutes 15 --physics-suite hrrrv5 --numerics fast \
  --no-products --no-store --out ctrl
woof rda run --engine 4dvar --background rrfs --mesh-receipt mesh_receipt.json --obs-dir obs \
  --ctrl-dir <the folder under ctrl holding history.*.nc> --start 2026-12-10T04:30:00Z \
  --center=33.5,-83.5 --bounds=-89.615,-77.385,28.401,38.599 --gpu 0 --out-dir run
```

A work folder moved or copied after its stages ran gives its receipt and runs on its own files. The
analysis reads the radar of the 15-minute window folder `build-obs` writes (`w15_HHMM_HHMMZ`) and the
surface stations it keeps for training; `status.json` counts what the analysis read, and `cycle_receipt.json`
names the files and gives the stations' fit to the background and to the analysis at the analysis time.

## 4D-Var with a PyTorch forecast model (experimental, opt-in)

`woof rda torch-4dvar` runs WOOF-RDA's global 4D-Var with a PyTorch weather model as the forecast model; the
model's adjoint is its own torch backward. It needs the `torch` extra; without it, nothing above changes (no other
module imports torch). WeatherNext 2 (Hugging Face Transformers 5.26 and later) is two rows of a model table
(`weathernext2-mini`, 1 degree, and `weathernext2`, 0.25 degree); any other model enters as a row or, from Python,
as `CallableModel(step, schema)`.

```bash
pip install "recast-woof-rda[torch,gpu]"   # adds torch, transformers>=5.26, safetensors, xarray, zarr, gcsfs
mkdir -p raw
# GDAS prepBUFR (NCAR GDEX ds337.0, CC BY 4.0, https://doi.org/10.5065/Z83F-N512) and the NCEP aircraft dumps
# (NCAR GDEX ds351.0, CC BY 4.0, https://doi.org/10.5065/39C5-Z211) for the 12Z cycle, which covers 09-15Z, from
# GDEX through the Open Science Data Federation
curl -sSL https://osdf-director.osg-htc.org/ncar/gdex/d337000/tarfiles/2023/prepbufr.20230331.nr.tar.gz \
  | tar -xz -C raw prepbufr.gdas.20230331.t12z.nr
curl -sSL https://osdf-director.osg-htc.org/ncar/gdex/d351000/tarfiles/2023/gdasupaobs.20230331.tar.gz \
  | tar -xz -C raw gdas.aircar.t12z.20230331.bufr gdas.aircft.t12z.20230331.bufr
# ERA5 frames on the model's grid from the public ARCO-ERA5 store (no login): the two frames the model's 6 h
# forecast to the window start is made from, and the static fields
woof rda torch-frames --model weathernext2-mini --revision "<2023" \
  --times 2023-03-30T21:00:00Z,2023-03-31T03:00:00Z --out-dir frames
woof rda torch-4dvar --model weathernext2-mini --revision "<2023" --start 2023-03-31T09:00:00Z --window 6h \
  --obs-raw raw --frames frames --out-dir run --gradient-checkpointing
woof rda torch-maps --run run              # run/maps/*.png
```

What it does:

- **Model.** `step(state, valid_time)` on the card: the model's physical field dictionary (long names, `[1, levels,
  lat, lon]` aloft and `[1, lat, lon]` at the surface, south to north, longitude east from 0, levels in hPa, SI units)
  in, the same dictionary one model step later out. The earlier frame the model conditions on, the static fields,
  the clock forcings and the noise are bound inside. WeatherNext 2's noise vector is one fixed standard-normal draw
  (`--noise-seed`, default 0), the same at every step and iteration: one deterministic member. Its residual decode
  is the extractor's, in torch without the extractor's `detach`; the receipt compares it with `postprocess_forecasts`.
- **Control and cost.** The increment of the window-start state, `dx = B^1/2 v`, and `J = 0.5 v.v + Jo`. B is the
  global driver's two-scale balanced B (synoptic and mesoscale spherical nodes, its balance and its calibrated
  sigmas) on the model's grid and levels. Temperature, wind and humidity increments go to every level; geopotential
  follows hydrostatically; MSLP takes the surface-pressure increment; 2 m temperature and 10 m wind take the
  increment at the ground (log pressure between the levels either side of the surface pressure); vertical velocity
  and sea-surface temperature are not changed.
- **Observations.** The global ingest and its error model (radiosondes, aircraft, surface reports, satellite winds,
  GNSS-RO when given), on the grid's points through interpolation tables built from the latitudes, longitudes and
  levels; hourly slots, read linearly in time between the model's states; Huber quality control; 25% of stations,
  flights and profiles held out by the ingest's fixed hash and never assimilated. Surface pressure is read where the
  model's geopotential profile meets its orography (hypsometric from the levels either side, virtual temperature
  linear in height between them), then taken to the station's height by the operator; the sea-level pressure is
  not read (its reduction over high ground is a convention).
- **Minimiser.** The global driver's L-BFGS (`run_global_4dvar_lbfgs`, its settings); every iteration runs the
  model and its backward. Torch's deterministic algorithms are on by default, so the gradient repeats bit for bit
  (`--nondeterministic` turns them off); `--gradient-checkpointing` recomputes the model's layers in the backward
  to save card memory.
- **Receipt** (`run/receipt.json`): J, Jb and Jo per iteration and by observation type, counts, a gradient check
  (centred differences of J along the steepest descent and random directions, five step sizes), zero-in-zero-out,
  a repeat of the first gradient, the held-out observations' O-B and O-A bias and RMS by type and level band
  (surface reports also by station height), time
  per stage and card peak. The analysis is written in the model's layout (`analysis.nc` at the window start with
  `history_0.nc` before it, `analysis_end.nc` at the window end; `background.nc`, `increment.nc`, `static.nc`).
- **Credit.** WeatherNext 2 weights are Google DeepMind's, CC BY 4.0; a map or page that shows output started
  from them carries that credit. ERA5 frames contain modified Copernicus Climate Change Service information. The
  observations cite NCAR GDEX ds337.0 and ds351.0 (both CC BY 4.0); `torch-maps` writes all of these on every map.
- **Scope.** Global, one window per call; the window is a whole number of model steps. Measured with the Mini at 1
  degree on a 24 GB card: card peak 5.5 GB with `--gradient-checkpointing` (76 s for the whole window with
  its gradient check), 15.0 GB without it (57 s, atomic kernels). The 0.25 degree model (721 x 1440) with
  `--gradient-checkpointing` on a 96 GB card: torch peak 48.6 GB (the caching allocator holds up to
  84 GB when the card has it), host 11.7 GB, 17.6 min for the whole window with its gradient check (57 s a
  backward). Only models whose inputs it predicts are taken (a model that needs a field it does not forecast is
  refused by name).
- **Surface reports** more than 500 m above or below the model's ground (on its grid) are left out and counted in
  the receipt: through that much assumed column their station pressure is biased low by 1-2 hPa on the 1 degree grid.

## Exit codes

`run`, `doctor` and `verify-receipt` end a refusal with one line, `REFUSED (rc=N): ...`, and no traceback.

| Code | Meaning |
|---|---|
| 0 | done |
| 3 | refused input: bad arguments, a box outside the contiguous United States or with no radar in reach, a time mismatch, a changed built-in recipe, a hex engine without the kernels the engine needs, a cycle already running in the same place |
| 4 | missing input: mesh receipt, start or boundary files, observations, WOOF's Rust programs |
| 5 | not enough free card memory |
| 6 | the 4D-Var window was unstable at every step tried (`ERROR (rc=6): ...`) |
| 1 | any other error (`ERROR (rc=1): ...`) |

## Limits

- The contiguous United States only (the radar network and the HRRR and RRFS starts).
- `fast` starts from HRRR only; `--background rrfs` is refused for it.
- From an install, `build-obs` gathers Level II radar and surface stations, and both engines analyse both
  from its folder. The `4dvar` recipes can also read dense surface, VAD, GOES water vapour and GLM files
  (`--aux-obs-dir`); no command here builds those yet.
- The `4dvar` engine has run from the published 1.2.4 wheel on 96 GB cards, on one card and with the analysis
  split over eight, and from the 1.2.7 wheels on one card and split over one and two. Its gradient repeats
  bit for bit from run to run, except with `WOOF_ZERO_ATOMIC_GATHER=0` (not the default). It also
  runs on smaller cards, down to the budgets listed below; a mesh too large for the card stops at the memory check (exit 5).
- `build-obs` leaves out the radar gates that hills hide, by a table of the ground around the 144 radars worked out from
  900 m terrain. Buildings, trees and masts are not in it, nor radars outside the table.
- From sunset into the morning, in the months of migration, birds can look like wind. `build-obs` finds them by comparing
  with the HRRR wind (or that of `--wind-files`) and leaves their winds out; with `--no-hrrr-bg` alone, or when the HRRR file
  cannot be had, they stay in.
- Radar measures wind only up to a folding speed; HRRR's wind says which fold a measurement belongs to. A run that does not start
  from HRRR can name its own files: `build-obs --wind-files FILE...` (a hex start, analysis or history file, or the WPS file its
  start is made from). The 4D-Var leaves out a radar wind that is a whole fold away from its first guess.
- `build-obs --radar-winds volume` (experimental; off by default except with `--live-chunks`) unfolds each radar scan with a wind
  found in that scan, so it needs no HRRR wind; with one, HRRR is one more first guess. On 70 scans held against the Weather Service's own unfolded winds
  0.14% of the gates were more than 10 m/s off without HRRR and 0.11% with it, against 4.39% and 0.71% for `--radar-winds model`. It works
  on a scan of which only the first sweeps are in. It also keeps weak echo by day and the cores of tornadoes,
  which the default leaves out, and takes birds out by dual polarisation, HRRR or not; without HRRR some insects go with them.
  It takes 4 to 6 seconds more a scan on one processor.
- `build-obs --live-chunks` writes what the radars have measured inside the window asked for. A run started late does not
  move the window, and scans begun more than three minutes after the analysis time are not read.
- `build-obs` holds back a fixed 20% of the surface stations, chosen by a hash of the station id, to
  check the analysis against; the stations held back in this release differ from those of earlier
  unreleased runs.
- Built-in recipes are SHA-256 locked (`woof_rda/configs/CONFIG_SHA256SUMS.json`); `--config PATH` takes
  a recipe of your own.
- `--config measured-spread` is an experimental recipe, never chosen on its own. It has two files and takes one by the UTC hour of
  `--start`: `4dvar_hrrr_2025-table_morning.yaml` from 06 to 13 UTC, `4dvar_hrrr_2025-table_daytime.yaml` from 14 to 05 UTC; either
  can be named itself. Each file says where its numbers come from and what the
  days run with it showed. They are for HRRR starts at 3 km
  and their table comes from summer in the south-east. Tested on eight storm days of 2025, none in the West: on five, storms were
  placed better in the mean than with the default and the rain was too much (1.43 times the observed); on the three others it was
  closer to the radar once and about even twice, with 0.63 to 0.98 of the observed rain.
- The global_4dvar driver ran from the 1.2.7 wheels on the 60 km globe (163,842 cells, 59 levels; the GFS
  analysis of 31 Mar 2023 12Z, GDAS observations of 12:00 to 13:00Z) as two ranks on one 96 GB card: a
  60-minute window, nine iterations, the cost down 18 % in 147 and 148 s of iterations; ADJOINT.md gives its
  gradient check. The 15 km globe (2,621,442 cells, the same analysis and observations) ran from the 1.2.7
  wheels as eight ranks on eight 96 GB cards at the default budget of 60 GiB a rank: a 15-minute window of 10
  steps of 90 s, centred checks of 0.9998, 0.9997 and 0.9998 at steps 1e-3, 3e-4 and 1e-4, card peaks of 62 to
  65 GiB and 676 GiB of host memory; nine iterations at that budget (before the repeat fix) lowered the cost 14.75 % in about 470 s.
  Its gradient repeats bit for bit from run to run. In 1.2.7 a budget (`--max-vram-gib`) of 64 GiB or more
  stopped out of card memory at 15 km, and a rank that stopped with an error left the others waiting. In 1.2.8
  one failed rank stops every rank (`RankFailure` names it), and the default budget is each rank's share of its
  card less 1 GiB, at most 60; 64 GiB or more (the tape arena) still runs out of card memory at 15 km with one rank
  on each 96 GB card. In 1.2.9 the arena is made after the first reverse step, beside the physics reverse it
  measured; the 15 km globe has not been run with it, so the default stays at most 60. Its plan command writes a
  plan and exits 3.
- The global driver ran from the 1.2.8 wheels on the 60 km globe as two ranks on one 96 GB card, with the 1.2.8
  observations (the GDAS aircraft dumps in: 49,704 aircraft values against 522), at the default budget (46.5 GiB a
  rank): nine iterations lowered the cost from 71,891.7 to 59,003.8 (-17.93 %) in 552 and 542 s, the same analysis
  in both runs; with the 1.2.7 observations, 44 GiB and the wind check off it gave 1.2.7's analysis word for word.
  The 15 km globe at the default (60 GiB) with the same observations ran nine iterations, -14.32 %, card peaks 63.4
  to 64.7 GiB, 701.3 GiB of host memory (CHANGELOG 1.2.8).
- **Card memory of the regional `4dvar`.** `--max-vram-gib` bounds what the process takes of the card, other programs not
  counted. A budget that is too small is refused before the card is touched, and the refusal names the smallest one.
  It depends on the mesh and on the card, because the driver reserves the reverse's kernel stack for every thread the
  card can hold. Smallest `--max-vram-gib` (GiB) at 59 levels, and the largest mesh with nothing else on the card
  (about 0.7 GiB taken by the system):

  | Card | 36,000 cells | 60,000 | 90,000 | 126,000 | largest mesh, cells |
  |---|---|---|---|---|---|
  | RTX 5070 Ti, 16 GB | 8.7 | 10.9 | 13.8 | 17.2 | 94,000 |
  | RTX 5080, 16 GB | 9.1 | 11.3 | 14.2 | 17.6 | 90,000 |
  | RTX 4090, 24 GB | 10.3 | 12.6 | 15.5 | 18.9 | 161,000 |
  | RTX 5090, 32 GB | 11.5 | 13.8 | 16.7 | 20.1 | 234,000 |
  | RTX PRO 6000 Blackwell, 96 GB | 12.0 | 14.3 | 17.2 | 20.6 | 888,000 |

  The figures are worked out. Measured: 35,879 cells on an RTX 5090 (20 Aug 2026, 17:15Z, a two-stage analysis), where
  the process held at most 11,818 MiB at a budget of 11.5 GiB (42 MiB over) and 13,616 MiB at 13.3 (3 under), with the
  same analysis bit for bit. Other cards and larger meshes have not been run at their smallest budget.
  `woof rda doctor --engine 4dvar --mesh-receipt FILE` gives the figure for a mesh on the card at hand. Leave 1 GiB free
  on top of the budget. The bound does not hold for two ranks on one card, nor in a container
  where the driver does not say how much of the card's memory is the run's own.
- The tape that leaves the card goes to pinned host memory; both engines stop by name
  (`InsufficientHostMemoryError`) before the host, or the process's memory cgroup, would have less than 4 GiB
  left. `WOOF_RDA_TAPE_SPILL_DIR=DIR`, or the global driver's `--tape-spill-dir DIR`, puts it in files under DIR
  instead: the same gradient, slower (one adjoint of the 120 km globe at a 2.5 GiB budget: 46 s from disk, 8 s
  from host memory). The 60 km globe's two ranks on one 32 GB card at 13 GiB a rank took about 75 GiB of host
  memory without it.
- The global ingest (`python -m woof_rda.engines.global_4dvar.obs_ingest --raw-dir DIR`) reads the GDAS prepBUFR
  and, for aircraft, the GDAS aircraft dumps in DIR: the public non-restricted prepBUFR (NCAR ds337.0) carries no
  ACARS; NCAR ds351.0 (`gdasupaobs.YYYYMMDD.tar.gz`, its `gdas.aircar` and `gdas.aircft` files) does. Both are
  CC BY 4.0: cite https://doi.org/10.5065/Z83F-N512 (ds337.0) and https://doi.org/10.5065/39C5-Z211 (ds351.0) where
  they are used (the manifest names ds351.0's per file; `torch-4dvar` receipts and maps carry both).
  The dumps carry no quality mark on most reports: the ingest leaves out the temperatures of an aircraft whose
  temperature hardly moves while it climbs or descends, or that mostly falls outside gross limits, and any single
  temperature outside them; their winds are kept (the manifest's `aircraft_temperature_screen` counts them).
  A temperature or wind that NOAA refused in the prepBUFR is not taken from the dump either.
- The global ingest takes a satellite wind only when its producer's confidence number is 80 or more (60 for the polar
  satellites). It concerns the Meteosat winds, the only ones that stand in the file below those numbers: 93 of 100 of
  them were left out on 31 March 2023, fewer in late 2026. A file that was cut short inside a message stops the ingest
  with the file's name; download it again.
- The global driver leaves out of its cost an upper-air wind more than 25 m/s from the background
  (`--upper-wind-gross-ms`, 0 turns it off).
- `woof rda sharp-acars` (opt-in) writes aircraft ascent and descent soundings from the OU SHARP archive into an
  aux folder for the 4dvar engine; the site states no terms, so it is for research and verification on cases older
  than 48 hours, and it refuses when any report it would ask for is newer (the default asks to an hour after the
  analysis time). The soundings carry no places, so every level stands at the airport; only levels from the ground to
  700 hPa are written, where half of the aircraft are still within 6 to 17 km of it.
- No forecast skill is claimed for this release.

## Tests

```bash
pip install "recast-woof-rda[gpu,dev]==1.2.13"
CUDA_VISIBLE_DEVICES= python -m pytest recast-woof-rda/tests          # CPU
WOOF_RDA_TEST_INIT_NC=/path/to/regional/init.nc python -m pytest recast-woof-rda/tests
```

## Provenance and licence

Apache-2.0 (`LICENSE`, `NOTICE`). Where each file comes from: `PROVENANCE.md`. Dependencies and data:
`THIRD-PARTY-LICENSES.md`.
