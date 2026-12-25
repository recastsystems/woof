# Speed benchmarks: the recipe

Each speed row is a sequence of plain `woof` commands on a fresh install: the domain wizard writes the
configuration, `woof go --prepare-only` prepares it on the CPU, `woof go --prepared-root` runs the forecast, and
`woof bench report` reads the finished run's own files and prints the row's statistic. The report runs nothing and
changes no forecast. The numbers a row gives depend on the card, the driver and the host; this page fixes the case,
the commands and the statistic, so that a run on a given card is comparable with a published number for the same
card class.

## Install

Two environments. One domain split across several cards (`--devices N`) is fastest on a free-threaded Python: a GIL
build runs `--devices N` with N above 1 and gives the same files, but its cards take turns on the interpreter lock, and
it prints one line saying so. Two cards ran at 0.78 times the speed of one on a GIL build, and four cards took 289 s per
forecast hour against 130 s on 3.14t.

```sh
# one card (Python 3.12)
uv venv --python 3.12 arwen && uv pip install --python arwen/bin/python "recast-woof[gpu-cu13,geog]"
# several cards (free-threaded Python 3.14t); every multi-card command runs with PYTHON_GIL=0
uv venv --python 3.14t arwen-t && uv pip install --python arwen-t/bin/python "recast-woof[gpu-cu13,geog]"
```

Once per machine (repeat `woof setup` with `arwen-t/bin/gpuwm`):

```sh
arwen/bin/gpuwm setup                                                    # native tools and physics tables
arwen/bin/gpuwm fetch-tables --wif                                       # aerosol climatology for the CONUS recipe
arwen/bin/gpuwm fetch-geog --datasets wrf --root $G                      # the WPS static datasets
arwen/bin/gpuwm fetch-geog --static-source hrrr-conus-v4 --root $G       # the CONUS recipe's native static file
```

`$G` is any directory; every command below takes it as `--geog-root $G`. The WPS datasets unpack to about 28 GB.

## The case

GFS cycle 2026-10-31 12Z, centre 36.0N 97.5W, 3 km, 2 h forecasts, fixed 15 s step, physics profile
`thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1`, hourly history, products off. Default numerics are the fast
ones; the strict row sets `GPUWM_WRF_EXACT=1` on its own preparation and forecast. The CONUS rows use the packaged
CONUS 3 km recipe instead (below).

## The rows

| Row | `woof domain` sizing | Grid | Cards | Statistic |
|---|---|---|---|---|
| extent 600 km | `--point-extent-km 600 --nz 49` | 200 x 160 x 49 | 1 | second half (hour 2) |
| extent 1050 km | `--point-extent-km 1050 --nz 49` | 350 x 280 x 49 | 1 | second half |
| extent 1500 km, fast and strict | `--point-extent-km 1500 --nz 49` | 500 x 400 x 49 | 1 | second half |
| extent 1950 km | `--point-extent-km 1950 --nz 49` | 650 x 520 x 49 | 1 | second half |
| square 500 | `--point-extent-km 1500 --nz 50 --grid 500x500` | 500 x 500 x 50 | 1 | second half |
| strong scaling 1200 | `--point-extent-km 3600 --nz 50 --grid 1200x1200` | 1200 x 1200 x 50 | 1, 2, 4, 8 | second half |
| weak scaling, 250,000 columns a card | `--point-extent-km 2121 / 3000 / 4242 --nz 50 --grid 707x707 / 1000x1000 / 1414x1414` | 707^2, 1000^2, 1414^2 x 50 | 2, 4, 8 | second half |
| CONUS 3 km, 2 h | packaged recipe | 1799 x 1059 x 50, 20 s step | 2, 4, 8 | second half |
| CONUS 3 km, 48 h | packaged recipe, 48 h | 1799 x 1059 x 50 | 8 | `--hours 2-48`, and launch to done / 48 |
| ensemble, 1,000 one-hour members | the 600 km configuration, 1 h | 200 x 160 x 49 | 4 | wall of the whole command |

The grids in the table are what the wizard writes when it is given a 95 GiB card budget (`--vram-gib 95`), which
makes the grid the same on any machine. Repeats: three per one-card row, two per multi-card row; a row's number is the
median of its repeats.

## Commands

`$D` is the row's folder.

### 1. Configuration

```sh
CUDA_VISIBLE_DEVICES= arwen/bin/gpuwm domain --point 36.0,-97.5 --point-extent-km $EXTENT --root-dx 3 --vram-gib 95 \
  --nz $NZ --physics-profile thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1 --clock fixed --source gfs \
  --cycle 2026-10-31T12 --hours 2 --history-interval 3600 --geog-root $G --data-dir $D/gfs_data \
  --out $D/arwen.toml [--grid NXxNY]
```

`--grid NXxNY` writes the root at exactly that many cells around the point instead of the size the wizard fits;
the forcing area and the memory check of the written file follow the stated grid. It takes one domain only
(`--root-dx` with no `--chain`). The wizard writes `$D/arwen.toml` and `$D/arwen.namelist.wps`.

### 2. Preparation (CPU, once per shape; it fetches the GFS files itself)

```sh
CUDA_VISIBLE_DEVICES= arwen/bin/gpuwm go $D/arwen.toml --prepare-only --lake-ice wps --data-dir $D/gfs_data \
  --geog-root $G --outdir $D/prep --run-stamp off
```

The strict row prepares on its own, with `GPUWM_WRF_EXACT=1` in front and `--outdir $D/prep_strict`. The prepared
root `$PREPARED` is the folder under `$D/prep` named `prepared` that holds `proof.json`; the forecast uses the copies
of the configuration and the WPS namelist the preparation wrote under `$D/prep/lake-ice/wps/`.

### 3. Forecast

```sh
# one card (strict row: GPUWM_WRF_EXACT=1 in front, and the strict preparation)
arwen/bin/gpuwm go $D/prep/lake-ice/wps/arwen.toml --prepared-root $PREPARED \
  --wps-namelist $D/prep/lake-ice/wps/arwen.namelist.wps --geog-root $G --products none --no-verify-visuals \
  --outdir $D/run --run-stamp off
# N cards, one domain split in N slabs (strong and weak rows)
PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0,...,N-1 arwen-t/bin/gpuwm go ...the same flags... --devices N
```

Multi-card rows run with the host otherwise quiet: each card is driven from a host thread.

### 4. Report

```sh
arwen/bin/gpuwm bench report $D/run
```

```text
7.628 s per forecast hour (second-half: wall from the middle step record (step 241) to the last (step 480), per forecast hour)
  every step after the first: 7.635 s per forecast hour
  grid: 200 x 160 x 49 at 3 km
  time step: 15 s; steps: 480
  cards: 1
  forecast plus io: 17.107 s
  launch to done: 33 s (...)
  numerics: fast; status: PASS
  woof: 3.0.14 (editable)
  read: .../run/chain/run/progress.jsonl
```

(The 600 km row on one card of compute capability 8.9, from a source install of 3.0.14; shown for the form of the
output.)

## The statistic

| Statistic | What it times | Read from |
|---|---|---|
| second half (default) | wall from the middle step record to the last, divided by the forecast hours between them (3600/dt steps an hour); on a 2 h run, forecast hour 2, with start-up and the first hour's warm-up left out | `progress.jsonl` of the run |
| `--hours A-B` | wall from the last step of hour A-1 to the last step of hour B, divided by B-A+1, with the wall of each hour | `progress.jsonl` |
| forecast plus io | the forecast's own wall with its history writes included, as the run timed it | `report.json`, `timing_seconds.forecast_and_io_inclusive` |
| launch to done | from the start of the `woof go` process to its end | the closing line `woof go` appends to the run's `launch.log` |

```sh
woof bench report RUN_DIR [--hours A-B] [--dt SECONDS] [--log FILE] [--json]
```

`RUN_DIR` is the forecast's `--outdir`. The report also prints the cards (from the run's `devices` receipt; one when
there is none), the grid and time step, the numerics mode, the run's status and the woof version that ran, each as
the run recorded it. `--json` prints the same as one JSON object with the files read. It refuses by name a folder
with no `progress.jsonl`, a run with fewer than four step records, or an hour window the run does not reach. A run
of a release before 3.0.14 has no closing line in its `launch.log`; name its captured `woof go` output with
`--log FILE` for launch to done.

## CONUS 3 km rows

The wheel carries the recipe `woof/data/recipes/hrrr_v4_gsd41.toml`: 1799 x 1059 x 50, 3 km, fixed 20 s step,
Thompson microphysics (mp 28), MYNN, RUC and legacy RRTMG every 15 min; the initial state and the boundaries are the
recipe's own sources, fetched by the preparation. Copy it and change only the length (`H` = 2 for the 2-, 4- and
8-card rows, 48 for the 48 h row):

```sh
src=$(arwen-t/bin/python -c 'import woof,pathlib;print(pathlib.Path(woof.__file__).parent/"data/recipes/hrrr_v4_gsd41.toml")')
sed -E "s/^run_seconds\s*=.*/run_seconds = $((H*3600)).0/; /^\[fetch\]/,/^\[/ s/^hours\s*=.*/hours = $H/" $src > conus_${H}h.toml
CUDA_VISIBLE_DEVICES= arwen-t/bin/gpuwm go conus_${H}h.toml --cycle 2026-10-31T12 --prepare-only --data-dir $D/data \
  --geog-root $G --outdir $D/prep --run-stamp off
PYTHON_GIL=0 arwen-t/bin/gpuwm go conus_${H}h.toml --cycle 2026-10-31T12 --prepared-root $PREPARED --wps-namelist $WPS \
  --products none --no-verify-visuals --devices N --outdir $D/run --run-stamp off
arwen-t/bin/gpuwm bench report $D/run                  # 2 h rows
arwen-t/bin/gpuwm bench report $D/run --hours 2-48     # 48 h row: hours 2 to 48, each hour's wall, and launch to done
```

The 2 h preparation peaked at 54 GB of host memory and wrote 27 GB; the 48 h row writes about 360 GiB of history.

## Ensemble of 1,000 one-hour members (4 cards)

```sh
sed -E "s/^run_seconds\s*=.*/run_seconds = 3600.0/" $D/arwen.toml > $D/arwen_1h.toml   # the 600 km configuration
time PYTHON_GIL=0 arwen-t/bin/gpuwm ensemble $D/arwen_1h.toml --members 1000 --geog-root $G \
  --products none --no-verify-visuals --outdir $D/ens --run-stamp off
```

The statistic is the wall of the whole command (`time`). The door builds the 1,000 members by its own member ladder
and puts members on every visible card. The free-threaded environment runs the members' threads about a fifth faster
than Python 3.12.

## Scope

- The page fixes method, case and commands. A number measured on one card class is not a prediction for another.
- The square and scaling grids are configurations of the same case at stated sizes; `--grid` makes them without an
  edit of the wizard's files.
- The report reads the files the run wrote and nothing else. It does not rerun, re-time or correct a run.
