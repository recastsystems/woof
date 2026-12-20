# Speed benchmarks: the recipe

Each speed row is a plain `woof hex` command on a fresh install, followed by `woof hex bench report`, which
reads the finished run's own files and prints seconds per forecast hour by the row's statistic. The report runs
nothing and changes no forecast. Earlier measurements, with their receipts, are in the
[benchmark ledger](benchmark-ledger.md).

## Install

```sh
python3 -m venv hex && . hex/bin/activate
pip install "recast-woof[gpu-cu13]"            # multi-card rows: "recast-woof[gpu-cu13,nccl-cu13]"
woof fetch-geog --datasets mesh --root GEOG  # WPS geography for the mesh and static stages
woof hex physics-resources fetch             # physics tables
woof hex doctor                              # every check should pass
```

`GEOG` is any directory; the regional commands take it as `--geog GEOG`. The `woof` engine is a dependency of
`woof hex` and comes with it.

## The three statistics

| Statistic | What it times | Read from |
|---|---|---|
| `single-card` | warm mean of the `dycore-and-post-transport` plus `outer-physics` stage walls over steps 6 to N, times 3600/dt | `native-runtime-timings.json` |
| `regional` | wall time from the start of the first step of forecast hour 2 to the end of the last `publish-and-streams` stage, divided by (whole hours run - 1): hour 1 to the end, history writes included | `forecast/native-runtime-timings.json` |
| `global` | (rank-0 `forecast.integrate` mark at step HOURS x n minus the mark at step n) / (HOURS - 1), n = 3600/dt steps an hour: hours 2 to HOURS, history writes inside the span included | `forecast/timeline.jsonl` |

```sh
woof hex bench report RUN_DIR [--statistic single-card|regional|global] [--dt SECONDS] [--hours H] [--json]
```

Without `--statistic` the report takes `single-card` for a one-card run and otherwise the run's kind
(`global-plan.json` or `regional-plan.json` in the work directory). It prints the inputs it read: the file, the
step range, dt, cards, mesh cells, levels, suite and the package versions the run recorded. `--json` prints the
same as one JSON object. It refuses by name when a run lacks what the statistic needs: too few steps, no second
forecast hour, no history publish, no timings or timeline file, or no recorded time step (give `--dt`).

## Single-card rows

One card per row. Inputs come from the doors' own CPU stages; the forecast is then run with
`woof hex forecast ... --out RUN` and reported with
`woof hex bench report RUN --statistic single-card --dt DT`.

**Global exact rows** (cycle 2024-05-21T00 is an example; any public GFS cycle works). Prepare once per mesh:

```sh
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 24 --history-every-minutes 360 \
  --skip forecast --skip products --skip export --skip score --work-dir PREP60
```

This fetches the MPAS x1.163842 mesh archive, builds the static file and the initial state from the public GFS
0.25 degree analysis. The mesh and static land in `~/.cache/gpuwm-hex/global/meshes/x1.163842/`; the init is
`PREP60/init/init.nc`. Then:

```sh
M=~/.cache/gpuwm-hex/global/meshes/x1.163842
woof hex forecast --grid $M/x1.163842.grid.nc --static $M/x1.163842.native.static.nc --init PREP60/init/init.nc \
  --physics-suite convection_permitting --physics-mode exact --numerics fast \
  --hours 12 --dt 360 --history-every-minutes 360 --no-products --no-store --out RUN
woof hex bench report RUN --statistic single-card --dt 360
```

The 120 km row uses `--row global-120km`, mesh x1.40962, `--hours 24 --dt 600`; the 30 km row uses
`--row global-30km`, mesh x1.655362, `--hours 6 --dt 180`. The fast-mode rows add `GPUWM_FWD_SPEED=1` in the
environment of the forecast command. The strict row replaces `--numerics fast` with `--numerics strict`.

**Regional 3 km hrrrv5, 480 km disk** (120,315 cells, 59 levels):

```sh
woof hex regional --point 36.0,-97.5 --fine-dx-m 3000 --radius-km 480 --background-km 12 --source gfs \
  --cycle 2026-10-31T12 --hours 2 --history-every-minutes 60 --geog GEOG --work-dir PREP480 \
  --forecast-arg=--physics-suite=hrrrv5 --skip forecast --skip products --skip analysis
woof hex forecast --grid PREP480/.../*-cull.grid.nc --static PREP480/.../*rrfs-static.nc --init PREP480/.../init.nc \
  --lbc-dir PREP480/.../ --physics-suite hrrrv5 --numerics fast --hours 2 --dt 20 --history-every-minutes 60 \
  --no-products --no-store --out RUN
woof hex bench report RUN --statistic single-card --dt 20
```

The prepare step fetches the public GFS 0.25 degree files for hours 0 to 2 and builds the mesh, static file,
init and boundaries in `PREP480`; the forecast takes the culled grid (`*-cull.grid.nc`), the RRFS static
(`*rrfs-static.nc`), `init.nc` and the directory of `lbc.*.nc` files from it.

Measured on one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) with gpuwm 3.0.12, from 0.7.6
release-candidate builds (commit named per row), seconds per forecast hour by `single-card`:

| Row | s/fh | Build |
|---|---:|---|
| 120 km x1.40962, convection_permitting exact, fast numerics, 24 h | 1.117 | 3f509314 |
| same, strict numerics | 4.266 | 5027af2f |
| 60 km x1.163842 exact, fast numerics, 12 h | 6.140 | 3f509314 |
| same, `GPUWM_FWD_SPEED=1` | 4.842 | 3f509314 |
| 30 km x1.655362 exact, 6 h | 42.164 | 5027af2f |
| 3 km hrrrv5 480 km disk, default, 2 h | 45.133 to 46.438 (three runs) | 049740cc |
| same, `GPUWM_FWD_SPEED=1` | 31.607 | 3f509314 |

## Regional 3 km hrrrv5 on several cards: the 1100 km disk

558,999 cells, 59 levels, dt 18 s chosen by the door. Prepare once, then run the forecast stage on N cards:

```sh
woof hex regional --point 36.0,-97.5 --radius-km 1100 --fine-dx-m 3000 --background-km 12 --source gfs \
  --cycle 2026-10-31T12 --hours 2 --history-every-minutes 60 --geog GEOG --work-dir R \
  --forecast-arg=--physics-suite=hrrrv5 --skip forecast --skip products --skip analysis
woof hex regional --point 36.0,-97.5 --radius-km 1100 --fine-dx-m 3000 --background-km 12 --source gfs \
  --cycle 2026-10-31T12 --hours 2 --history-every-minutes 60 --geog GEOG --work-dir R \
  --forecast-arg=--physics-suite=hrrrv5 --stage forecast --no-products --samehost-devices 0,1
woof hex bench report R --statistic regional
```

`--samehost-devices` lists the cards (`0,1` for two, `0,1,2,3` for four); a one-card row leaves it out. Fast-mode rows set
`GPUWM_FWD_SPEED=1` for the forecast stage. The prepare step fetches the public GFS 0.25 degree files for the
cycle and builds the mesh, static, init and boundaries in `R`.

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition cards (96 GB) with gpuwm 3.0.12, from 0.7.6
release-candidate builds, seconds per forecast hour by `regional` (hour 1 to 2, history write included):

| Cards | Mode | s/fh | Build |
|---:|---|---:|---|
| 1 | default | 249.3 | f52e38d0 |
| 2 | default | 125.83 | f52e38d0 |
| 4 | default | 67.93 | f52e38d0 |
| 2 | `GPUWM_FWD_SPEED=1` | 94.0 | 3f509314 |
| 4 | `GPUWM_FWD_SPEED=1` | 52.73 | 3f509314 |
| 8 | default and fast | measured in the benchmark campaign | |

## Regional 3 km hrrrv5, the door's CONUS box, 8 cards

2,295,995 cells, 59 levels, dt 18 s. The same two commands as the 1100 km disk with the mesh option
`--shape conus-box.json` in place of `--point 36.0,-97.5 --radius-km 1100`, where `conus-box.json` holds
`{"kind": "lat_lon_box", "lat_deg": [22, 50], "lon_deg": [-125, -67]}`, and `--samehost-devices 0,1,2,3,4,5,6,7`.
Report with `woof hex bench report R --statistic regional`. Measured in the benchmark campaign on 0.7.6; no
number yet.

## Regional 3 km hrrrv5 on the public conus3km mesh, 8 cards

The conus3km mesh is the public 3 km limited-area mesh of source profile `rrfs-v2`: 2,341,818 cells, 59 levels,
dt 20 s, boundary zone of 7 cells. It is the forecast door's registered mesh row `conus3km`. Two commands, in
order.

1. Fetch and prepare (CPU; the cycle is `YYYYMMDDHH` at 00, 06, 12 or 18 UTC):

   ```sh
   python -m woof.hex.preset_prepare --source-profile rrfs-v2 --physics-suite hrrrv5 --mesh conus3km \
     --cycle 2026103112 --hours 3 --out PREP
   ```

   It downloads four mesh files from
   `https://noaa-gsl-experimental-pds.s3.amazonaws.com/fix_rrfs2/v2.1.4-3.4/main/`, each checked against the byte
   count and S3 ETag its source profile records (21,026,041,076 bytes together):

   | Saved as | Key | Bytes |
   |---|---|---:|
   | `PREP/grid.nc` | `meshes/conus3km.20251017/conus3km.grid.nc` | 2,587,577,704 |
   | `PREP/static.nc` | `meshes/conus3km.20251017/conus3km.static.nc` | 4,086,429,764 |
   | `PREP/conus3km.ugwp_oro_data.nc` | `meshes/conus3km.20251017/conus3km.ugwp_oro_data.nc` | 187,358,952 |
   | `PREP/invariant_L60_GFS.nc` | `meshes/conus3km.20260319/conus3km.invariant.nc_L60_GFS` | 14,164,674,656 |

   It then fetches the public GFS 0.25 degree full files for each boundary time, builds the intermediates, runs
   `woof hex init` (vertical grid from the invariant file) and `woof hex lbc`, and writes `PREP/init.nc`,
   `PREP/lbc/` and `PREP/prepared.json`. The step has no dry-run option; it refuses a cycle that is not at six
   hours and an `--hours` that is not a positive multiple of 3, and it refuses to write into a directory that
   already holds `prepared.json`.

   Boundaries are 3-hourly: the preparation source (`gfs-public-quarter-degree`) records `interval_hours` 3 and
   the step has no interval option, so hourly boundaries are not reachable from the 0.7.6 wheel.

2. Forecast on 8 cards:

   ```sh
   woof hex forecast --mesh conus3km --grid PREP/grid.nc --static PREP/static.nc --init PREP/init.nc \
     --lbc-dir PREP/lbc --invariant PREP/invariant_L60_GFS.nc --physics-suite hrrrv5 --dt 20 --hours 2 \
     --history-every-minutes 60 --devices 0,1,2,3,4,5,6,7 --no-products --no-store --out RUN
   woof hex bench report RUN --statistic regional
   ```

   `--invariant` is needed: the mesh row looks for `conus3km.invariant.nc_L60_GFS` beside the grid, and the
   prepare step saves the file as `invariant_L60_GFS.nc`. `--mesh conus3km` pins the grid and static files by
   byte count and SHA-256.

Cards and memory: the row runs on 8 NVIDIA RTX PRO 6000 Blackwell Server Edition cards (96 GB each) on one host.
The forecast door's admission check states the free memory each card needs before the run starts. Host memory
and the seconds per forecast hour of this row on 0.7.6 are measured in the benchmark campaign; no number yet.

## gfs_v17 global on 8 cards

```sh
for stage in mesh static init; do
  woof hex global --row global-60km --source gfs --cycle 2024-05-21T00 --forecast-arg=--physics-suite=gfs_v17 \
    --work-dir W --hours 4 --history-every-minutes 60 --geog GEOG --stage $stage
done
woof hex global --row global-60km --cycle 2024-05-21T00 --forecast-arg=--physics-suite=gfs_v17 --work-dir W \
  --hours 4 --history-every-minutes 60 --devices 0,1,2,3,4,5,6,7 --stage forecast
woof hex bench report W --statistic global
```

The 30 km row uses `--row global-30km`; the 127-level rows add `--vertical-spec gfs-v17-l127`. The static and
init stages fetch the MPAS mesh archive and the public GFS 0.25 degree analysis for the cycle. Fast-mode rows set
`GPUWM_FWD_SPEED=1` for the forecast stage. The rows at 60, 30 and 24 km, 55 and 127 levels, default and fast,
are measured in the benchmark campaign on 0.7.6; no number yet.

## Forecast skill: the hillclimb benchmark

The rows above time forecasts. The forecast-skill benchmark (`woof hex hillclimb bench`, experimental) scores a
recipe on a frozen set of 30 global gfs_v17 60 km cases with one versioned scorer, and writes a receipt that
`woof hex hillclimb verify` re-runs: [hillclimb-bench.md](hillclimb-bench.md).

## Repository tools

`tools/bench/run_row.py` and `tools/bench/render_benchmarks.py` ship in the source distribution. They are
repository tools: `run_row.py` needs clean git checkouts of both source trees, a card-pool runner and a staged
geography directory, and it times a different case and statistic from the rows above. The
[benchmark ledger](benchmark-ledger.md) says how to use them.
