# WOOF-RDA (recast-woof-rda)

Rapid data assimilation on GPUs for Recast WOOF: Level II weather radar and surface station reports
brought into a WOOF-HEX-A forecast by 4D-Var, then a forecast with maps.

**Experimental, and off by default.** `recast-woof` installed alone has no `woof rda` door, and its
help and every other door are the same with or without this distribution. Installing it adds the
door and nothing else; nothing runs until `woof rda` is called.

See [Regional gradient checks and their limits](ADJOINT.md) for the measured scope of each derivative.

## Install

```bash
pip install "recast-woof[rda,gpu]"        # or: pip install "recast-woof-rda[gpu]==1.2.8"
woof rda --help                            # the same program as: woof-rda --help
woof rda doctor --engine fast --gpu 0
```

It runs on WOOF's own hex engine (`woof.hex`, inside `recast-woof` at the same version) and draws its
maps with WOOF's Rust renderer (`rw_mpas_convert`, `rw_wrfbatch`), found on WOOF's own program ladder
and fetched on first use where the release offers that (`woof fetch-bridges` stages them ahead of time).

## Engines

| Engine | Analysis | Forecast | Card |
|---|---|---|---|
| `fast` | Incremental 4D-Var with a simplified inner model (semi-Lagrangian dynamics with acoustic filtering, a TEMPO reflectivity operator), Level II reflectivity and radial velocity, then a surface-station step | WOOF-HEX-A `hrrrv5`, +2 h, maps every 15 min | one card with 28.6 GiB free (32 GB class) |
| `4dvar` | 4D-Var through WOOF-HEX-A's compiled adjoint of the MPAS-A dynamical core and a TEMPO microphysics twin; the inner loop's boundary layer, land and radiation are simplified linearised stand-ins, not adjoints of the `hrrrv5` schemes | WOOF-HEX-A `hrrrv5`, +3 h | one card sized from the mesh receipt; the tape goes to host memory beyond `--max-vram-gib` (measured: one 32 GB RTX 50-series card at 125,667 cells x 59 levels, card peak 29.2 GiB at `--max-vram-gib 28.2`, 98 GiB of host memory) |
| `global_4dvar` | Multi-rank global 4D-Var for the `gfs_v17` suite (Python modules, a plan command and the driver module `native_15km_8gpu_4dvar`, two or more ranks on any global mesh; no `woof rda` run command) | | measured in 1.2.7: the 60 km globe as two ranks on one 96 GB card, the 15 km globe as eight ranks on eight 96 GB cards at the default budget of 60 GiB a rank |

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
| `cycles/<cycle>/public/forecast/fNNN/{refl10cm_max,t2m,w10m}.png` | maps at +0, 15, 30, 60, 120 min, drawn by WOOF's Rust renderer |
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

## Exit codes

`run`, `doctor` and `verify-receipt` end a refusal with one line, `REFUSED (rc=N): ...`, and no traceback.

| Code | Meaning |
|---|---|
| 0 | done |
| 3 | refused input: bad arguments, a box outside the contiguous United States or with no radar in reach, a time mismatch, a changed built-in recipe, a hex engine without the kernels the engine needs, a cycle already running in the same place |
| 4 | missing input: mesh receipt, start or boundary files, observations, WOOF's Rust programs |
| 5 | not enough free card memory |

## Limits

- The contiguous United States only (the radar network and the HRRR and RRFS starts).
- `fast` starts from HRRR only; `--background rrfs` is refused for it.
- From an install, `build-obs` gathers Level II radar and surface stations, and both engines analyse both
  from its folder. The `4dvar` recipes can also read dense surface, VAD, GOES water vapour and GLM files
  (`--aux-obs-dir`); no command here builds those yet.
- The `4dvar` engine has run from the published 1.2.4 wheel on 96 GB cards, on one card and with the analysis
  split over eight, and from the 1.2.7 wheels on one card and split over one and two. Its gradient repeats
  bit for bit from run to run, except with `WOOF_ZERO_ATOMIC_GATHER=0` (not the default). On smaller cards it
  stops at its memory check (exit 5).
- `build-obs` holds back a fixed 20% of the surface stations, chosen by a hash of the station id, to
  check the analysis against; the stations held back in this release differ from those of earlier
  unreleased runs.
- Built-in recipes are SHA-256 locked (`woof_rda/configs/CONFIG_SHA256SUMS.json`); `--config PATH` takes
  a recipe of your own.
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
  on each 96 GB card. Its plan command writes a plan and exits 3.
- The global driver ran from the 1.2.8 wheels on the 60 km globe as two ranks on one 96 GB card, with the 1.2.8
  observations (the GDAS aircraft dumps in: 49,704 aircraft values against 522), at the default budget (46.5 GiB a
  rank): nine iterations lowered the cost from 71,891.7 to 59,003.8 (-17.93 %) in 552 and 542 s, the same analysis
  in both runs; with the 1.2.7 observations, 44 GiB and the wind check off it gave 1.2.7's analysis word for word.
  The 15 km globe at the default (60 GiB) with the same observations ran nine iterations, -14.32 %, card peaks 63.4
  to 64.7 GiB, 701.3 GiB of host memory (CHANGELOG 1.2.8).
- The tape that leaves the card goes to pinned host memory; both engines stop by name
  (`InsufficientHostMemoryError`) before the host, or the process's memory cgroup, would have less than 4 GiB
  left. `WOOF_RDA_TAPE_SPILL_DIR=DIR`, or the global driver's `--tape-spill-dir DIR`, puts it in files under DIR
  instead: the same gradient, slower (one adjoint of the 120 km globe at a 2.5 GiB budget: 46 s from disk, 8 s
  from host memory). The 60 km globe's two ranks on one 32 GB card at 13 GiB a rank took about 75 GiB of host
  memory without it.
- The global ingest (`python -m woof_rda.engines.global_4dvar.obs_ingest --raw-dir DIR`) reads the GDAS prepBUFR
  and, for aircraft, the GDAS aircraft dumps in DIR: the public non-restricted prepBUFR (NCAR ds337.0) carries no
  ACARS; NCAR ds351.0 (`gdasupaobs.YYYYMMDD.tar.gz`, its `gdas.aircar` and `gdas.aircft` files) does. Its data
  are CC BY 4.0: cite https://doi.org/10.5065/39C5-Z211 where they are used (the manifest names it per file).
- The global driver leaves out of its cost an upper-air wind more than 25 m/s from the background
  (`--upper-wind-gross-ms`, 0 turns it off).
- `woof rda sharp-acars` (opt-in) writes aircraft ascent and descent soundings from the OU SHARP archive into an
  aux folder for the 4dvar engine; the site states no terms, so it is for research and verification on cases older
  than 48 hours, and it refuses newer windows.
- No forecast skill is claimed for this release.

## Tests

```bash
pip install "recast-woof-rda[gpu,dev]==1.2.8"
CUDA_VISIBLE_DEVICES= python -m pytest recast-woof-rda/tests          # CPU
WOOF_RDA_TEST_INIT_NC=/path/to/regional/init.nc python -m pytest recast-woof-rda/tests
```

## Provenance and licence

Apache-2.0 (`LICENSE`, `NOTICE`). Where each file comes from: `PROVENANCE.md`. Dependencies and data:
`THIRD-PARTY-LICENSES.md`.
