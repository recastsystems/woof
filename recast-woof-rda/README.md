# WOOF-RDA (recast-woof-rda)

Rapid data assimilation on GPUs for Recast WOOF: Level II weather radar and surface station reports
brought into a WOOF-HEX-A forecast by 4D-Var, then a forecast with maps.

**Experimental, and off by default.** `recast-woof` installed alone has no `woof rda` door, and its
help and every other door are the same with or without this distribution. Installing it adds the
door and nothing else; nothing runs until `woof rda` is called.

See [Regional gradient checks and their limits](ADJOINT.md) for the measured scope of each derivative.

## Install

```bash
pip install "recast-woof[rda,gpu]"        # or: pip install "recast-woof-rda[gpu]==1.2.6"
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
| `global_4dvar` | Multi-rank global 4D-Var for the `gfs_v17` suite (Python modules, a plan command and the driver module `native_15km_8gpu_4dvar`, two or more ranks on any global mesh; no `woof rda` run command) | | measured in 1.2.6: the 60 km globe as two ranks on one 96 GB card; the 15 km shape is sized for 8 cards of the 96 GB class |

No analysis reads MRMS; every cycle receipt lists the files it opened.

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
- From an install, `build-obs` gathers Level II radar and surface stations. The `4dvar` recipes can also
  read dense surface, VAD, GOES water vapour and GLM files (`--aux-obs-dir`); no command here builds
  those yet.
- The `4dvar` engine has run from the published 1.2.4 wheel on 96 GB cards, on one card and with the analysis
  split over eight. On smaller cards it stops at its memory check (exit 5).
- `build-obs` holds back a fixed 20% of the surface stations, chosen by a hash of the station id, to
  check the analysis against; the stations held back in this release differ from those of earlier
  unreleased runs.
- Built-in recipes are SHA-256 locked (`woof_rda/configs/CONFIG_SHA256SUMS.json`); `--config PATH` takes
  a recipe of your own.
- The global_4dvar driver ran from the 1.2.6 wheels on the 60 km globe (163,842 cells, 59 levels; the GFS
  analysis of 31 Mar 2023 12Z, GDAS observations of 12:00 to 13:00Z) as two ranks on one 96 GB card: a
  60-minute window, nine iterations, the cost down 18 % in 246 s; ADJOINT.md gives its gradient check. Its
  15 km shape on 8 cards is not measured in this release. Its plan command writes a plan and exits 3.
- No forecast skill is claimed for this release.

## Tests

```bash
pip install "recast-woof-rda[gpu,dev]==1.2.6"
CUDA_VISIBLE_DEVICES= python -m pytest recast-woof-rda/tests          # CPU
WOOF_RDA_TEST_INIT_NC=/path/to/regional/init.nc python -m pytest recast-woof-rda/tests
```

## Provenance and licence

Apache-2.0 (`LICENSE`, `NOTICE`). Where each file comes from: `PROVENANCE.md`. Dependencies and data:
`THIRD-PARTY-LICENSES.md`.
