# The hillclimb benchmark: gfs_v17 at 60 km, scored the same way every time (experimental)

`woof hex hillclimb bench` and `woof hex hillclimb verify` are a forecast benchmark that anyone can re-run: a frozen
set of global cases, one versioned scorer, and a receipt for every posted score that `verify` re-runs. They are
opt-in and change no forecast: a plain `woof hex global` or `woof hex forecast` is byte-identical with them
installed or not. The recipe format and the climbing loop are `woof hex hillclimb propose|run|score|grad`; edited
starts are `woof hex hillclimb edit`.

## The case set (`woof/hex/data/hillclimb/cases.v1.json`)

- 30 global cycles from 4 December 2024 to 25 November 2025, two or three a month, 00 and 12 UTC alternating: every
  season, the northern and southern storm seasons (Chido, Alfred, Garance, Erin, Ragasa, Melissa among them).
- Each case: the public GFS 0.25 degree analysis of the cycle as the start, a 120 h forecast on the MPAS x1.163842
  mesh (163,842 cells, 60 km), 55 levels, the `gfs_v17` suite (the global door's plain default), history every 12 h.
- `dev`: 20 cases; their scores are public. `test`: 10 cases, named in the table, scored only by
  `hillclimb bench submit` (once per recipe). The test set also holds 5 scored cycles of a 10-day block of 12-hourly
  cycles (10 to 19 February 2025) for start modes that cycle.

## What is scored against (all open data, every input hashed)

| Truth | Source | Used for |
|---|---|---|
| GFS analysis | NOAA GFS 0.5 degree files on AWS (`noaa-gfs-bdp-pds`), the messages cut from their `.idx` byte ranges, decoded by the Rust bridges `grib2_inventory`/`grib2_dump` | z500, t850, t500, mslp, 850 and 250 hPa winds, 2 m T; masks |
| ERA5 | Google's keyless ARCO copy (`gcp-public-data-arco-era5/raw`), hourly 0.25 degree day files | z500, t850, mslp (second truth column) |
| Climatology | WeatherBench 2 ERA5 1990-2019, 6-hourly, 1.5 degree (`weatherbench2/datasets/era5-hourly-climatology`) | anomaly correlation |
| Observations | GDAS prepBUFR from NCAR GDEX ds337.0 and the GDAS aircraft dumps of NCAR ds351.0 (ACARS, AMDAR, AIREP; CC BY 4.0, doi:10.5065/39C5-Z211), decoded by WOOF-RDA 1.2.8's global ingest, quality marks 0-3 | radiosonde, aircraft and surface RMSE, on the 25 % withheld stations of WOOF-RDA's station-disjoint split only, after a gross check against the GFS analysis |
| Rain | GPCP 1DD v1.3 daily (NOAA CDR on AWS) | daily rain ETS at 1, 5 and 20 mm |

The non-restricted prepBUFR alone carries no ACARS reports (about 600 aircraft observations in a two-hour window);
with the ds351.0 dumps a window holds about 27,000. An observation is left out where it departs from the GFS
analysis at its valid time by more than 10 K or 25 m/s (surface: 15 K, 20 m/s): some airline AIREPs south of the
equator report their wind direction mirrored (180 - d), with vector errors near 80 m/s; the check removes such
reports for every row alike. Public scores cite the ds351.0 DOI.

IMERG is not used: it needs a NASA Earthdata login, so it is not open in the sense this benchmark needs (anyone,
no account). GPCP is the open observation-based daily rain.

`woof hex hillclimb bench fetch` builds, per case, the frozen start (the global door's own mesh, static and init
stages), the truth pack and NOAA's own GFS forecast reduced as a reference row; it writes `manifest.json` with every
input's URL, byte ranges and sha256 and every pack's content sha256. The frozen manifest ships as
`woof/hex/data/hillclimb/manifest.v1.json`: a source that changes under the benchmark is refused by name.

## The scorer (`woof/hex/data/hillclimb/scorer.v1.json`, `hex-hillclimb-scorer/1`)

- A hex forecast is remapped from the mesh by the Rust converter (`woof hex export`) onto a 0.5 degree grid
  (fields, observation operator) and a 1 degree grid (rain, conservatively). Every source is brought to one stack (T,
  winds and height on 21 pressure levels, the surface fields); the scored fields are its 1.5 degree points.
- Headline: the composite = sum of weight x skill over eight terms: z500 ACC at day 3 and day 5 (mean of 20-90 N and
  20-90 S, 0.15 each), MSLP and t850 RMSE over all leads (0.10 each), withheld radiosonde T and wind RMSE (0.15),
  aircraft (0.10), surface 2 m T and 10 m wind (0.15), daily rain ETS (0.10). Skill is measured against frozen
  reference values (NOAA's operational GFS forecasts of the dev cases, by this scorer): 0 = as good as the
  reference, 1 = perfect, negative = worse.
- Breakdown: every lead (12 to 120 h), region (20-90 N, 20-90 S, tropics, globe), variable and truth, RMSE and bias
  separately, ACC for z500, t850 and mslp; per family and region for the observations; ETS and frequency bias per
  threshold and day for rain. Each with a 90 % range from 2,000 bootstrap draws of whole cases (fixed seed).
- Masks: t850 where the case's start analysis has surface pressure below 850 hPa, mslp over ground above 1000 m,
  rain poleward of 60 degrees. Surface temperature is compared after a 6.5 K/km height correction and only where the
  model ground is within 300 m of the station.

The scorer's arithmetic on the gridded arrays is numpy on the CPU, off any forecast path.

## Receipts and verify

Every `bench run`, `bench score` and `bench submit` writes `receipt.json` (`gpuwm-hex.hillclimb.receipt/1`): the
recipe and its id, the case ids and the case table's sha256, the input manifest's sha256, the package versions and
the sha256 of the installed `woof.hex` and `woof` trees, the card class, per case the sha256 of every history file,
of the start and of the reduced pack, the scores and the scorer version, the rule checks, and `receipt_sha256`
(the sha256 of the receipt's canonical JSON without that key).

NetCDF files are also hashed by content (dimensions, variables, attributes): MPAS writes a fresh random `file_id`
into every file and the init records the writing binary's install path (`gpuwm_provenance`), so the same start built
twice, or on two machines, differs in those attributes alone; the content digest leaves them out. Forecast history
files carry neither, and are compared byte for byte.

A reduced pack records the truth pack it was made against; the scorer refuses a mismatch by name, and
`woof hex hillclimb bench reduce DIR` reduces kept history again. `bench run` resumes: a case already finished in
its folder by the same recipe, with an intact reduced pack, is taken instead of run again.

`woof hex hillclimb verify RECEIPT [--cases ID,..] [--reuse-run DIR]` re-runs the receipt's cases (or takes a
`bench run` folder of the same recipe made on the verifying machine) and checks: on the same card class
with the same package trees, every output file byte-identical; on another card class, the composite (the thing
ranked) within the measured cross-card limit: the receipt's composite (over the verified cases when they are a
subset: the mean of their composites) and each case's composite. A single term beyond its own limit is reported in
`warnings` with its size (`times_limit`) and does not fail the verify: single terms of single cases have a heavy
tail across card classes (z500 ACC day 3 on c-2025022400 moved 1.14x its v1 limit while that case's composite moved
0.0013 against 0.023). The limits are the newest `woof/hex/data/hillclimb/tolerance.vN.json`, written by
`woof hex hillclimb bench tolerance RECEIPT [RECEIPT ...]` from receipts of one recipe on exactly two card classes;
its `leave_one_out` rows say, per case, which limits measured on the other cases would not have covered it. The
report names the tolerance file and its sha256. v1 was measured on 3 dev cases (RTX 5090 against L40S), v2 on 6.
It exits 0 when every check passes and 1 otherwise; its report is `verify-report.json`.

## Recipe rules (before any card is taken)

A recipe is refused, by name, when it sets an option that is not in the engine's option table (the hillclimb
catalogue), feeds data into the run or relaxes toward data (FDDA, IAU, increments, re-centring, surface update
series, boundary or restart files), names a file or URL, puts a state edit on the model track, edits the state after
the start, or starts from a source without an open archive back to the case set (the frozen set carries `gfs`,
`ifs` and `ifs-gfs-top`).

## Running it

```sh
export GPUWM_HEX_HILLCLIMB_RDA_PYTHON=/path/to/python-with-woof-rda-and-eccodes
woof hex hillclimb bench fetch --cases dev            # starts, truth, GFS reference; hashed
woof hex hillclimb bench run default --cases dev --out RUN
woof hex hillclimb verify RUN/receipt.json --cases c-2025010600
```

Forecasts, gradients, training and the start correction run on the visible card (`CUDA_VISIBLE_DEVICES`). On a
machine with a card queue, name its runner in `WOOF_HEX_POOL_RUN`: a program, called as `RUNNER NAME --cards N
--vram-mib M --host-mib H --est S -- COMMAND`, or a command template with `{name}`, `{cards}`, `{vram}`, `{host}` and
`{est}`. It is the one setting for every hillclimb job (the older `WOOF_HEX_HILLCLIMB_POOL` is still read).
`GPUWM_HEX_HILLCLIMB_RDA_PYTHON` names the Python that has `recast-woof-rda` and `eccodes`; the observation truth and
the start correction (`start.correction`) both use it. The correction runs on one card with 28 GB and holds about 77 GB
of host memory at 60 km.

The 60 km gfs_v17 default needs one card with about 31.6 GB free (it held 28.3 GB
in 24 h runs); a smaller card is refused by the forecast door before the start.

## Learned recipes and repeatable case execution (experimental)

The ML track accepts registered weights by SHA-256. See
[the training example](hillclimb-agents.md#train-a-low-level-correction-experimental-opt-in).
Inspect a field with
hillclimb options --id ml.weights. Register the two files before running.
For a native fit, validation requires a declared dev case, a forward simulation
window and a frozen start matching the published digest. For a
[fast trajectory fit](hillclimb-agents.md#fast-120-km-ml-screen), the manifest must
match the pinned 2016 training cases, windows and cache hashes. The 2017
validation cases are excluded from fitting. Observation sources need a dataset,
hash and explicit UTC bounds.
An overlap with any scored window or its observation tolerance is refused.
Outside analyses, increments, untracked parent weights and raw rate files
lack this provenance. A manifest records the producer's declaration.
A hash detects changed bytes and cannot establish that a producer
reported every input. Keep the original training records for review.

The receipt records the manifest and weights digests, scale, physical caps
and first-step evidence. A missing application record fails the forecast.
Both bench run and bench submit accept --workers N for independent cases
on a homogeneous forecast pool. Each worker takes its own forecast lease.
The default is one. Starts that share a cycling history require one worker.
A submission holds a per-recipe lock and scores only the complete locked
selection. Never tune using submitted scores.

To check the complete launch and score path before committing to a final
recipe, run hillclimb bench submit RECIPE --preflight c-2025010600 --out NEW.
It runs a fresh dev forecast and produces an ordinary dev receipt. It never
reads a locked start, creates a submission marker or spends the final attempt.

### Resuming a run on another machine

Keep `packages.json` alongside `run.json` and each case's reduced pack and `case-run.json`.
The benchmark records the forecast build before it starts. Replaying every completed case
retains that build even on a different scorer. Extending a partial run requires the same
build. Use a fresh output directory if the engine changed. Imported packs without their
package record have unknown provenance and cannot enter the matched trial library.
