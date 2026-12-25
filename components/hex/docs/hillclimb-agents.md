# Hill-climb: a guide for agents (experimental)

`woof hex hillclimb` is a benchmark you climb: change the `gfs_v17` 60 km global forecast (x1.163842, 55 levels,
360 s) through its options, run it on frozen dev cases, read the scorer's numbers, take gradients where the engine
has them, and submit one recipe to the held-out test set at the end. Nothing in it changes a forecast that does not
use it. The default is still the best scored recipe on the locked cases
([results](manual/hillclimb.md#results-so-far)).

## The loop

```sh
woof hex hillclimb options --allowed            # what you may change, with ranges, costs and gradients
woof hex hillclimb propose --out r.json         # the default first, then gradient steps and single moves
woof hex hillclimb validate r.json              # exit 3 lists every refusal
woof hex hillclimb run r.json --cases dev       # 20 five-day forecasts, about 10 minutes of card each, scored
woof hex hillclimb score                        # every scored recipe, the paired gain over the incumbent
woof hex hillclimb grad --case c-YYYYMMDDHH     # the multipliers' gradient of a scorer bias, and the step it proposes
woof hex hillclimb status                       # card time spent, incumbent, stop rule
woof hex hillclimb bench submit best.json --out final  # once, at the end: the test split
```

The same words are agent tools: `woof hex hillclimb tools --json` prints the manifest, and `woof hex hillclimb
mcp` serves it over stdio (MCP `initialize`, `tools/list`, `tools/call`). From Python:
`from woof.hex.hillclimb.climb import Climb; c = Climb("hillclimb"); c.run(c.propose(), "dev")`.

## A recipe

```json
{"schema": "gpuwm-hex-hillclimb-recipe/1", "bench": "hex-gfs_v17-60km",
 "options": {"mult.theta": 0.98, "forecast.dt": 300, "dyn.config_smdiv": 0.15},
 "start": null, "note": "why you tried it"}
```

Only options that differ from the default count; a recipe is canonicalised (defaults dropped, numbers written as
their option's type, sorted keys) and its `recipe_id` is the first 16 hex digits of its SHA-256, so the same recipe
always has the same id. `note` is not hashed. `start` (the start track) takes `source` (an init-source row with a
gfs_v17 global start), `cycling`, `recentre_every_h`, `correction` and `edits` (the objects of `hillclimb edit`).
Use `null` for the ordinary start. A registered correction selects the ML track.
For a worked example see [training a correction](#train-a-low-level-correction-experimental-opt-in).

Option ids:

| Family | What it is | Generated from |
|---|---|---|
| `forecast.<dest>` | a forecast-door flag | the forecast door's parser |
| `global.<dest>` | a global-door flag (all runner-owned on this bench) | the global door's parser |
| `dyn.config_*` | an MPAS-A dynamics option set with `--dynamics` | `woof.hex.config_v841` |
| `env.GPUWM_*` | an environment switch the engine reads | the GPUWM_* words in hexcore and woof's GFS modules |
| `mult.<field>` | a multiplier on one tendency the gfs_v17 physics hands the dynamics | `woof.hex.ad.gfs_v17_door.PARAMS` |
| `ml.*` | registered weights, architecture, rate caps, duration and bridge settings | `woof.hex.hillclimb.ml` |
| `suite.gfs_v17.*`, `param.*`, `arwen.*`, other doors | listed so you can see them; not settable here | the suite table, `woof.hex.ad.params`, woof's namelist contract, every door |

Each row says its type, default, allowed values or range, class (physics, dynamics, numerics, io, data-in,
ml, control), cost (measured, with its source, or labelled estimated), conflicts and gradient. The catalogue is
regenerated from the engine (`PYTHONPATH=src python tools/build_hillclimb_options.py`); a test fails while it lacks
an option the engine has. An option the bench has not reviewed is listed with `allowed: false` and the reason.

## What is legal

- The benchmark refuses nudging, outside analyses, untracked rates and arbitrary input paths.
  An ERA5 analysis can include observations made after the forecast starts, so it cannot
  initialize a scored forecast. The ML track accepts a registered weight hash after
  checking the training sources and dates. See [the provenance rules](hillclimb-bench.md#learned-recipes-and-repeatable-case-execution-experimental).
- The suite (`gfs_v17`), its scheme selection and its 55 levels are fixed.
- Runner-owned options (paths, cards, output, the case's cycle and length) are set by the bench.
- Stochastic physics is allowed and seeded.

## Gradients

Use `hillclimb options --allowed --gradient` to see which controls have derivatives.
The physical multipliers use `grad`. The column weights, scale and caps use the short
training window. The bridge can also differentiate a mapped state blend. Each derivative
has its own objective. Measure changes in the full composite with paired forecasts.

`grad` runs `woof hex param-grad --suite gfs_v17` on
the case's start and reads dJ/d(alpha) for the 13 multipliers, J the mean of theta, qv or surface pressure over the
scorer component's region and levels at the end of a short window, at alpha = 1. The squared bias b^2 of that
component has gradient 2 b dJ_lead/d(alpha); the window is shorter than the component's lead, so dJ_lead/d(alpha) is
estimated as dJ/d(alpha) times lead / window, and the log says so. The step it proposes is the Gauss-Newton step that
removes the bias under that estimate, capped at 0.05 per multiplier. Treat it as a direction: run it, and keep it only
if the scorer says it helps. `grad` takes the gradient on the finest mesh where such a window was run on a card like this
one, 120 km so far ([the table](hillclimb-investigate.md#where-the-gradient-is-taken)), from the same cycle, and labels it a coarse-mesh direction. Only the multipliers that param-grad's own
check offers are used; the rest are listed as not offered, with the reason.

The multipliers run forward through `WOOF_HEX_TENDENCY_MULTIPLIERS` (for example `theta=0.98,qv=1.01`), which the
runner writes: a scale on the phase-one tendencies (radiation, surface, boundary layer, drag, convection) before the
dynamics couples them. Unset, the forecast is unchanged.

## Not overfitting the dev set

- The dev scores are public and you will see them many times; the test split is scored once per recipe, by
  `hillclimb bench submit`, and `run` and `score` refuse test cases.
- A gain counts only when the paired bootstrap over cases (`score`, `delta.ci90`) is above zero. With few cases that
  range is wide: prefer moves with a physical reason (a bias the gradient explains) over ones that only win on dev.
- Keep the number of options you change small. Many small wins each inside the noise add up to a recipe fitted to the
  dev cases.
- The stop rule ends the climb after `patience` (default 3) scored recipes in a row that do not beat the incumbent
  beyond its bootstrap range, or when the card-hours given with `--budget` are spent (no limit unless one is given). `status` says which.

## The final submission

Choose one recipe, usually the incumbent, and run `woof hex hillclimb bench submit RECIPE --out final`. It runs and scores the
test split once for that `recipe_id` and writes a receipt marked final, which `woof hex hillclimb verify RECEIPT`
can rerun: the receipt holds the canonical recipe, the packages, the card, every output file's SHA-256 and the scores.

## Files of a climb

`hillclimb/climb.json` (stop rule, and the budget when one was given), `hillclimb/log.jsonl` (every proposal, run, score, gradient and refusal,
appended only), `hillclimb/recipes/`, `hillclimb/receipts/`, `hillclimb/grads/`. Forecast output is deleted once its
receipt holds each file's SHA-256, unless `run --keep-output`.

## Explain a move without a card (experimental)

    woof hex hillclimb compare BASE/receipt.json TRIAL/receipt.json
    woof hex hillclimb compare BASE TRIAL --var t850 --region nh --lead-h 72 --metric bias

BASE and TRIAL can also be bench run folders. MCP tool `compare` takes base, trial
and an optional select object with the same filters. It checks the seals, dev case lists,
frozen inputs and scorer. Inspect warnings about different engines and cards before
attributing a change to an option. A seal checks integrity, it does not certify who ran a forecast.

Positive composite deltas favor the trial. The eight contributions add to that delta
within receipt rounding. Use --components for all matched regional, lead, observation
and rain rows. These are signed trial minus base differences in the field's own units.
Regions overlap and RMSE and ETS are nonlinear, so these rows cannot be added.

The 90% paired bootstrap here estimates the **mean of individual case changes**.
Its range is widened by Student's t for the number of cases (x 1.08 with 20, x 1.18 with 10, x 2.17 with 3), so that
it holds the true mean about nine times in ten with few cases too.
The scorer pools quantities before applying nonlinear functions, so its composite
delta can differ. The exact two-sided sign test drops ties and assumes independent
fair signs under the null. Two wins out of two give p = 0.5. Neither test accounts
for searching many recipes or for changing hardware.

## Reuse scored dev cases (experimental)

    woof hex hillclimb trials add RUN_A RUN_B --store library
    woof hex hillclimb trials list --store library
    woof hex hillclimb trials pair BASE_ID TRIAL_ID --store library
    woof hex hillclimb trials pair BASE_ID TRIAL_ID --store library --cases c-2025010600

The trials MCP tool takes action add, list or pair. Add scored **bench run**
directories while the reduced packs still exist. Use the same bench root as
the runs. The library checks the receipts, case, recipe, start and both pack
digests, then reconstructs and checks each case score. It keeps small per-case
statistics, recipe, source seal and forecast door time. Keep the original
receipts for verification. Repeated imports reuse the case. A conflicting
result for the same trial and case must go in another store.

Use a recipe id if unique, otherwise the full id from list. Trials are split
by engine trees and card class. No ranking is implied across different case
sets. Pair requires a matching set or an explicit common subset. It bootstraps
whole cases with the scorer's seed, rebuilding both composites on each draw.
The interval describes **the pooled score change**. It has the same widening for few cases. A single pair gives no
interval. This local analysis has no submission path and never changes a score.

## Check a cheap screen before using it (experimental)

    woof hex hillclimb screen BASE_ID ID1 ID2 --store library --leads 24 48 72 96 120
    woof hex hillclimb screen BASE_ID ID1 ID2 --store library --screen-cases c-2025010600 --leads 72 120

Use the screen MCP tool with base, candidates and optional screen_cases and
leads. The trial library supplies the matched dev cases. The screen replays
each prefix of those complete runs. Each grid RMSE uses all available leads,
observation MSEs use valid observation counts within each case, and rain uses
whole UTC days only. Rain is omitted if any case lacks a complete day.
Height ACC enters at hour 72 and again at hour 120. Weights and references
stay fixed. Compare changes at a given horizon, never the absolute levels
across horizons.

The output counts pairs ordered correctly, reversed or tied. Worst regret is
the five-day score lost by choosing the worst of any tied screen leaders.
The full score includes screen cases. With a proper subset, also check
against_other_cases, which excludes them. Results on reused dev cases can
overstate predictive value. The command never stops a run, predicts card
seconds, or submits a partial forecast as a benchmark score.

## Stage complete cases across cards (experimental)

    woof hex hillclimb batch default a.json b.json --cases c-2025010600,c-2025062412 --store library
    woof hex hillclimb batch default a.json b.json --cases dev --store library --wave 2 --workers 2 --max-new 8 --execute

Batch previews by default. The MCP tool batch uses the same fields, with
underscores in option names. Only execute=true launches jobs. Set the
benchmark pool template described in hillclimb-bench.md. Each child runs
bench run for one case and requests its own forecast lease. The CPU reduction
runs outside that lease. Use a homogeneous pool. On dedicated cards without
a pool, set --devices 0,1 and --workers 2. Each job has a separate process,
recipe file, run directory and log. The model track counts one forecast per
job. For a different start use bench run and import it with trials add.

Choose the order of cases before looking at results. Wave is the number of
cases across all active recipes per decision. Max-new bounds new recipe-case
jobs in this invocation, including failed jobs. It is not a time limit.
The baseline is shared. Canonical duplicates and completed library entries
are skipped. Repeat the command to extend a run. A failure stops later waves
and names its log. Check status for failed or limit. Use --like TRIAL_ID to
preview against a previous platform without running anything.

Stopping is off by default. For example, --stop-below 0 --min-pairs 4
drops a candidate before the next wave if the upper end of its paired
pooled 90% interval is below zero after at least four complete pairs.
This is an optional spending rule. Repeated looks and adaptive search
invalidate a fixed-sample significance interpretation. Previewed decisions
use only complete rows already in the library. Unknown future outcomes
are budgeted as continuing.

## Probe and combine moves (experimental)

    woof hex hillclimb moves bracket default --option mult.qv --step 0.05 --out probes
    woof hex hillclimb moves combine default vapour.json cloud.json --out probes
    woof hex hillclimb moves slope LOW_ID HIGH_ID --store library
    woof hex hillclimb moves interaction BASE_ID A_ID B_ID JOINT_ID --store library

The moves MCP tool takes action and an ordered inputs list. Bracket makes
two validated recipes for a float with a numeric baseline. It refuses a step
outside the catalogue range instead of clipping it. Combine takes full recipes
and merges their changes relative to the named base, including reversions.
The starts must match. An overlapping change or invalid combination names the
offending option. All these commands run without a card.

Evaluate the recipes on the same cases with batch, or import completed bench
runs with trials add. Slope reports the change in the actual pooled five-day
composite per unit over the given endpoints. It measures a finite change,
not an adjoint or a guarantee about smaller steps. Check multiple step sizes
and case samples before extrapolating. Interaction checks the joint recipe
and reports its gain less the two individual gains. A negative value means
adding the gains would overstate the effect. All arms use the same bootstrap
draws. One case gives no interval.

For an imported bias direction, grad --from DIR --mesh MESH --steps N
reads the original window in place and writes the derived event under the
climb's grads folder. An interrupted import keeps its nonzero exit status.
Only multipliers with a positive individual check enter its proposed step.
Use the gradient MCP tool with from_dir, mesh and steps for the same import.

## Train a low-level correction (experimental, opt-in)

Install the torch extra and the native adjoint resources. Prepare the dev starts
as in [the benchmark guide](hillclimb-bench.md). A metadata plan needs no GPU.

    woof hex hillclimb train --cases c-2025010600 --steps 1 --out fit --plan
    woof hex hillclimb train --cases c-2025010600 --steps 1 --out fit
    woof hex hillclimb validate fit/recipe.json --json
    woof hex hillclimb bench run fit/recipe.json --cases c-2025062412 --out check

Training takes one native 60 km reverse per case, on the visible card or
through the runner `WOOF_HEX_POOL_RUN` names. The process starts in strict
numerics and uses the engine's own memory and derivative coverage checks. Plan for a 96 GB class
device with ample host memory. A short reverse costs much more than a
forward of the same duration.

The initial-column network has 31 inputs, two residual layers and two
ten-level heads. The objective penalizes squared changes in dry potential
temperature (K) and water vapour (g/kg) from their initial values during
the first N steps of 360 seconds. No verification pack supplies labels.
The bridge differentiates those endpoint fields through the coupled
global reverse and the network. One Adam step averages gradients across
the listed starts. Its predicted change is a first-order estimate.
A smaller initial drift can worsen a five-day forecast. Check gains on
different dev cases before deciding which recipe to keep.

The output includes weights.npz, manifest.json, recipe.json, the initial
weights, and per-case gradients and logs in work/. The manifest binds the
weights to the training cases, simulated windows, start content hashes,
architecture, caps, seed and optimizer record. Move the weights and manifest
together. On another host, run hillclimb register DIR --root ROOT, then
point the benchmark at that root. Register refuses conflicting manifests.
The trained recipe names a digest, so moving the files preserves its id.

Use moves combine default physics.json fit/recipe.json --out joint to
combine a physics change with this model. The forecast scales the physical
rates first and adds the network rates second. For the column network the
default limits are 0.4 K/h and 0.2 g/kg/h. ml.cap_theta and ml.cap_qv use
SI rates per second. ml.scale multiplies the network output before final
clipping. ml.duration_steps=0 applies it throughout. A positive number
limits it to the first N steps. ColumnNet and PhysConvNetV2 use the
state-dependent four-rate callback and require torch at forecast time.
Their input checkpoint must be a weights-only state dict with the matching
level count. The train command fits ColumnPhysicsCorrector only.

The same operations are available as train and register_model over MCP.
Use ml.form=ai-start or ai-boundary with Recipe.map_state or
Recipe.map_boundaries and a torch_bridge.remap.StateMap. Pass physical
frames and the background on the same device. Mapped tensors remain
differentiable. The hybrid form combines a mapped state and a correction.
ml.autograd names the bridge form used for training. It must match the
manifest. The frozen global benchmark has no lateral boundaries and
refuses unverified outside frames. Those library experiments do not
generate a benchmark receipt on their own.

## Inspect the forecast behind a score (experimental)

    woof hex hillclimb maps BASE TRIAL --case c-2025010600 --leads 72 120 --var z500 --out maps
    woof hex hillclimb maps BASE TRIAL --case c-2025010600 --var t850 --bounds=-150,-40,10,76 --difference-span 3 --out regional

The maps command and MCP tool read two sealed bench run directories before
the reduced packs are removed. No new forecast or device remap is required.
The Rust renderer draws the reference, baseline and trial on one scale.
The change panel is trial minus baseline. The absolute-error change panel
uses red for larger errors and blue for smaller errors. Use ERA5 (default)
or --truth gfs-analysis. Z500 is in metres, t850 in K and mslp in hPa.
The 1.5 degree verification grid and common masks match the scored fields.
The renderer clips values at the displayed limits. The map index records
the scale and unclipped extrema. Use compare to check platform differences.

Each training window checks the network weight gradient by moving the weights
both ways at three sizes, holding the native rate cotangents fixed. An
inconsistent check cannot produce a fitted checkpoint. This checks the
network part of the chain only. The gradient record also gives the local
sensitivities to scale and the two training caps.

### Fast 120 km ML screen

Use this optional screen to choose a column-network recipe for a full dev forecast. It requires
PyTorch with CUDA for training, Zarr 3 for preparation and a local copy of the paired
`hex-era5-v1/v1` archive. It does not fetch the archive. The archive contains modified
Copernicus Climate Change Service information (2026), ERA5 regridded by Google Research for
WeatherBench 2. Only hashes and code are shipped here.

```sh
woof hex hillclimb fast prepare /path/to/hex-era5-v1/v1 --cache ./cache120
woof hex hillclimb fast run --cache ./cache120 --out ./try01 --minutes 5 --lr 0.001 --updates 512
woof hex hillclimb trials list
woof hex hillclimb bench run ./try01/recipe.json --cases c-2025010600 --out ./confirm01
woof hex hillclimb trials add ./confirm01
woof hex hillclimb trials list
```

The first command verifies the archive and stages about 352 MiB once. Each trial loads all windows
to the GPU before fitting. A 5 or 15 minute budget starts in the worker after queue admission.
Imports, staging, any compilation, AdamW updates, weights export and held-out scoring count.
A trial stops at the update limit or reserves the last 12 seconds for evaluation. An overrun
cannot enter the leaderboard. Compare runs with the same update limit, seed and budget.
The worker uses the visible CUDA card, or the runner `WOOF_HEX_POOL_RUN` names on a machine with a card queue.
Use the MCP tool `fast` with action `prepare` or `run`, then `trials` with action `list`.

The training split has 25 daily windows from three 2016 Hex forecasts. The held-out score uses
20 windows from two 2017 forecasts. Windows from one forecast are correlated. These are stored
120 km, 40,962-cell default-physics trajectories from Hex 0.4.6. They cover part of each year.
Full columns were saved at 2,048 locations. Preparation reconstructs the ten lowest levels on the
mesh using pressure-level fields and a median pressure profile relative to the local surface.
Check `mean_profile_rmse_theta_qv` in `data.json` for the mismatch on saved columns.
Cache shards are pinned. A different numerical preprocessing build may need the original staged cache.

The bridge projects the initial column's bounded rates to 925 hPa and integrates them locally
for 6, 12 and 24 hours on each stored trajectory. This approximation omits feedback and transport
of the change. Training grows the lead set as updates progress. Use `--no-curriculum` for all leads
from the start. Default training and scoring use FP32. Measure `--compile` and `--precision bf16`
on your device before relying on them. The saved model uses FP32 and applies for the first 240
steps of a 360-second benchmark forecast.

Score temperature and water-vapour mixing ratio above ground within the learned layer.
The target is ERA5 interpolated to cell centres. The reference and candidate share four fixed-seed
Gaussian noise members with standard deviations 0.6 K and 0.35 g/kg. The fair CRPS subtracts
the sum of pairwise distances over unordered pairs divided by M(M−1) from mean absolute error.
Average over cell area and daily windows, then take 100 times one minus the geometric mean of
the six candidate-to-reference ratios. Zero matches the reference. Positive is better. Inspect
`fast-receipt.json` for the two start scores, timings, per-lead CRPS and hashes. Repeated selection
on 2017 makes it a development screen. Only a fresh 60 km forecast checks transfer. The trial
library joins on the exported recipe ID and keeps the two scores separate.

Model registration checks the caps in the training manifest against the same limits as
the recipe. For example, `hillclimb options --id ml.cap_theta` gives the allowed range in
K/s. A refusal names the field and where the value came from. Zero disables that channel.

For `hillclimb train`, `--duration-steps N` limits the correction during both fitting and
forecasting. A four-step training window and a one-step correction use the correction
on the first step only, then propagate its effects through the remaining three steps.
The training manifest records the shorter interval as `rate_steps`. Zero means all steps.

### Several fast trials under one budget

To compare several moves in one GPU admission, save a JSON array in `proposals.json`.
Use different learning rates, for example `[{"lr":0.0003},{"lr":0.001}]`.

```sh
woof hex hillclimb fast sweep proposals.json --cache ./cache120 --out ./search --minutes 5
woof hex hillclimb trials list
```

The whole list shares the time limit and one copy of the staged data. The optimizer,
parameters, minibatches and random draws restart with the same seed for each move.
The order matters if the time limit interrupts the search. Each completed fit has a
`move-NN` folder. Inspect `sweep.json` for wall time, the completed list and the best
folder by held-out skill. The ranking excludes a fit cut short before its update limit.
An exact tie goes to the earlier proposal. Use the same update limit to compare methods
at equal step counts. The MCP `fast` tool accepts `action=sweep` with an inline array
in `proposals`. Keep trial-specific settings in that array and set seed and minutes
once for the sweep.

On Linux the column forecast uses the cuBLAS library matching CuPy. If the
loader misses it, the worker checks the installed NVIDIA wheel for that
exact CUDA major. A missing library is named during model setup. In a
split environment, make the CUDA library directory visible to the worker
before submitting a job. The weight file can be validated on a CPU host
without importing CuPy.

The `maps` CLI writes the map index as one JSON document on standard output.
Renderer progress goes to standard error. The output folder also contains
`maps.json`, each image and its rendering receipt.

### Does the fast ranking hold at 60 km?

Use the same trial store for fast training and `trials add` on the confirmed dev
runs. Run `hillclimb screen DEFAULT_ID MODEL_A_ID MODEL_B_ID --fast` with the
IDs from `trials list`. The MCP `screen` tool takes `fast=true`. The check needs
the exact exported recipe and weights, a common fast reference and matching
full forecasts. Use `--cases` to select a common dev panel. The report shows
reversed signs, pairs in the same or opposite order, and how much 60 km score
the fast leader gave up. It checks the order with and without the default.
The omitted candidates still have unknown full scores. Repeated selection
on one development year can make the ranking look better than it is.
