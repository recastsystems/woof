# One forecast across cards

Multi-card execution is experimental. Select it with
`--devices N` or a `[devices]` table.

`[devices]` splits a forecast into permanently resident slabs, for a single
domain or selected grids of a nested tree. Each slab is built at its own
compute-window size. A split domain stays in one pinned host store and is never
restored onto a card whole. The slabs of a domain share one adaptive clock.
They exchange their stage-advanced fields between Runge-Kutta stages and every
carrier the next step reads after each model step, so each slab's halo covers
one stage rather than the whole step (see "Halo and seam" below).

```toml
[devices]
count = 2
# grid = "1x2"
# ids = [0, 1]
# transport = "auto"
# domains = [1, 2]
```

`count` is a positive slab count. Its default, 1, takes the existing
one-card road. `grid` is `GYxGX`, with a product equal to `count`. When omitted,
the planner chooses the factor pair with the shortest seams. `ids` gives one
visible CUDA card id per slab, in row order; omitted, it is `0..count-1`.
Repeated ids are allowed, and their memory prices are summed on that card.

`woof go CONFIG --devices N` and `woof sim ... --devices N` replace the table's
count and print which count won. A count that contradicts explicit `grid` or
`ids` is refused. `--devices 1` selects the one-card road when the table has no
split-only keys. Remove those keys when turning a configured split off.

`woof run CONFIG.toml` reads `[devices]` from the file and initializes from
its `[case_data]` inputs. Its supervisor locks the selected cards and passes
the same CUDA visibility order to the forecast worker. To choose physical
cards, set `CUDA_VISIBLE_DEVICES` to their UUIDs in the order you want and
use their logical positions in `ids`.

A prepared bundle binds its experiment TOML byte for byte, so a split for an
existing bundle travels beside it: `woof sim PREPARED --devices-table JSON`
takes the table as JSON (for example `{"count": 2, "ids": [0, 1]}`), for a
single domain or a tree. It replaces the case file's whole table, so
`'{"count": 1}'` runs a case that names a split on one card. Neither relay
changes the restart identity.

## Nested trees

On a tree, every grid is split by the same `count`, `grid` and `ids` unless
`domains` names the grids to split. A grid left out runs resident on the first
card of `ids`, so `domains = [2]` splits a large nest under a parent that fits
one card. A split parent needs its nests split too (see the refusals below).

- The parent forces its nest every parent step. A split nest's slabs each take
  their own window of the rolling boundary tables the nest coupler fills, and a
  slab on another card than those tables copies its window across with a
  device-to-device copy, which needs no peer access.
- Two-way feedback writes into a split parent through its host store, which
  goes back to the parent's slabs before the parent's next step. So do the base
  state, terrain and map factors the feedback replaces under the nest.
- The coupler reads its forcing windows from the slabs that own those cells
  and assembles them on the coupling card. Local windows stay on that card.
  Remote windows use the selected rank transport. The periodic health check
  refreshes only the fields it scans in the host store.
- A split nest's halo covers the same seam fiction a specified root's does:
  the dependency radius plus `spec_zone` (one cell at the standard
  `spec_zone = 1`). The relaxation frame is masked on a seam side, so it is
  not paid. Measured on a 3 km HRRR-lattice crop split 2x1: halo 20 against
  the former 28 (and 22 and 19 as probes), every hourly history
  byte-identical over 12 h across all four and the one-card run.

- A split nest may move or follow a storm (`[relocation]`, or a `follow` table
  on its `[[domain]]` row), under a split parent or a whole one. At a move its
  slabs are closed, the nest is built again in host memory at the new
  placement, and new slabs are cut from there: the forecast is the one the
  whole nest would make. The rebuild works in an arena on the first card that
  stays until the next move, and holds the nest's host store twice while it
  runs; the admission line prices both. A follower reads only the fields it
  looks at from the cards, at its cadence.
- A split grid may start later than the run, from its own analysis
  (`start_time` on its row). Its slabs are cut again from the store built at
  that time.

Refused by name on a tree, before anything restores:

- Trees initialized by an external door (wrfinput, met_em): those doors
  restore every grid resident first.
- A split parent over a resident nest: the nest coupler serves a resident
  nest from its parent's resident arrays, and a split parent keeps only host
  store arrays. Add the nest to `domains`, or leave the parent whole.

`woof go TREE --devices N` and a `[devices]` table in a tree config run the
tree split: the plan names each grid's road (`d01 split 1x2, d02 split 1x2`, or
`d01 resident on card 0`), the memory gate prices every card before the
download, and the count reaches the tree runner. `woof check TREE --devices N`
prints the same per-card prices, grid by grid. A bundle already prepared runs
split through `woof sim PREPARED --devices-table JSON`, as a single domain does.
`woof run TREE.toml` uses the same split with a `[devices]` table in the file.
List the grids active at initialization in `domains` to leave delayed grids
resident on the lead card.

### How a split nest is cut beside its parents

With no `shares`, the axis is cut so that every slab computes the same width
(see "Halo and seam"), and that cut is kept whenever it fits every card. The
resident parents of a tree live on the first card in `ids`, so an even slab
beside them can be too much for that card while another has room. Then the
split grids are cut by the memory left on each card instead. `woof check`,
the `woof go` gate and the run's own admission use the same rule; each prints
what the even cut needs, what each card has left and the shares it chose:

```text
[devices] d04: the even cut needs 80.24 GiB on card 0 (72.50 GiB left after the resident grids), 80.21 GiB on card 1 (94.49 GiB left after the resident grids); cut by the memory left on each card: shares = [43.0, 57.0]
```

The run uses the cut it was admitted at. A nest born during the run reads the
free memory of each card again just before its birth, keeps the admitted cut
if it fits, and is cut again by the same rule if it does not. The receipt
names the shares in `devices.admission.fitted_shares`, and a cut fitted at the
birth in `devices.admission.birth_cuts`. The forecast is refused, before it
starts, when no cut of this kind fits. `shares` you name, a `grid` that splits
both axes and a split over several hosts keep the cut you gave.

`woof check` reads the configuration, not the terrain. Over steep ground the
run can take six acoustic substeps where the configuration says four, which
widens the halo and raised the price of the 1505 × 1135 × 118 nest above by
0.3 GiB a card; leave that much room before relying on a check that only just
fits.

### Uneven cut by hand (experimental)

`shares` lists the relative width of each slab along the one split axis, in
rank order. A smaller first share moves nest columns off the card that also
holds the parents:

```toml
[devices]
count = 2
ids = [0, 1]
domains = [4]
shares = [0.42, 0.58]
```

Give one width per slab. `shares` is refused with a `grid` that splits both
axes. The memory gate and `woof check` price each slab at its own width.

### 200 m large-eddy forecast

For a prepared tree with a resident 1 km parent and a 200 m large-eddy nest
present from the initial time, split just the nest. The example's nest uses
`km_opt = 2`, `bl_pbl_physics = 0`, `mix_isotropic = 1`, and
`inflow_perturbation = true` with a parent that supplies `PBLH`.

```sh
woof sim les-tree-prepared --experiment-config les-tree.toml \
  --outdir les-tree-split \
  --devices-table '{"count":2,"ids":[0,1],"grid":"1x2","domains":[2]}'
```

`1x2` cuts the nest's west–east axis. Use `2x1` to cut its south–north
axis. The parent stays on the first selected card in both layouts. The LES
nest still uses its four physical boundaries for inflow perturbations. Its
internal seam exchanges the closure's prognostic fields with the other slab.

For a prepared **standalone** large-eddy grid, run the same configuration
through the memory check with each card count. The two-card check lists each
card separately and includes the halo and the pinned host store.

```sh
woof check les.toml --prepared-root les-prepared --wps-namelist les.namelist.wps --devices 1
woof check les.toml --prepared-root les-prepared --wps-namelist les.namelist.wps --devices 2
woof sim les-prepared --experiment-config les.toml --wps-namelist les.namelist.wps \
  --outdir les-split --devices 2
```

### Experimental time-triggered birth

A nest born split over cards takes the same steps as the same nest born on
one card, from its first. Through 3.0.15 it did not (up to 2.6 K in 2 m
temperature within 25 minutes on a summer afternoon), so 3.0.11 refused it
unless `WOOF_EXPERIMENTAL_SPLIT_BIRTH=1` was set; that variable is gone and
needs no replacement. Measured on a 3 km HRRR parent (188 x 152 x 49) with a
1 km nest (282 x 228) born at 300 s, two slabs on one card against one card:
every history file of 30 minutes is the same bytes.

Through 3.0.15, two slabs on one card in a process that had already run
another forecast could differ from one card at rounding level or stop on an
illegal memory access: the buffers of the first halo exchange were used
before the slab's queued kernels had let go of that memory. They now wait
once, at the first exchange of a run. In a small test tree with the adaptive
clock, 60 of 60 such runs match one card.

For a fixed one-way leaf nest with `spawn = { trigger = "time", at_s = 14400.0 }`,
list its grid explicitly in `[devices] domains`. `woof go` and `woof prep`
prepare the nest's statics corridor from the experiment configuration.

```toml
[devices]
count = 2
ids = [0, 1]
domains = [4]
```

Check the per-card estimate with `woof check TREE`. To select cards at the
command line for a prepared tree containing d04, use:

```sh
woof sim PREPARED --experiment-config tree.toml --outdir forecast \
  --devices-table '{"count":2,"ids":[0,1],"domains":[4]}'
```

The memory gate prices d04 on both cards before stepping its parent. At
14,400 model seconds, d04 builds its slabs from live d03 donors and the sealed
d04 statics. Each slab uses its compute window, with the same coordinates and
terrain blend as the resident birth. The host mirror takes the owned cells
from those slabs for output.

This road requires an established resident parent with matching microphysics
and a nonperiodic leaf nest. It refuses retirement, two-way feedback, fire
and chemistry at birth. A run resumes from any of its checkpoints, before or
after the split nest has spawned.

`woof run TREE.toml` runs the same birth from the file's `[case_data]`
inputs. At the trigger the nest's slabs are built on their cards from the
live parent, while the parents stay where they are. The birth is reported as
a write sized by its bytes (`writing:spawn-d04` in `run-progress.json`), so
the supervisor does not mistake a birth of several minutes for a stalled
worker. Once the tree integrates, every domain step in `progress.jsonl` counts
as a sign of life. One outer step of a deep tree can take minutes: one 45 s
step of a 9 km parent is 45 steps of a 200 m nest. A worker that writes
nothing is still stopped. `woof go` prepares a time-triggered nest from HRRR.
With ERA5 or GFS as the source it refuses one before the forecast, because
those prepared-cache routes do not implement spawn-triggered nests. Use
`woof run` with `[case_data]` for such a case.

## Halo and seam

A slab recomputes a band of its neighbours' cells, its halo, so that the cells
it owns see the same neighbours they would on one card. Three things set how
wide that band is and what crosses it. None of them changes a forecast value:
a split run's history and checkpoints are the same bytes with or without them.

- **One stage, not one step.** Slabs that step on their own threads (every
  front door) exchange the fields each Runge-Kutta stage advances after the
  first and second stages: the winds, theta, the geopotential and column-mass
  perturbations, every transported scalar the stage's own update loops over
  (microphysics masses and numbers, QKE and the PBL scalars, passive tracers,
  the lightning scalars, prognostic ozone), prognostic TKE, the emdiv mass
  tendency one stage leaves for the next and, in strict numerics, WRF's carried
  stage mass. The halo then pays the widest single stage, `3 + ns` cells plus
  the specified zone, plus one cell where a scalar moves by a limited transport
  (`moist_adv_opt` and its like at 1, 2 or 4; 1 is the default) or two where the
  updraft-helicity diagnostic is on, instead of the whole step's `10 + 3 * ns / 2`.
  At `ns = 8` with the default transport that is 13 cells instead of 23; where the
  adaptive step's acoustic ceiling reaches `ns = 10` it is 15 cells instead of 26
  (the ceiling depends on the largest step and the domain's largest map factor).
  The radius has no margin: until 3.1.0 the limiter's cell was not counted, and
  single cells beside the seams of a split 1 km nest took other values in their
  last digits after 5 to 9 minutes of forecast. Configurations no home run has
  shown with the stage exchange: cumulus, a sea-ice or ocean model, `rk_ord = 2`, IEVA,
  `WOOF_ACOUSTIC_GRAPH` and open or periodic boundaries on ranks. The
  exchange after the step is unchanged. Chemistry
  (`chem_sets`) and the fire grid (`ifire = 2`) advance fields the stage
  exchange does not list, so those runs keep the whole-step halo; so does the
  one-thread `sequential` step mode the gates use, which cannot meet between
  stages. The receipt's `stage_seam` names the fields and bytes per exchange.
- **The seam carries only what is read there.** The exchange after the step
  leaves out carriers no slab reads in its halo before rewriting them:
  accumulators and history-only diagnostics (every column builds its own, and
  history, checkpoints and the digest read owned cells only), geography that
  only a column-local update changes, the radiation tendency components kept
  as one shared zero array, the cumulus tendencies with no cumulus scheme, the
  PBL tendencies when the PBL runs every step (`bldt = 0`), and, in default
  numerics, the pressure, inverse density and hydrostatic pressure each step
  rebuilds before reading. Strict numerics keeps p and al on the seam (its
  first stage reads them as the previous step left them), and a run with an
  ocean or sea-ice model keeps SST and sea ice on it. The receipt's
  `seam_carriers` counts what the seam moves.
- **Every slab computes the same width.** On a split axis that is not
  periodic, the two end slabs have one halo and every inner slab two. With
  three or more slabs on such an axis the end slabs take the wider interiors,
  so every slab's window, halo included, is the same width to within one
  column, and no step waits on a wider inner slab. One or two slabs, a
  periodic axis and `shares` keep their cut.

## What a card needs and what it is given

Each card's admission line prices state, seams and the loader template at the
narrowest MYNN workspace width (8,192 columns per rank). A forecast is refused
below that price less the blocks the allocator keeps for reuse, which it gives
back when the card fills. Room left on the card then goes to a wider MYNN
workspace (up to 98,304 columns per rank), which makes the boundary layer
faster and never changes a byte, and then to frame snapshots. The line names
the widened part (`of which N GiB is MYNN workspace widened into free
memory`). A closing `devices:` line gives both figures per model column:
`required` for capacity planning and `admitted` for what this box holds. The
receipt carries both as `footprint`. Measured for one 1 km grid (1800 x 1400 x
50, HRRR physics), the required figure is 60.9, 65.6, 68.7 and 82.9 KB per
column on 2, 3, 4 and 8 cards. On 8 x RTX 5090 the admitted figure is 101.8,
because the MYNN workspace widens into the rest of each card. More cards cost
more per column for three reasons: the halo cells each slab repeats (27 cells
wide when those figures were taken; 6% extra columns on 3 cards, 13% on 8),
the fixed per-card tables and allocator headroom, and the seam buffers. The
halo no longer pays the relaxation frame (19 cells on that grid against the
27, about 30% less halo), so the repeated columns and the price fall with it.

## Output

A history frame does not stop the model to copy the whole store. At an output
time each slab snapshots only the frame's own fields (and the reflectivity) on
its compute stream. A separate stream copies that snapshot to the host store
while the next step runs. The snapshot buffers are reused after their copies
finish. They are bounded at 4 GiB per slab, included in memory admission. A
frame exceeding that bound copies directly from the live arrays and fences
the next step until the copy finishes.
The writer thread then derives T, P and PSFC on the host and writes the file
while the model steps on. The next copy into the store waits until the writer
has released the previous frame. Running maxima the frame resets (`UP_HELI_MAX`)
are zeroed on the slabs.

The final digest and restart readers can still drain the whole store. A
writable host-store reader, such as two-way nest feedback, also requires a
copy back before the next step. The forecast receipt records frame downloads,
their bytes, issue and wait times, snapshot capacity, and direct-copy
fallbacks. It also records the count and duration of full drains and copies
back. The report is `devices.output_road` for a single grid and
`devices.grids.dNN.output_road` for each split grid in a tree.

## Transport

`auto` chooses peer copies when both directions can reach the other card and
CUDA staging otherwise. When the run's cards sit on more than one NUMA node
(two sockets), `auto` stages every cross-card pair that no NVLink joins: on a
two-socket PCIe box the 2x2 exchange's concurrent peer copies, mixing
in-socket and cross-socket pairs, took 245 ms per step against 15 ms staged.
A pair joined by NVLink, directly or through NVSwitch (NVML's NVLink peer
status, the query behind `nvidia-smi topo -p2p n`), stays peer: its copies do
not cross PCIe or the socket link. NVLink must be read in both directions of
a pair; a link state NVML cannot read counts as no NVLink, and the pair's
receipt says the state was unreadable. On AMD cards an xgmi link plays the
same part. The receipt's `auto_reason` says on each cross-card pair why its
path was chosen, and `nvml_link` carries the NVLink answer when one was read.
`peer` requires direct access and refuses an unreachable
pair. `staged` leaves peer access off for CUDA staging. `host` explicitly copies
through pinned host buffers. Slabs on the same card use device copies. Read the
actual per-pair path in the receipt rather than treating the requested transport
as a measurement.

## Host threads

Each slab steps on its own host thread, which issues that card's kernel
launches, readbacks and halo copies. On a standard CPython build those threads
share one interpreter lock and take turns: CuPy gives the lock up around every
CUDA call, about 3,900 times per slab in an ordinary HRRR step and about
140,000 in a radiation step, so adding cards adds lock traffic. On a two-socket
4-card box the radiation steps took 13-25 s under the lock and 5-8 s without it.

Run multi-card forecasts under a free-threaded Python 3.14 (`python3.14t`).
`install.sh` and `install.ps1` make `.venv` on it by default: a `python3.14t`
already on PATH, or one uv finds or installs (`--python` / `-Python` picks
another interpreter). For a pip install, make the environment with
these commands on Linux:

```bash
uv venv --seed --python 3.14t
. .venv/bin/activate
python -m pip install --prefer-binary 'recast-woof[gpu-cu13]'
python -m pip check
```

The published 3.0.8 wheel installed on Linux with CPython 3.14t using
binary wheels for CuPy, NumPy, netCDF4 and cftime. `--prefer-binary` lets
pip choose a compatible wheel if a newer release has only a source archive.
The render extra can build `wrf-rust` from source and needs the Rust toolchain.
Importing netCDF4 would switch the lock back on, so the `woof` command line
and both prepared runners (single domain and domain tree) re-run once with
`PYTHON_GIL=0` on a free-threaded build (every netCDF4 session in the
process is already serialized by its own lock). On Windows, where `exec`
cannot keep the process, the re-run is a child bound to the first process by
a job object, so stopping either one stops both. An explicit `PYTHON_GIL` in
the environment is respected. On an interpreter whose lock is on (a standard
build, or `PYTHON_GIL=1`) a multi-card admission or forecast still runs and
writes the same history bytes, slower: every multi-card door prints one line
saying so and naming the remedy (install with `install.sh`, or run under
`python3.14t` with `PYTHON_GIL=0`). Give `PYTHON_GIL=0` to the 3.14t command
only, never to a whole shell: every Python 3.13 or later built with the lock
refuses to start when it sees it ("Disabling the GIL is not supported by this
build"), and so does the system `python3` of any tool the run calls when it is
3.13 or later. Python 3.11 and 3.12 ignore the variable. `woof doctor`
reports the interpreter build and lock status.

On a host with more than one NUMA node, each slab thread is bound to the CPUs
sysfs lists as local to its card. Nothing is bound on a one-node host or when
the firmware reports no locality. The receipt's `host_threads` records the
interpreter and whether its lock was on, and `rank_placements` records each
slab's card, node, CPUs and whether the binding took.

## Admission and receipt

Split grids run `slope_rad = 1` and `topo_shading = 1`: each slab's halo is as
wide as the terrain-shadow search reaches (`int(shadlen / dx + 1) + 4` columns,
30 at 1 km with the default `shadlen`), and its held radiation-time fields are
the slab driver's own fields, which a split checkpoint gathers. A 1 km grid of
360 x 300 over the Rockies split over two cards equals the same grid on one
card byte for byte (SWNORM, SWDOWN, TSK, T2, HFX). `pbl3d_opt = 1`
(experimental) runs split too: QKE crosses the seam every step and its terms
reach one column, so a split run matches the resident one. `cloud_shadow_3d =
1` (experimental) is refused before restoring or allocating ranks: its ray to a
low sun reads columns a slab does not hold. Leave such a grid out of
`[devices] domains`, or run the experiment without a split.

Noah mosaic (`sf_surface_mosaic = 1`) and the revised MM5 form drag
(`kim_tofd = .true.`) split (experimental, 3.0.10). Each slab builds its
land-use tiles with the initialization door's own builder and is then filled
with the domain's tiles, and the slab geography carries the `VAR` plane the
form drag reads. The same holds on the `[tiles]` road.

`woof check --devices` requires a declared budget or a measured budget for
every selected card. Missing budgets return exit 2 with a named refusal and
the `--budget-gib` remedy, including when the output is JSON.

The memory gate prices each compute window with the resident estimator and the
same physics and retained forcing intervals. It sums ranks on repeated card ids,
adds each channel's send and receive buffers, and adds the retained loader
template on the first card. Host pricing includes the pinned store, geography,
retained forcing tables, and explicit host staging buffers. Before preparation,
the host carrier census is a conservative bound; at the forecast stage the
prepared store supplies its actual array inventory. On a tree, each split grid
is priced that way, the resident grids together as one tree on the first card,
and each card shares one device context and kernel-local backing allocation
across grids. Each card is priced on its own shader count. The resulting totals are compared with each card's free memory.

`woof check CONFIG --devices N` prices the run split into `N` slabs and prints
every card's envelope and the host store before a run. `woof check` on a config
with `[devices]`, a devices-enabled `go --dry-run`, and the forecast stage print
the per-card totals and verdicts at their respective stages. A memory refusal
names the card, its free budget and the largest estimated term. When the same
forecast fits a measured two-card layout, a one-card refusal can print
`fits on 2 cards: --devices 2`. It remains a one-card refusal until you select
the split. If the visible cards are too small, the planner can estimate how
many cards of that size the forecast needs and the free memory they need.
An offline check uses the per-card budget you declare.

The forecast's `devices` receipt contains
options, resolved grid, rank shapes, cards, halo, admission terms, actual
transport, the stepper report, clock history, per-card pool high-water samples
after committed steps, and the output road. Samples can miss transient peaks.
Tree receipts describe each split grid's transport and output road under
`devices.grids`.

## Worked example on two 80 GB cards

This 303 × 273 × 118 forecast covers central Kentucky at 3 km from
19:00 to 22:00 UTC on 2 March 2012. It uses hourly ERA5 forcing, 30-arcsecond
terrain and Thompson microphysics, YSU, revised MM5, Noah and RRTMGP.
Use the [experiment TOML](../../configs/multigpu-3km.toml) with its
[WPS namelist](../../configs/multigpu-3km.namelist.wps). Set
`GPUWM_CASE_DATA_ROOT` to the directory containing `era5/era5-combined.nc`
and `WPS_GEOG`. The geography needs the WRF datasets plus `lai_modis_30s`
for this namelist. To stage them, run `woof fetch-geog --datasets wrf`
and then `woof fetch-geog --datasets lai_modis_30s`, both with
`--root "$GPUWM_CASE_DATA_ROOT/WPS_GEOG"`. The TOML uses the shipped
`Vtable.ERA5_CDO`.

From the checkout root, seal the ERA5 input with `woof prep`. The input
manifest binds the forcing, static setup files, and installed bridge used
by this preparation.

```bash
export GPUWM_NUMERICS=strict
config=configs/multigpu-3km.toml
wps=configs/multigpu-3km.namelist.wps
vtable=configs/Vtable.ERA5_CDO
forcing="$GPUWM_CASE_DATA_ROOT/era5/era5-combined.nc"
bridge=$(python -c 'from woof.netcdf_bridge import find_netcdf_bin; print(find_netcdf_bin())')

python - "$forcing" "$vtable" "$bridge" "$wps" "$config" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

roles = ('grib', 'vtable', 'bridge', 'wps_namelist', 'experiment_config')
files = {}
for role, path in zip(roles, map(Path, sys.argv[1:]), strict=True):
    with path.open('rb') as stream:
        files[role] = {'name': path.name, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
Path('inputs-3km.json').write_text(json.dumps({
    'schema': 'gpuwm-era5-direct-input-manifest-v1', 'files': files,
}))
PY

woof prep --source era5 --output-root prepared-3km \
  --source-sha256s inputs-3km.json \
  --source-sha256s-sha256 "$(sha256sum inputs-3km.json | cut -d ' ' -f1)" \
  --experiment-config-suite --experiment-config "$config" \
  --grib "$forcing" --vtable "$vtable" --bridge "$bridge" \
  --wps-namelist "$wps" --geog-root "$GPUWM_CASE_DATA_ROOT/WPS_GEOG" \
  --preprocess-backend cpu
```

Check the sealed forecast on both cards before starting it.

```bash
GPUWM_NUMERICS=strict woof check configs/multigpu-3km.toml --devices 2 \
  --prepared-root prepared-3km --wps-namelist configs/multigpu-3km.namelist.wps
```

The check on two H100 80 GB cards printed the following card lines. The
budgets are the free memory measured at the time of the check.

```text
go: [devices] 2 slabs on cards [0, 1], grid 1x2, halo 19, transport auto
card 0: ADMITTED: resident 10.04 GiB + seams 0.21 GiB + template 0.06 GiB + frame snapshots 0.96 GiB = 11.27 GiB; budget 77.12 GiB
card 1: ADMITTED: resident 10.07 GiB + seams 0.21 GiB + template 0.00 GiB + frame snapshots 0.96 GiB = 11.24 GiB; budget 77.63 GiB
```

```bash
GPUWM_NUMERICS=strict woof sim prepared-3km --devices 2 \
  --experiment-config configs/multigpu-3km.toml \
  --wps-namelist configs/multigpu-3km.namelist.wps \
  --run-stamp off --outdir forecast-3km
```

In `forecast-3km/report.json`, read `devices.transport_report` for the actual
path in each direction. Read `devices.peak_memory_per_card` for byte counts.
`pool_used_bytes` measures allocations in use and `pool_held_bytes` also
includes blocks retained for reuse. Both are sampled after committed steps.

To initialize the same forecast directly from its `[case_data]` inputs, put
the two-card selection in a copy of the TOML beside its WPS namelist.

```bash
cp configs/multigpu-3km.toml configs/multigpu-3km-two.toml
printf '\n[devices]\ncount = 2\n' >> configs/multigpu-3km-two.toml
GPUWM_NUMERICS=strict woof run configs/multigpu-3km-two.toml --outdir forecast-3km-run
```

The `run` route records the same fields in `forecast-3km-run/report.json`.
It also includes the receipt under `receipts.devices` in
`forecast-3km-run/certification-capsule.json`. On a tree, each split grid
reports its transport and per-card peaks under `devices.grids`.

The strict `woof sim` forecast above, run on two H100 80 GB cards joined by
NVLink (all 720 steps), recorded these fields; the `woof run` route writes the
same receipt. The same-answer rows of the table under "Measured on two 80 GB
cards" are this forecast.

| Receipt field | Measured result |
| --- | --- |
| Transport, card 0 → 1 | `peer` (requested `auto`) |
| Transport, card 1 → 0 | `peer` (requested `auto`) |
| Card 0 peak pool held | 6,676,082,176 bytes (used 4,355,162,112) |
| Card 1 peak pool held | 6,456,125,440 bytes (used 4,361,780,224) |

Its four hourly history files and its restart had the same SHA-256 as the
one-card forecast of the same prepared case. The pools held 6.2 and 6.0 GiB where
the check above prices 11.3 and 11.2: the check also counts the CUDA context, the
kernels' own backing and the optional frame snapshots, and it is an upper bound.

For experimental profiling of a single-domain forecast, set `WOOF_RANK_TIMING=1`.
The devices step report samples up to 128 steps on the normal asynchronous
schedule. It records each rank's step and halo wait, each seam's pack, copy
legs and unpack, and host dispatch, worker wait and exchange issue.
These intervals can overlap. A rank's host launch wall time includes time
waiting inside CUDA calls. Its thread CPU time measures work on that thread
alone. Use a separate run with profiling off for headline wall times.

## How much faster with more cards

One 3 km domain of 1200 x 1200 x 50 (GFS start, 15 s step, Thompson, MYNN, RUC,
legacy RRTMG, hourly history), and domains that grow with the cards, on one
host with eight 96 GB PCIe cards of compute capability 12.0, gpuwm 3.0.14 on
free-threaded Python 3.14. Seconds of wall time per forecast hour, the median
of two or three runs; the case and commands are in
[benchmarks.md](../benchmarks.md).

| Cards | 1200 x 1200 on all of them | Faster than one | Share of the ideal | 250,000 columns on each card |
| --- | --- | --- | --- | --- |
| 1 | 228 | | | 42.9 (500 x 500) |
| 2 | 132 | 1.7 times | 87 % | 46.7 (707 x 707) |
| 4 | 77 | 3.0 times | 74 % | 56.0 (1000 x 1000) |
| 8 | 54 | 4.2 times | 52 % | 73.2 (1414 x 1414) |

Every card also computes the halo of its slab, so the return falls as the slabs
get thin: at 720,000 columns a card the split kept 87 % of the ideal, at
180,000 it kept 52 %. CONUS at 3 km (1799 x 1059 x 50, 20 s step) took 164 s on two cards, 86 s on four and 60 s on eight.

## Measured on two 80 GB cards (experimental)

Every number below comes from a run's own output on one host with two NVIDIA
H100 80 GB HBM3 cards joined by NVLink, with the 3.0.9 source plus the
3.0.10 multi-card changes on the 3.0.8 compiled packages, free-threaded
Python 3.14 with the GIL off. The case is central Kentucky, 2 March 2012,
from ERA5 with specified lateral boundaries.

| What | Shape and numerics | Result |
| --- | --- | --- |
| Same answer | 303 × 273 × 118 at 3 km, 720 steps of 15 s, strict numerics, Thompson, YSU, revised MM5, Noah and RTE+RRTMGP; split `1x2` and `2x1` | All 80 history fields, the four history files and the restart have the same SHA-256 as the one-card run on both cuts |
| Same answer, large-eddy | 600 × 480 × 118 at 200 m under a 1 km parent, `km_opt = 2`, no PBL, inflow perturbation, strict | All 8 files, 132 fields, 15 per-step TKE states and 3 inflow updates identical on both cuts |
| Faster | 1697 × 999 × 50 at 3 km, full physics, default numerics, the largest grid the one-card planner admits | Median of steps 11–64: 1,187.90 ms on one card, 603.93 ms on two, 1.97 times as fast. `transport = "auto"` chose peer copies; staged copies gave 613.12 ms and host copies 616.52 ms. The history files were identical in every run |
| Bigger | 1505 × 1135 × 102 at 200 m (174,233,850 cells), default numerics | `woof check --devices 1` refuses one card (needs 143.98 GiB); on two cards 91 steps ran at a median 1.22 s per step, forecast-process peaks 66,806 and 67,648 MiB; both cuts gave the same file |

Speed depends on the card pair and its link; read the receipt's
`devices.transport_report` before comparing. Split nests in default numerics
were not identical to one card in 3.0.10: on the Kentucky 9 km and 3 km pair,
116 of 132 fields matched and 2 m temperature differed by at most 0.021 K. Since
3.1.0 a 3 km and 1 km pair with two-way feedback (200 x 190 x 49 and
210 x 210 x 49, HRRR start of 15 March 2025 18Z, 3 h, two slabs each on one
16 GB card) writes the same words as unsplit in all 17 history files.

## Measured on 98 GB PCIe cards (experimental)

From the runs' own output on one host with four NVIDIA RTX PRO 6000 Blackwell
Server Edition cards (97,887 MiB each). Cards 0-1 and 2-3 share a PCIe bridge,
and there is no NVLink. The software was the published 3.0.9 wheel with the
3.0.10 multi-card changes, on free-threaded Python 3.14 with the GIL off. The
case is central Kentucky, 2 March 2012, from ERA5: a 9 km, 3 km and 1 km tree
with a 200 m nest born at 16Z.

| What | Shape and numerics | Result |
| --- | --- | --- |
| Same answer through `woof run` | 303 × 273 × 118 at 3 km, 720 steps of 15 s, full physics, strict numerics, one card against `[devices] count = 2` | All 80 history fields identical, and the four hourly files equal as whole files |
| A nest born split, one hour | 200 m nest 1505 × 1135 × 118 (201.6 M cells) born at 16Z under the resident tree on card 0, split `shares = [0.42, 0.58]` over two cards, default numerics, 3600 steps of 1 s | Median 1.465 s per nest step, mean 1.561 s; the whole tree ran at 1.62 s wall per model second. Pool high water 85.2 and 87.6 GiB. `transport = "auto"` chose peer copies |
| Even cut, two cards | the same nest, even cut, 135 steps | Median 1.324 s per nest step, 10% faster than the 0.42 / 0.58 cut. Peaks 86,196 and 69,981 MiB, so the even cut fits these cards although that version's `woof check` refused it (113.36 GiB on card 0) |
| Four cards | the same nest, `grid = "1x4"`, `shares = [0.16, 0.28, 0.28, 0.28]`, 135 steps | Median 0.864 s per nest step, 1.53 times the even two-card cut. Another job shared two of the cards |
| Same answer across cuts | the same nest, default numerics, two cards even against four cards 1x4 | Every nest field in the frames at birth and 90 s later is identical, and the files are equal as whole files. The 0.42 / 0.58 cut writes the same birth frame. `transport = "staged"` gives the same bytes as peer copies, at the same speed (1.321 s) |
| Memory estimate against use | the same run | That version's `woof check` priced the two cards at 102.05 and 91.71 GiB and refused card 0 on a 94.4 GiB budget. The run's pools held 85.2 and 87.6 GiB, of which 61.8 and 64.1 GiB were in use. One card would need 181.22 GiB |

A later run of the same nest named no `shares`, on two of the same cards, with
a development build of 3.0.18 and default numerics through `woof run`. The
memory gate admitted it at shares 43 / 57 (92.17 and 90.26 GiB priced, 94.48
and 94.49 GiB free), and the nest was born at that cut and ran its 180 steps of
1 s at a median 1.402 s. Peaks were 80,753 and 78,085 MiB.

`woof check` and the run refuse a card only below the least it can run with, and
name that figure. The full estimate beside it is higher: it counts the blocks the
allocator keeps for reuse, which it gives back when the card fills, and the step
workspace of every grid at once, although the grids of a tree step one after
another. For the run above the least is 83.6 and 85.5 GiB, the full estimate 92.1
and 90.3 GiB, and the measured peaks were 78.9 and 76.3 GiB. The even cut, which
earlier versions refused at 113.36 GiB, needs at least 93.2 GiB on the first card
and measured 84.2 GiB. A card admitted below its full estimate makes no copies of
its history frames, so its next step waits until a frame has left the card.

At the nest's birth each card's free memory is checked again. If another process
has taken some of it, a nest with no `shares` is cut again to what is free, and the
birth is refused when a card has less than the least that cut needs.

## Radiation

`[devices]` is experimental and opt-in. On its threads step mode (the
default), a slab computes legacy RRTMG (`ra_lw_physics = ra_sw_physics = 4`,
or `ra_physics = 4`, with `ra_rrtmg_variant = "rrtmg_legacy"`) on the columns
it owns, not on its halo, in default and in strict numerics. The slabs meet
once per radiation call: first to agree that every slab's radiation can take
its owned columns (if one cannot, all of them compute their whole window for
that call), then to copy the halo columns of every radiation output from the
slabs that own them, over the same seam bands and transport as the step's
halo exchange. Radiation is per column, so the forecast is the same word for
word as when each slab computed its halo too. Other radiation schemes, the
sequential step mode and one card compute the whole window as before. A slab
that fails releases the others from the meeting at once and its own error is
reported; a slab that has not reached the meeting after 900 s stops the run
with a refusal instead of holding the others.

## Gates

`python -m tilestream.ranks_gate` runs the cross-card gates: `gate` (identity
against the unsplit domain over grids, step modes and rungs), `controls` (each
a deliberate fault that must change the answer), `loop` (the real adaptive
driver), `transport` and `bench`. `bench --devices A --devices B` measures the
split on cards A and B against card A alone; without `--devices` both slabs
share card 0, which measures what the split itself costs. The wrong-card
control hands every slab the first card's cached device tables, allocated from
the first card's stream-ordered memory pool, which no other card can read even
after CuPy turns peer access on by itself. On two cards it must stop on a CUDA
error or change the answer; on one card it must leave the answer unchanged,
which shows the rebinding alone changes nothing. It runs in a child process
because that error poisons its process.

## Ensembles

An ensemble whose file carries `[devices]` runs its members one after another,
each split over the table's cards, under `woof run`, `woof go` and
`woof ensemble` alike. The run leases those cards once for all its members.
Members that each fit on one card do not need the table: without it they run
side by side on every card.

## Refusals

`[tiles] mode = "auto"` beside `count > 1` streams nothing: each card holds its own
part, one line says so, and a part that does not fit its card is refused with the
figures before the download. `mode = "on"` beside `count > 1` is refused, because a
domain streams on one card or is held whole by several. Per-domain `devices` tables
and routes without the ranked builder (the legacy `woof run` case path) are
refused before a silent one-card allocation can occur. Nonexistent card ids are refused
before rank allocation and at the download door's probe. An interior too narrow
for the halo or boundary frame is refused because it cannot serve a seam from a
unique owned interior.

## Downscaled children

`woof downscale` splits its child (experimental, off by default, 3.0.10):
`--devices N` puts the child on cards 0 to N-1, or a `[devices]` table in
`--child-config` names `count`, `ids`, `grid` and `transport`. The child is
built whole on the first card, as without a split, then copied once into a
pinned host store and stepped as slabs on the ranked road, with its own
archived-parent forcing windowed per slab on the child's clock. Frames,
health and checkpoints read the child back from the store. A split beside
`--tiles` or `[tiles]` is refused, and so is physics the slabs cannot build.
Because the whole child is built on the first card, that card must hold it
once; the split spreads the stepping, not the build.

## Several machines (experimental)

`[devices] hosts` (or `--hosts` on `woof go`, `woof sim` and the forecast
runner) puts the ranks of one split domain on several machines. It is off
unless given; without it a split runs on one machine exactly as before.

```toml
[devices]
count = 16
hosts = "hostA:0-7,hostB:0-7"
```

```sh
woof go hrrr_v4_gsd41.toml --hosts hostA:0-7,hostB:0-7 ...
```

- One rank per card listed. Ranks are dealt in rank order (row-major over the
  slab grid): the first host's cards take the first ranks. `count` must equal
  the cards listed; `ids` is not given. A card may appear once per host.
- The command runs on the first host. Every other host is started with `ssh`
  running the same forecast command, so each host needs the same installation,
  the same prepared inputs and the same paths, and must accept `ssh` from the
  first host without a password. `WOOF_MULTIHOST_SSH` replaces the `ssh`
  command (for example a script that starts the host inside a card queue; it is
  called as `SCRIPT HOST COMMAND`). The other hosts meet the first at its
  address on the route to the second host (an ssh alias is resolved as ssh
  resolves it); `WOOF_MULTIHOST_ADDRESS` names that address instead, and
  `WOOF_MULTIHOST_TIMEOUT` (seconds, default 3600) bounds the wait for them. A host named `local<N>` is a virtual host:
  another process on the first machine whose halos still take NCCL's network
  path. That is how the cross-machine code is proven without a second machine.
- Every host needs NCCL: `pip install nvidia-nccl-cu13` (CUDA 13 builds) or
  `nvidia-nccl-cu12`, or `WOOF_NCCL_LIBRARY=/path/libnccl.so.2`. NCCL is loaded
  at run time and is not shipped. `NCCL_SOCKET_IFNAME` names the network
  interface when a host has several (`NCCL_DEBUG=INFO` shows the transport:
  `NET/Socket` is TCP, `NET/IB` or `NET/Libfabric` the fast fabric). On AWS EFA,
  put the aws-ofi-nccl plugin on `LD_LIBRARY_PATH` and set `FI_PROVIDER=efa`.
- `GPUWM_*`, `NCCL_*`, `PYTHON*`, `OMP_*`, `CUPY_*` and `FI_*` variables are
  passed to the other hosts (names containing TOKEN, KEY, SECRET or PASSWORD are
  not).

What crosses machines. Each host builds the same pinned host store and the
same boundary tables from its own copy of the inputs and builds and steps only
its own ranks. A seam between two hosts keeps the packed band a one-machine
seam copies between cards, and moves it with NCCL send and receive: after every
step, between Runge-Kutta stages, and in the radiation call. When a rank's
interior lands in the host store (history frames, drains, checkpoints), every
host sends the windows its ranks wrote, so every host's store is the store one
machine holds. A history frame's windows cross on a thread of their own, both
ways at once, while the model steps on; the frame's writer waits for them. The WRF CFL fold of the adaptive clock, the stability fold and
the radiation agreement read every rank on every host. Each host admits memory
for its own ranks on its own cards. The first host writes the run's files; each
other host writes the same files into `<outdir>.multihost/host<N>/`, which must
equal the first host's word for word. To resume, pass the first host's
checkpoint; each other host resumes from its own copy beside it.

A host that reaches a different operation than the first host stops the run
rather than mixing bytes, and a host that exits stops the others.

Not built on several machines: nested trees, fire (`ifire`), chemistry,
stochastic perturbation, and the sequential step mode; each is refused by name.

Proven on two machines (record `arwen-multihost`); this page publishes no
timing from several machines.

## Byte identity gate

The required contract is identical wrfout bytes, restart bytes, and canonical
state digests from the same prepared case on the same card. The release gate must
compare complete files by SHA256 and carriers bit for bit. CPU front-door tests
prove table transport, default authority bytes, fingerprints, restart exemptions,
and admission arithmetic. They do not prove forecast byte identity.

The one-card proof configuration exercises the split without a second card:

```toml
[devices]
count = 2
ids = [0, 0]
```

It buys no memory capacity: both rank prices are added on card 0. With no table,
authority bytes, fingerprints, and plans retain the base behavior, and
`tests/test_devices_door.py` holds that front-door contract.
