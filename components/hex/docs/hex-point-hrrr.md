# A fine hex core at any CONUS point, from HRRR

`woof hex regional` builds and culls the mesh, fetches HRRR, writes the
intermediates, initial state and hourly boundaries, checks the regional
contract, runs the forecast and invokes the products door:

```sh
woof hex regional --point LAT,LON --fine-dx-m 937.5 --radius-km 100 \
    --source hrrr --cycle YYYY-MM-DDTHH --hours 3 --work-dir RUN \
    --geog /path/to/WPS_GEOG
```

With no `--source` the start is HRRR where HRRR's grid holds the whole region, HRRR inside its grid with GFS outside it
where only the region's edges leave the grid, and GFS everywhere else; one line says
which. A run that goes past the last hour of its HRRR (or RRFS) cycle takes its edges from GFS, and the plan prints that
GFS cycle. `--source` and `--boundary-source` name either one outright.

`--radius-km` is how far the full spacing reaches; the maps end at a line about 1.36 times that far from the point, and outside
it there is no forecast ([how to choose the radius](manual/02-quickstart.md#25-a-regional-forecast)).

The forecast runs the `convection_permitting` suite by default. Add
`--physics-suite hrrrv5` to run NOAA's hrrrv5 suite.

A region runs MPAS-A's 55 levels to 30 km (`tc55-v1`, 47 m thick at the ground, 14 levels below 2 km); a region cut
from a parent takes the parent's grid, and hrrrv5 builds its start on its producer's own 59 levels.
`--vertical-spec l59-v1` (experimental) gives 59 levels to the same lid with HRRRv5's own lowest 40 layers: 18 m at
the ground, so the first wind and temperature sit 9 m up, with 23 levels below 2 km. On a snow-covered New York night
(HRRR 3 Feb 2026 00Z, 3 km, default physics, 12 h, 59 to 61 stations an hour) it made the night colder than the 55
levels: 2 m temperature bias -1.30 C against -0.22, mean miss 3.16 against 2.82, 10 m wind bias +0.93 against +0.82 m/s;
by 12Z it was the closer of the two (miss 2.66 against 2.84). The 12 hours took 1,158 s against 1,105 s, the two
sharing one card.

A 3 km region runs 20 s, NOAA's step and the zoom globe's, where the cut's own shortest edge holds it (hrrrv5's
deck step under the cut's limit; `convection_permitting`'s 20 s with a tenth of room under it: a cut about Oklahoma
City, shortest edge 2,443 m, has a limit of 22.7 s). Any other cut, and a physics namelist, runs the step the mesh
admits on its own shortest edge (`--dt row`, 18 s on a 3 km region). `mesh-plan --point` and the mesh stage print
the step the forecast runs. The run's log, events and closing line name its shape
from the spacing it builds (`point-3000m` for `--fine-dx-m 3000`); the receipt
keeps the table row under `row`. Soundings and meteograms are branded from the
run's records, init source included
(`WOOF Hex · Region 3 km · Init HRRR 8 Dec 2026 17Z`). Their
headline names the spacing of the cells the maps draw, the region's interior
and not its boundary rings, by the maps' rule, finest first (`hex 3-6.9 km`
beside the maps' `Core zoom 3-6.9 km` on a 3 km region with a 280 km core);
wind barbs stop at the region's rim with the shading; and the maps of an
`add-nest` nest carry `hex` and `source: hex 0.7.6 WOOF-ArWen nest`.

The mesh's land is made on your machine from the WPS geography: soil types from SoilGrids and deep soil temperature
from ERA5, where NCAR's static files use STATSGO/FAO and ISLSCP-I. The deep soil starts about 2 C warmer over land
than with NCAR's file ([the two sets side by side](manual/04-meshes-and-static.md#44-the-geographical-data-the-static-is-built-from));
the run's first lines name both sets.

The door passes its mesh registry and contract evidence internally. There is
no environment variable to set by hand. `RUN/regional-receipt.json` records
start, finish, wall time and outcome for every stage, the mesh and product
counts; a run done one `--stage` at a time adds each stage to the same receipt and lists each
invocation. Preparation stages can reuse their files; the forecast destination
must be fresh. `--card` selects a measured sizing row when supplied.

The source is a `limited_area` row in `data/init-sources.v1.json`; run shapes
are `limited_area` rows in `data/countries.v1.json`. A new configuration class
earns its runtime mint through two independent strict dry forecasts with
finite, byte-identical fields, then runs the contract deck on its own rings.
Each mint samples up to 15 complete steps within the requested forecast
window. A one-hour forecast at 600 s therefore mints six steps; both receipts
record that window and must contain all six fields at every step, including
the initial state. It does not require parent boundaries past the forecast.
This is a reproducibility check, not a weather-skill certificate.

Two runs of 21 December 2026, on one 96 GB card of a shared machine, with a build of 0.8.0 before its release and woof
3.0.19. Nothing was set beyond the lines below:

| | 937.5 m, radius 100 km | 3 km, radius 200 km |
|---|---:|---:|
| Command | `--point 36.5,-97.5 --cycle 2024-05-06T18 --hours 3` | `--point 37.0,-97.5 --fine-dx-m 3000 --radius-km 200 --cycle 2026-12-20T12 --hours 6` |
| Cells, 55 levels | 57,940 | 25,456 |
| Mesh and its land | 249 s | 191 s |
| HRRR hours, start and boundaries | 64 s | 111 s |
| Forecast | 809 s | 294 s |
| Maps | 45 s, 337 maps | 34 s, 677 maps |
| Command to last map | 19.5 min | 10.5 min |
| Card memory held | 12,442 MiB, and 16,926 MiB for 90 s near the start | 8,410 MiB |
| Work folder | 10.3 GiB, 5.6 of it HRRR files | 15.0 GiB, 11.9 of it HRRR files |

The work arrays grow with the card, so a smaller card holds less.

The component doors remain available for inspecting each stage. `--spec`
hands the generator an authored spec unchanged; `--point` writes one and
records it. Their mesh and HRRR mechanics follow.

## Run one regional domain across cards on one host (experimental)

The regional door uses one card by default. To split a domain, pass
`--devices` with a comma-separated list of distinct CUDA device ordinals.
`--samehost-devices` is an alias. If you set `CUDA_VISIBLE_DEVICES`, number
the remaining cards from zero in the order in that mask. Choose the cards
explicitly. Each selected card holds one rank, and the memory check uses
that card's own free memory.
Hex partitions the regional grid, keeps the stencil halos and lateral
boundary data each rank needs, and writes history for the assembled domain.
On Linux, the default executor starts one process per distinct card. See
[same-host ranks](manual/12-same-host-ranks.md) for executor and transport
settings.

On the Kentucky test host, a same-process `cudaMemcpyPeer` test over
NVLink measured 129.3 GB/s for a verified 1 GiB copy while the cards were
busy. Hex's native CUDA IPC check declined the host's IOMMU configuration.
In the initial strict forecast, a failed startup byte check disabled NCCL
peer-to-peer transfers, so the ranks exchanged halos through host memory.
[In-process copy receipt](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-host-inprocess-peer.json)

Later isolated probes verified that NCCL can transfer bytes directly between
the two process ranks on this host. They reproduced a race in the original
startup byte check and passed when the test ordered the buffer initialization
and copy on the same CUDA stream. Check the reported transport before
comparing speed.

`--samehost-ranks threads` keeps the ranks in one process. In a diagnostic
on the 329,362-cell Kentucky HRRRv5 mesh, the two-card threaded forecast with
peer copies took a median 0.300 s per steady step without radiation. The
single-card run on the same mesh took 0.540 s. The two-card arm was profiled.
The comparison reflects both the split and its transport.
[Threaded run and reference](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r277-threads.json)

On the 381 km Kentucky core, two 80 GB cards advanced steady steps without
radiation 2.02× as fast as one. The larger 382 km core completed the
measured window on two cards. The live check refused that core on one
card with the zero margin used for the comparison.
[Kentucky timings and memory measurements](benchmark-ledger.md#kentucky-regional-scaling-and-capacity)

### Kentucky from HRRR

Install woof hex and stage the geography as in the
[quickstart](manual/02-quickstart.md). `GPUWM_WPS_GEOG` below is the
directory the geography is in; leave `--geog` out when `woof fetch-geog`
staged it.

The plan below prices the Kentucky disk on the `h100-80gb` profile.
Read the row for the suite you intend to run. The MiB entries estimate peak
memory on the largest rank's card, and `(no)` means the required free memory
with headroom exceeds that profile's budget. The fewest cards that fit can
fall between the displayed counts.
Each card of every row, one card or several, is priced against the free memory the
forecast door read on an idle card of that class where one was recorded (15,610.5 MiB
on a 16 GB card), else the nameplate; the plan's memory line names the budget and its basis.

```bash
woof hex mesh-plan --point 37.67,-84.11 --fine-dx-m 1000 --radius-km 250 \
  --card h100-80gb --physics-suite hrrrv5 --plan-only
```

The `hrrrv5` row estimates 65,054 MiB on one card and 29,676 MiB per card
with two. The plan says one 80 GB card fits this request. The example splits the
domain across two. At launch, the forecast checks the actual partitions and
reads each selected card's free memory. For this grid the launch check
asked for about 32,239 MiB free per card with margin. See
[capacity planning](manual/04-meshes-and-static.md#46-capacity-planning-by-card)
for how estimates and admission relate.

```bash
woof hex regional --point 37.67,-84.11 --fine-dx-m 1000 --radius-km 250 \
  --source hrrr --cycle 2026-12-03T06 --hours 1 --history-every-minutes 60 \
  --geog "$GPUWM_WPS_GEOG" --work-dir kentucky --devices 0,1 \
  --physics-suite hrrrv5 --no-products

woof hex render \
  --history kentucky/forecast/*history.2026-12-03_07.00.00.nc \
  --mesh kentucky/mesh/point-n37.67w84.11-1000m-r250km-cull.grid.nc \
  --init kentucky/init/init.nc --simulation-start 2026-12-03_06:00:00 \
  --products 2m_dewpoint,2m_temperature_10m_winds --out kentucky-maps
```

Open the dewpoint and surface temperature and wind PNGs under
`kentucky-maps/mesh/`. The regional stage receipt is
`kentucky/regional-receipt.json`. The forecast's per-card admission and rank
launch receipts are in `kentucky/forecast/`.

The regional door preserves the selected suite when extra forecast arguments
are supplied. For an LES dynamics argument it also supplies
`config_pbl_scheme=off`, `config_convection_scheme=off`, and
`config_gwdo_scheme=off`, unless those keys were explicitly supplied. The
generated `mesh-rows.json` is updated after init from that init's own
`nVertLevels` and `nSoilLevels`. A limited-area row with four soil levels is
refused by `mynn_ruc_gsl_column`; use a nine-soil producer row such as
`hrrrv5`, or a four-soil MPAS/Noah route.

In the Kentucky replay, both ranks completed 600 steps over NCCL.
The assembled history advanced to 07:00 UTC and the renderer wrote both
maps. The replay reused prepared mesh, initial and boundary data.
[Walkthrough receipt](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-walkthrough.json)

If a selected card has too little free memory, the forecast stops before
constructing the rank stacks, exits with status `2` and writes
`device-memory-admission.json`. The message names the card, what its ranks
need including halos and margin, what is free, and the cards the split fits.

Rerun the forecast when the selected cards have the reported free memory,
or select a different set of cards. The work directory keeps the completed
preparation stages.

### Small disks

On the Kentucky host, the shared WPS geography used by HRRRv5 statics
occupied about 43 GiB. A region started from HRRR downloads about 0.5 GB
for each hour. Each file is kept once: a boundary hour's download goes as soon
as its `MET:*` intermediate is written, and the start hour's stays under
`met/fetch`. (Up to 0.7.13 every hour was kept three times.) After the init and
boundary files are written, `met/fetch` and `met/native` can go too. The
`MET:*` intermediates rebuild the initial state.
`WOOF_HEX_PREP_CACHE` selects the host preparation cache directory.
The default cap is 48 GiB. Before storing an entry, the cache evicts old
entries as needed to leave 10 GiB of the filesystem free, whatever its size.
If eviction cannot make enough room, preparation continues without storing
that entry on disk, and the run prints one line naming the folder, the free
space and how much more to free.
`WOOF_HEX_PREP_CACHE_MAX_GB` sets an explicit size policy in place of
the default reserve. Put the cache on a filesystem with room for
the prepared inputs you want to reuse.

### Strict numerics and large-eddy runs

The strict comparison starts from the same grid, initial state, boundary
files and physics settings on each arm. It compares the split forecast's
owned fields in whole-domain order with a single-card reference, including
the lateral boundary zone. See
[the strict check](manual/12-same-host-ranks.md#strict-regional-identity)
for the rerun and comparison scope.

Large-eddy dissipation uses the MPAS-physics route. In the regional command,
replace the HRRRv5 suite argument with
`--physics-backend mpasphys` and
`--physics-suite convection_permitting`. Set the LES model
with a forecast argument such as
`--physics config_les_model=prognostic_1.5_order`.
The regional `hrrrv5` route refuses LES settings. Set
`--physics config_les_surface=varying` and
`--physics config_mix_scalars=true` for the tested
prognostic setup. Add `--forecast-arg=--numerics=strict` for the identity
check. On the 1 km Kentucky disk, both strict runs completed
50 six-second steps. The single-card and two-card forecasts matched bit
for bit in all 129 history and 119 diagnostic arrays at each of
06:00 and 06:05 UTC. The two ranks used NCCL.
[Prognostic LES comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-les-strict.json)

A separate strict pair with `config_les_model=3d_smagorinsky` and the same
surface and scalar settings also completed 50 steps on one and two
cards. All 496 saved arrays matched across the initial and five-minute
frames. Both split ranks used NCCL and passed its startup peer test.
[Smagorinsky LES comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-smag-strict.json)

Both configurations need the LES fixes. With varying surface fluxes and
scalar mixing, the published 0.7.0 wheel stopped at the first integration
step for both closures. The one-card runs hit a scalar-array shape error,
fixed in 0.7.1. The split runs hit a surface-friction array shape error when
copying between owned cells and the local array with halos, fixed in 0.7.4.

## `mesh-plan --point`: the ladder is data

The spec is a pure function of six numbers (`woof.hex.mesh_point.ladder_spec`):
the point, the fine spacing, the core radius, the global background, the ramp
factor and the ring factor. It is the registered `v0.9.120.110533` recipe
restated -- nested caps on a 120 km background, each rung halving the spacing,
each ramp eighteen times its own spacing, each cap three ramps of the next
finer rung outside it -- and at 35.0 N 97.0 W, 937.5 m, 100 km it reproduces
the spec of record to the digit (tested). Moving the core moves the centre of
every cap and nothing else.

The default geometry builds every spacing as asked: 900 m gives 900 m. The older one (`--geometry 1`), which
the two paragraphs above describe, halves its spacing from ring to ring. There a fine spacing that is not a rung
is refused, naming the rungs on either side, because its generator snaps a request onto the nearest
rung ALWAYS FINER: a 900 m request would silently build 468.75 m and cost four
times the cells the card was priced for.

The plan prices two things and admits on the second, exactly as the swath
layer does:

- the GLOBAL parent, through the generator's own `--dry-run` with the gates a
  build applies (`woof.hex.swath.sizing`);
- the limited-area CULL, an area integral over the ladder's own spacing
  profile at the generator's attained fine spacing (`basis: area_integral`,
  a bound the cull receipt replaces with the count), priced on the admission
  surface's limited-area row for the named card with that row's own margin
  (`woof.hex.device_admission`). The verdict names the cells the card holds
  and the largest core radius that fits at this spacing and pad.

`--card` is a row in `woof.hex.mesh_point.CARD_ALIASES` joined to a measured
row of the admission surface; a card nobody measured is refused rather than
given another card's number.

## `--generate`: build, admit, register, cull

With `--generate` the door builds the pair (`rw_mpas_mesh`, then
`rw_mpas_static` -- the static builder joins the engine ladder as
`woof.hex.engines.STATIC`), measures the pair's own admissions before
registering anything (dual edges, cell coordination, Courant at the largest
anchored timestep the mesh's own `min(dcEdge)` admits), writes the RUNTIME ROW,
cuts the cull at the shipped 1.35x pad, admits and registers that too, and
with `--vertical-spec` mints the parent's native-free vertical artifact and
culls it.

**Why the vertical is minted on the parent and culled.** `woof hex init`
refuses a limited-area grid in native-free mode, correctly: the closed-sphere
vertical authority does not invent exterior state. A global init needs global
meteorology and HRRR covers only its own domain. Minting the vertical on the
GLOBAL parent (grid + static + spec, no meteorology) and culling the artifact
with the same region as the grid and static gives the cull a vertical that IS
the parent's, cell for cell; the culled artifact is then handed to
`woof hex init --capsule/--reference` with the regional intermediate.

The receipt is `<stem>.point-generate.json` (`gpuwm-hex.point-generate/v1`)
and its `next` list is the rest of the chain with every path filled in.

## Runtime rows: `mesh-rows.json` beside the mesh

`woof hex forecast` resolves `--mesh` against `woof/hex/drivers/mpas_mesh_binding.py`
and refuses a name it does not hold. A mesh generated at an arbitrary point
cannot be a row in that file, and a checkout edit per point would be the
hand-written-row-per-swath defect the cascade retired. `woof.hex.mesh_rows`
is the answer: the door writes a `gpuwm-hex.mesh-rows/v1` document beside the
mesh, and the registry module applies it -- before the cascade rows, so a
cascade may cull a generated parent -- when `$WOOF_HEX_MESH_ROWS` names it,
returning the mapping unchanged on every ordinary run.

What a registry row buys is kept: the bytes are pinned by count and SHA-256
and re-hashed at bind; Courant, dual-edge, cell-coordination and regional
admissions are measurements of the files at bind; the timestep is refused
unless an anchor covers the configuration; the regional opener re-measures
the class key and requires a contract deck on THESE rings. What stands in for
a person reading the row is the door's own admission pass, recorded in the
row. Refused by name: a runtime row that shadows a shipped row; a cull row
whose parent is neither in the file nor registered; a row whose bytes moved;
a cull row with no `lbc_source`; a document of another schema.

## `intermediate`: HRRR onto the lat-lon record the engines read

The gap, measured in `components/hex/docs/source-matrix.md`: the engine's intermediate writer
refuses to mint a projected grid as `iproj 0`, and `rw_mpas_init` /
`rw_mpas_lbc` invert projection code 0 only. This door resamples the
projected product onto a regular 0.025-degree lat-lon box over the cull (cut
radius plus the boundary halo plus a 30 km margin) and writes the WPS
version-5 records the engines already read. Everything with numbers in it is
the engine's own, driven, not re-implemented:

- decode: `hrrr_grib2_bridge`, resolved through `woof.bridges`, over the
  `wrfnat` + soil pair `woof fetch --source hrrr` writes, on its
  `--series-workers` route (`HOUR<TAB>WRFNAT<TAB>SOIL` rows), into the native
  window `woof.ingest.hrrr` maps;
- regrid: the engine's projected-source plan (`_ProjectedCpuPlan`, WPS's
  overlapping-parabolic operator with FP64 donor selection, on the engine's
  CPU bridge), aimed at the lat-lon target; winds rotated to the earth basis
  on the source grid with the engine's own rotation first, because an
  `iproj 0` record is earth-relative by definition;
- soil: the engine's node-to-Noah-layer interpolation over its own HRRR
  depth nodes, moved by nearest neighbour;
- write: the inverse of this tree's own frozen reader
  (`woof.hex.wps_intermediate`); every file is read back through that reader
  before the receipt is signed, and a slab carrying a non-finite value is
  refused.

Fifty hybrid levels are carried as level-indexed slabs with the 3-D
`PRESSURE` beside them (the init engine's model-level branch, the ERA5-ML
convention), plus the 200100.0 surface level, so `--nfglevels 51
--nfgsoillevels 4 --use-spechumd yes --extrap-airtemp constant`. HRRR's cloud
water, rain, ice, snow and graupel, and its numbers of them, are carried too,
and the start and every boundary hour take them.

### What hour zero holds

A region started from HRRR has HRRR's storms on its hour 0 map:

![Composite reflectivity over western Iowa at hour 0 of a 3 km region started from HRRR, 21 May 2024 12 UTC](img/0.7/hrrr-start-radar.png)

This is the start itself, before the first step: 3 km cells within 120 km of 41.5 N 94.5 W, HRRR of 21 May 2024 12 UTC,
woof hex 0.8.0 with nothing set for the water. Outside the circle there is no mesh. What a start holds depends on the
source, and every boundary hour carries the same species as the start:

| Source | Cloud and precipitation at hour 0 |
|---|---|
| `hrrr`, `rrfs` | cloud water, rain, ice, snow and graupel, with their numbers |
| `gfs` | cloud water, ice, rain, snow and graupel |
| `rrfs-ens` (a REFS member over CONUS) | the deterministic RRFS's of the same cycle and lead; NOAA publishes none for a member |
| `hafs-a`, `hafs-b` | cloud water, rain, ice, snow and graupel |
| `ifs`, `ifs-ens` | cloud water, cloud ice and rain, placed from ECMWF's column totals (0.8.0) |
| `icon`, `icon-eu`, `icon-d2` | cloud water, cloud ice, rain and snow, placed from DWD's column totals (0.8.0) |
| `era5` | cloud water and cloud ice (0.8.0); `era5-cds` has rain and snow too |
| `gefs` | cloud water |
| `aifs`, `aifs-ens` | none: cloud and rain form over the first hours |

Water that a source carries is used unless the start names `--first-guess-hydrometeors no` or `--numerics strict`. The
forecast's first lines (`START SETTING ...`) say what its own start holds.

The source is a ROW (`woof.hex.hrrr_intermediate.SOURCE_ROWS`): decoder key,
loader module, file names, field map, soil nodes, level count. Nothing below
the table branches on the string `hrrr` (tested); a second projected source
with an engine decoder and loader is a second row.

## `lbc`: one boundary file per intermediate valid time

`rw_mpas_lbc` on its wps-intermediate route over the hourly intermediates,
each admitted by the valid time in its own header, never its file name. A
series that does not cover `--start-time..--stop-time` at both ends, or that
is unevenly spaced, is refused by name: a boundary series with a missing end
freezes the boundary there without saying so.

The binary resolves through the engine ladder (`woof.hex.engines.LBC`):
`--lbc-exe`, `$WOOF_HEX_RW_MPAS_LBC`, `$RW_MPAS_LBC`, `$WOOF_RW_MPAS_LBC`,
woof's bridge directories (`libexec/bridges` beside the installed package and
`~/.woof/bridges`, where `woof fetch-bridges` stages the pinned engine's
bundle, which carries it), then `PATH`. `woof hex doctor` reports it beside the other
engines.

A run of several days can be held to its driving model above the boundary layer with `--nudge spectral`, which reads these
same files over the whole mesh: [nudging](nudging.md).

## The init carries its own clock

`rw_mpas_init` writes the init's global attributes by copying the
capsule's and does not stamp `config_start_time` itself. A native capsule
carries it from its namelist; the constructed route writes it into the
vertical artifact; the vertical `--generate` culls at mesh time is minted
before any start time exists and carries neither. The forecast driver
asserts `--start-time` against that attribute and refuses an init without
one, so the first point cull reached the card, spent seven minutes on the
contract deck, and stopped at the forecast opener. `woof hex init` now
stamps every run declaration the capsule copy left absent
(`woof.hex.init_door.stamp_run_declarations`, the same nine `config_*`
attributes the constructed route writes, encoded by the one encoder both
share) and records `run_declarations.stamped` and
`run_declarations.already_present` in the init receipt. Attributes the
capsule carried are left byte for byte, so the native x4 route is untouched;
a carried clock that disagrees with `--start-time` is reported on stderr and
left for the forecast door's own refusal, because the cascade's delayed
start moves it on purpose.

## The same-ladder class band

The regional forecast opener measures a class key off the run (zone width,
column count, finest edge, timestep, kernel set) and refuses a configuration
no forecast mint covers. Until 0.3.0 the finest edge compared exact to the
millimetre, which was protection against a printed number, not real drift: two
culls of one parent carry `min(dcEdge)` in identical bits. A parent generated
at another point from the same ladder spec delivers the same rung and a finest
edge that differs by relaxation noise, so the two sub-kilometre classes
(`graded-869m-dt5-z7`, `graded-711m-dt5-z7`) now declare a five per cent band
(`SAME_LADDER_FINEST_EDGE_BAND`), which cannot reach from one to the other
(18 % apart) and which the Courant admission re-measures against the cull's
own `dcEdge` regardless. Exact matches are tried first. The contract deck on
the cull's own rings is still required and still run; nothing about the
geometry half is relaxed.

## The forecast presets

`woof hex forecast --preset NAME` selects a row of `woof.hex.forecast_preset`. `reference` is the default: the surface
layer, the land surface and the boundary layer are called every model step. `fast` holds them for up to 30 s between calls
(six steps of 5 s; every step where the step is 20 s or longer). On four 3-hour forecasts of September 2026 `fast` took
about 6 per cent less time per step and scored worse near the ground: 10 m wind on every case, 2 m temperature and
dewpoint on three of four. An explicit `--pbl-cadence` wins over the preset, and the receipt's `configuration.preset` and
`pbl_cadence_source` say which decided.

The tables behind this, and the other performance measurements of September 2026 (the first 937.5 m run, the
surface/PBL cadence, the step's host path, the element-parallel kernels), are in
[regional measurements, September 2026](regional-measurements-2026-09.md).

## Regional memory options

A region that does not fit a card is not helped by a switch. What saves memory is on by itself
([manual, 6.2](manual/06-forecast.md#62-will-it-fit-the-admission-gate-and---preflight)): the other idle cards of the
machine, the default speed path stepping back, narrower radiation batches on a card with little to spare, and history frames that
go straight to the computer's memory. The refusal names the largest region that fits.

The four switches below move small fields to the computer's memory. They are off by default because an upload at every
use costs more than they free:

| Switch | What stays in the computer's memory | What it frees on the card |
| --- | --- | --- |
| `WOOF_HEX_LBC_HOST_GEOMETRY=1` | the geometry the boundary fields are derived with, uploaded at each boundary time | about 3 MiB for a 129,000-cell region |
| `WOOF_HEX_LBC_HOST_FIELDS=1` | the current interval's uncoupled boundary fields and edge density, uploaded for the next | about 31 MiB for the same region |
| `WOOF_HEX_RRTMG_SW_HOST_TABLE=1` | the shortwave coefficients (MPAS suites), uploaded for sunlit batches | about 1 MiB or less |
| `WOOF_HEX_RRTMG_LW_HOST_TABLE=1` | the longwave coefficients and lookup tables (MPAS suites) | about 1 MiB or less |

The boundary figures are counted from the array shapes at 55 levels: only the boundary rings and three rings beside them
are held, about 12,000 of the region's cells. Neither table is among the arrays of 1.1 MiB and more in the memory record
of a 120 km `convection_permitting` hour. `WOOF_HEX_HISTORY_DEVICE_STAGE=0`, which copies a history or restart frame straight to pinned host memory, is
what the default memory policy does.
