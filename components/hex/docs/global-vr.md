# Event-specific global variable resolution

`mesh-plan --global-mesh` sizes the whole sphere. `--point` makes the existing
halving ladder around any centre; `--spec` accepts the generator's authored
resolution spec, including boxes or polygons. Geography comes from
`rw_mpas_static`, and the generated pair is admitted and registered as a
byte-pinned runtime row. No shipped mesh or global-run registry edit is needed.

```sh
woof hex mesh-plan --global-mesh --point LAT,LON \
  --background-km 60 --fine-dx-m 15000 --radius-km 1800 \
  --card 96gb --hours 18 --out plan.json

woof hex mesh-plan --global-mesh --point LAT,LON \
  --background-km 60 --fine-dx-m 15000 --radius-km 1800 \
  --card 96gb --generate --run --source SOURCE --cycle YYYY-MM-DDTHH \
  --hours 18 --history-every-minutes 180 --geog WPS_GEOG --out-dir RUN \
  --region event=region:LAT,LON,5000,3500
```

`SOURCE` is an existing global init-source table row. New sources remain table
work. `--source-table`, `--member` and repeated `--staged` pass through to that
door. No meteorological decode, regrid, init or rendering is implemented here.

To draw a spec by hand first, open `docs/mesh-studio/index.html` (experimental, offline):
it counts cells with the generator's rule and exports the `custom.json` that `--spec`
takes. See [mesh-studio.md](mesh-studio.md).

The default 55-level vertical declaration is the global door's bundled tc55-v1.
The run keeps normal forecast defaults, including fast numerics.

Physics follows the same rule as `woof hex global` (since 0.7.12). A plain
run, one that names no suite, namelist or physics option, from a source with a
`gfs_v17` start (`gfs`, `gfs-rrfs`, `ifs`, `gefs`, `era5`, `icon` and the
others the README lists) runs GFS v17 (`gfs_v17`). A regional or blended
source, local time stepping, or a plan with no `--source` keeps the mesh's
earlier default: `convection_permitting`, with the `hrrr-like-aerosol` profile
on a GFS cold start. The first line names the suite and why, and the exact
words that run the earlier default instead, for example
`--physics-suite convection_permitting --forecast-arg=--physics-profile=hrrr-like-aerosol`.
A named `--physics-suite` always wins. `gfs_v17` needs more card memory than
the earlier default ([gfs-v17.md](gfs-v17.md)); when the plan says it does not
fit, the refusal names the same words.

Under a card queue the door gives its card back when the forecast ends, before
it waits for the live maps of the last hours. Those maps and the products are
drawn on the CPU: every live draw starts with no visible card, so the renderer
fills its rasters on the CPU, and the soundings take the CPU rasteriser
(`GPUWM_SOUNDINGS_RENDERER=cpu`; their Vulkan renderer does not read
`CUDA_VISIBLE_DEVICES`). When a queue was told, the receipt records the
time as `card_given_back_utc`.

The plan includes device admission's predicted peak, its explicit margin,
required free memory and model provenance. Completed whole-run observations in
`data/card-fit-observations.v1.json` also supply a default memory floor for the
same card and level count. The floor never lowers device admission: it retains
the observed footprint below its cell count and scales it by cells above. This
is a conservative single-anchor extrapolation, not a multi-size allocation fit.
The underlying model and observation remain separately visible in the plan. `96gb`, `96gib`, `rtx-pro-6000` and
`96gib-188sm` refer to the actual 188-SM part. The old generator's affine card
table is not used to price the forecast. A derived memory row remains labelled
derived. Runtime scales a measured rate on the same card by cells and steps,
with its reference row and assumptions retained. This is an extrapolation,
not a measured promise about a new mesh or card count.

A suite whose physics state a switch changes is priced in the state the run
will hold, as the forecast and global doors price it: `gfs_v17` in binary32
(its default since 0.7.6, `physics_state.priced_as` `gfs_v17:binary32`), and
in binary64 under `--numerics strict` (on the plan or in `--forecast-arg`),
`GPUWM_WRF_EXACT=1`, `WOOF_HEX_GFS_V17_FAST_DEFAULT=0`, `GPUWM_FWD_SPEED=0` or
`WOOF_GFS_V17_FP32_POOL=0`. The `state` line says which, and why.

The plan also names host memory (`host_memory`, and the `host memory` line):
the largest host peak measured runs of the same physics held, what those runs
covered (the whole `--generate --run` command, or the forecast stage alone),
and whether it was measured at the plan's size or scaled by cells from a
smaller run (labelled derived). The measure is the node pool's: the resident
memory of the command's process tree, summed over its processes. A physics with
no measured host peak gets no figure. For example, the 60 km globe with a 30 km
CONUS box (184,939 cells) on convection_permitting + hrrr-like-aerosol (this
door's default up to 0.7.11) held 52,840 MiB for the whole 24 h command;
declare at least that to a pool for that shape.

`RUN/global-vr-receipt.json` is updated atomically at each stage. It includes
the prediction before generation, the prediction using emitted cell count
and admitted timestep, byte digests, the source receipt, exact stage argument
vectors, wall and CPU time, observed thread count and per-stage process VRAM.
`predicted_vs_measured` compares forecast measurements with the prediction.
Logs and 1-second telemetry CSVs are under `RUN/logs/`. Process VRAM includes
only the stage's process group, so other tenants are excluded. Sampled peaks
can miss subsecond allocations. Missing GPU telemetry stays null.

Failures retain a failed receipt and log path. Existing run directories are
refused to preserve evidence. Cancellation terminates the stage process group.
The normal forecast door rechecks the generated row and actual free memory
at launch. Completed forecasts call the existing Rust products door, including
global and regional views. Generating a mesh earns no forecast-skill claim.

The shipped observation includes a completed 216,189-cell, 55-level, 18-hour
60/30/15 km global run on the 188-SM PRO 6000. Its sampled process peak was
25,272 MiB; the original allocation model predicted 15,279.989 MiB. At that
shape the default floor plus the existing margin requires 28,475.2 MiB, so a
24,000 MiB budget now fails the fit check. Other sizes remain extrapolations.
The original receipt retains both the prediction error and the measured wall;
shared-card wall time is not an isolated speed benchmark.
