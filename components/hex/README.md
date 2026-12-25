# woof hex

woof hex runs the MPAS-Atmosphere dynamical core and weather physics on NVIDIA GPUs. `woof hex global` forecasts the globe from a GFS, IFS or other analysis; `woof hex regional` forecasts a region at 3 km or finer from the HRRR, or from a global model anywhere in the world. Both fetch the analysis, run the forecast and draw the maps with one command.

## Install

You need Linux x86-64, Python 3.11 or newer, and an NVIDIA card with 10 GB of memory or more and a driver for CUDA 12 or newer. Windows: [WSL2](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/manual/02-quickstart.md) is the tested route. When PyPI lists a win_amd64 wheel for this release, `pip install recast-woof` on Windows installs it: one card in one process; the differentiable engine and mesh division run on Linux.

```sh
python3 -m venv hexgpu   # on Debian and Ubuntu, first: sudo apt install python3-venv
. hexgpu/bin/activate
python -m pip install "recast-woof[gpu]"
woof hex physics-resources fetch
woof fetch-geog
woof hex doctor
```

`woof hex doctor` opens with `READY`, or with the one command that is still missing.

## First forecast

One hour on the 120 km globe with GFS v17 physics, on a card with 16 GB or more:

```sh
woof hex global --row global-120km \
    --cycle 2026-11-30T12 --hours 1 --history-every-minutes 60 \
    --work-dir quickstart --physics-suite gfs_v17 \
    --skip score --skip export
```

On a 10 or 12 GB card, `--row global-240km` in its place runs the 240 km globe.

The first run also downloads what the forecast reads: the GFS analysis of the start, two months of NOAA's aerosol climatology and the tables of the TEMPO microphysics, about 3.6 GB in all. Later runs fetch only what they lack, such as the analysis of a new start.

The last line of the run names the page with all its maps. One of them, `hex121km_north-america_freezing_level_f001.png`, maps the freezing level over North America at 13 UTC, one hour after the start. The hourly NetCDF fields are in `quickstart/forecast/`, and `quickstart/global-receipt.json` has the outcome of each stage. [Example run receipt](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/img/0.7/freezing-level.receipt.json)

![Freezing level over North America at forecast hour one](https://raw.githubusercontent.com/recastsystems/gpuwm-hex/v0.8.0/tree/docs/img/0.7/freezing-level-f001.png)

A region of 200 km radius at 3 km over Iowa, from the HRRR of 21 May 2024, a day of storms:

```sh
woof hex regional --point 41.5,-94 --fine-dx-m 3000 --radius-km 200 \
    --cycle 2024-05-21T18 --hours 6 --work-dir region
```

It needs the geography of `woof fetch-geog`. Outside the contiguous United States name another source, `--source gfs` for anywhere. A region takes the idle cards that pay for themselves; `--devices 0,1` names them. `--members 1-4` runs four members with random physics from the same start and draws their mean, spread and chances. A run stopped with Ctrl-C goes on with the same command, or with `woof hex resume region`. [Regional forecasts](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/hex-point-hrrr.md), [regional ensembles](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/regional-ensemble.md)

A fine region that moves with a storm is one command too, `woof hex moving follow --storm 2024279N21265 --cycle 2024-10-09T12 --hours 48 --out milton`. [Moving regions](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/moving-nest.md)

A globe with one fine area, 3 km around a point and coarser everywhere else, so nothing comes in through an edge:

```sh
woof hex zoom --point 35.5,-97.5 --work-dir zoom
```

It starts from the newest analysis that covers the place, runs a day and draws the maps; `--stage plan` prints the size, the memory and the time first. [Zoom globes](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/global-vr.md)

## Which card runs what

| Forecast | Card memory it asks for | Card |
|---|---:|---|
| Globe, 240 km, `gfs_v17` (default) | 7,623 MiB | 10 GB |
| Globe, 120 km, `convection_permitting` | 8,736 MiB | 10 GB |
| Globe, 120 km, `gfs_v17` (default) | 13,112 MiB | 16 GB |
| Globe, 60 km, `convection_permitting` | 20,605 to 24,673 MiB, by card | 24 GB |
| Globe, 60 km, `gfs_v17` (default) | 28,877 MiB | 32 GB |
| Region, 3 km, radius 200 km, `convection_permitting` (default) | 6,164 to 10,533 MiB, by card | 10 GB |
| Region, 937.5 m, radius 100 km, `convection_permitting` (default) | 10,416 to 16,692 MiB, by card | 12 GB |

All at 55 levels on one card. A run asks the card before it downloads anything and says what would fit; `--stage plan` prints the whole plan as JSON and starts nothing. The computer's own memory counts too: with `gfs_v17` the forecast holds about 11 GB of it at 120 km and 18 GB at 60 km, and the command checks it as well. Larger meshes run on several cards of one computer. [What each card is asked for](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/manual/06-forecast.md)

Kernels come ready-made for cards of compute capability 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0 (`nvidia-smi --query-gpu=name,compute_cap --format=csv` prints yours): the first run downloads the one file for its card. Any other card compiles its kernels in its first run, once, and `woof hex doctor` says how long to expect. The files for 7.5, 8.0 and 8.6 are new in this release, and no hex forecast has run from them on such a card yet. [Kernel packs](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/kernel-packs.md)

## What is new

**New in 0.8.0:** forecasts begin closer to their source, with its cloud, rain and snow, and with valleys, ridges, towns, lakes and coasts at their own temperature; over the United States the mountain snow comes from the national snow analysis; every physics suite runs in binary32 by default, as `gfs_v17` has since 0.7.6, and carries repairs that keep heat and water from being made or lost; weather enters a region whole at its edge; ensemble maps show the storms their members made, with maps for snow, gust, CAPE and hail; a region uses the idle cards of the machine by itself; every forecast keeps a checkpoint and goes on from it after a stop; a finished run leaves nothing running, and a forecast is scored only when you ask; a new install, which brings CuPy 14.3, loads the prebuilt kernels again instead of compiling them in its first run. Forecast values change in every suite; `--physics-mode exact` keeps MPAS-A's own answers. On storm days a region spends up to about a tenth more time on moving its water in parts (measured on one 3 km case); `WOOF_HEX_SCALAR_SUBSTEP=0` turns that off. 0.7.14 and 0.7.15 were not released.

[Changes in each release](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/CHANGELOG.md) · [Known issues](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/known-issues.md)

## More about installing

woof hex 0.8.0 requires gpuwm 3.1.0 or later in the 3.x series. It runs on the published gpuwm 3.1.0 (`gpuwm>=3.1.0,<4`). `pip install -U recast-woof` brings it, with its programs and prebuilt kernels. Beside an older woof every forecast command stops at once and prints the line that updates it. The Python import namespace is `woof.hex`.

The packages are about 2.1 GB to download, 1.3 GB of it NVIDIA's own libraries, and take 4.0 GB of disk (gpuwm 3.1.0 with CuPy 14.3 on Python 3.13 and Linux, 24 December 2026); `recast-woof[gpu-cu13]`, for CUDA 13, downloads 1.6 GB and takes 3.3 GB. The three NVIDIA libraries no forecast loads, cuSPARSE, cuSOLVER and cuRAND, are left out. `physics-resources fetch` brings the tables of the MPAS suites and of `hrrrv5`, about 1.3 GB. The default globe, `gfs_v17`, reads the same cloud tables and about 2 GB more, the aerosol climatology of the two months round its start: its first run downloads them before it takes the card and says how far they are, and `woof hex physics-resources fetch --cycle 2026-11-30T12` fetches them beforehand.

`woof fetch-geog` stages terrain, land use and soil, once per computer. A region and a zoom globe need it, because their mesh is made for you; a published global mesh needs it only when the mirror does not serve its ready file (75 MB for 120 km). With an existing geography directory, add `--geog DIR` to the forecast instead. Each GFS start downloads about 0.6 GB more (measured on 20 December 2026).

For derivative runs, use a separate Python 3.14 environment with the CUDA 13 toolchain and install the AD extra there. Installing it on top of `[gpu]` would put two CuPy packages in the same environment.

```sh
python -m pip install "recast-woof[ad-example]"
```

`[ad-example]` holds the CuPy and CUDA library builds the recorded examples replay byte for byte (the default row and the 3 km and 12 km storm cuts). `[ad]` alone brings the derivative commands for windows of your own (the `hrrrv5-any` rows) and installs beside other CUDA 13 packages, woof's `[torch]` included.

## Guides

- [Command options](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/cli-options.md) grouped by subcommand.
- Vertical grids, card sizes, the forward-speed option and checkpoint restarts. [GFS v17 forecasts](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/gfs-v17.md)
- Tangent runs, adjoint tests and gradient maps. [GFS v17 sensitivity](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/gfs-v17-sensitivity.md)
- Terrain and initial conditions, mesh choice and rendering of weather fields. [User manual](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/manual/index.md)
- Input files built from an analysis, and forecast maps. [Initialization](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/init-door.md) · [Product maps](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/products-door.md)
- What a plain `hrrrv5` run changes from NOAA's RRFS v2, and the option that runs NOAA's choices. [hrrrv5 and NOAA](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/hrrrv5-and-noaa.md)
- Regional setup, its default `convection_permitting` suite and the hrrrv5 option. [Regional forecast guide](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/hex-point-hrrr.md)
- Gradients of a forecast: tangent runs, adjoint tests, sensitivities and parameter gradients, what each costs and where they stop. [The differentiable engine](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/README.md) · [Limits](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/LIMITS.md)
- Asking a forecast why it did something (`woof hex ask`, experimental, off by default). [Asking a forecast why](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/hillclimb-investigate.md)
- The hillclimb benchmark: change the 60 km `gfs_v17` forecast and score it the same way every time (experimental). [Hill-climb](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/hillclimb-agents.md) · [The benchmark](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/hillclimb-bench.md)
- Training a learned correction through the forecast with PyTorch (experimental, off by default). [Training](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/TRAINING.md)
- hrrrv5 derivative rows and their measured limits. The installed command `woof hex examples` locates the examples. [hrrrv5 sensitivity reference](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/hrrrv5-reference.md)
- Coupling hex to a dynamic tripolar ocean (`--ocean-mode coupled`, experimental, off by default). [Coupled ocean](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/coupled-ocean.md)
- What is known not to work yet, and where each was measured. [Known issues](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/known-issues.md)
- Which precompiled kernel pack matches which CUDA compiler. [Kernel packs](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/kernel-packs.md)
- Waiting on regional boundaries, checking a globe folder, pairing a source-table run and adding a nest while a run goes. [Other commands](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/other-commands.md)

The bit-for-bit claims against native MPAS-A ([MPAS compatibility](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/mpas-compatibility.md)) hold per host C library: hex evaluates the single-precision geometry maths (`sinf`, `cosf`, `asinf`, `atan2f`, `powf` and related functions) through the host's GNU libm, as the native executable does, and glibc 2.39 and glibc 2.43 round some of them 1 ulp apart (`asinf` and `atan2f` among them), so hex and the reference run on one host and the receipt names its glibc.

This independent Apache-2.0 implementation derives from MPAS-Atmosphere v8.4.2. The upstream attribution and licensing terms accompany the distribution.
