# woof hex

woof hex runs the MPAS-Atmosphere dynamical core and weather physics on NVIDIA GPUs. A global forecast starts from an analysis and writes hourly weather fields and maps. A limited-area forecast runs the `convection_permitting` suite by default; `--forecast-arg=--physics-suite=hrrrv5` runs NOAA's hrrrv5 suite.

**New in 0.7.13:** WeatherNext 2 starts with gpuwm 3.0.18 (`--source earth2-weathernext2`); every option of a start is checked before its first download, so a blended start ordered with a missing file or a word its suite does not read stops in seconds with nothing fetched; a map step that makes no progress is stopped and its view named, and the other views go on; the swath planner ends a storm's track where the storm is lost, instead of joining it to another one hours later; a regional `gfs_v17` forecast starts on one card; downloads try again after a passing network fault; pressure-level maps have more height lines, each interval set by the level and the view; a limited-area run stores the updraft helicity its maps read; whole-globe ensemble rain maps have the globe's edge.

**New in 0.7.12:** a plain `woof hex mesh-plan --global-mesh` run from a source with a `gfs_v17` start runs `gfs_v17`, as `woof hex global` does, is priced as the forecast door prices it, and gives its card back when the forecast ends; a first `woof hex global` run fetches its mesh from a mirror when NCAR's server is down; fine regions too wide for a projected map draw their maps; storm-following cases with static zones get through their moves; experimental: `woof hex mesh-rotate`, the `woof hex hillclimb` benchmark and its tools, and `woof hex ask`. [Known issues](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/known-issues.md).

**New in 0.7.5:** GFS v17 physics (`gfs_v17`) is the default of a plain `woof hex global` run (and, since 0.7.12, of a plain `woof hex mesh-plan --global-mesh` run) from every init source with a `gfs_v17` start: `gfs`, `gfs-rrfs`, `ifs`, `ifs-0p1`, `ifs-gfs-top`, `ifs-ens`, `aifs`, `aifs-ifs-soil`, `aifs-ens`, `gefs`, `icon`, `cfs`, `gfs-gdex`, `era5` and `era5-cds` (0.7.4: `gfs` only). The generated `earth2-*` sources and regional sources keep the mesh's earlier default suite, and the run's first line says which suite it runs and why.

**New in 0.7.4:** experimental and opt-in, one regional or large-eddy forecast across the cards of one host (`--devices 0,1`), regional speed and memory switches, and more options in the derivative commands. Fixed: regional rim winds, door-built `hrrrv5` decks on the WOOF-ArWen route, HRRR starts on RUC land, runs on several cards, moving regions, and the default `gfs_v17` adjoint and its host-offload route.

**New in 0.7.3:** the experimental `GPUWM_FWD_SPEED=1` runs `gfs_v17` on any mesh, level count and card count with gpuwm 3.0.9 installed: woof hex no longer lets that engine's own shape list stop the run. 0.7.2 removed the list on the woof hex side only. Strict numerics still refuses it.

**New in 0.7.2:** the experimental `GPUWM_FWD_SPEED=1` no longer refuses a run for its shape: it runs on any suite, mesh, level count and card count, global and regional. 0.7.1 admitted five named shapes only. Strict numerics still refuses it.

**New in 0.7.1:** the experimental `GPUWM_FWD_SPEED=1` now also admits `gfs_v17` at 15 km on four cards of one host, and `hrrrv5` on the 3 km CONUS mesh on eight cards of one host. `sensitivity --suite gfs_v17` now checks the vapour, density and momentum gradients by default, and `adjoint-test --suite gfs_v17` checks each moisture species on its own.

**New in 0.7.0:** GFS v17 physics runs on an MPAS mesh, a global forecast splits across the cards of one host, and an experimental faster forward calculation is opt-in with `GPUWM_FWD_SPEED=1`. Four experimental sensitivity commands compute a tangent, test the adjoint, map an initial-state gradient and check physics tendency multipliers. Forecasts admit CUDA cards from compute capability 7.5. GFS v17 runs have been checked on Blackwell families of compute capability 10.0 and 12.0. Memory requirements depend on the mesh, vertical grid and precision.

## Install

Use Linux x86-64, Python 3.11 or newer, and an NVIDIA driver for CUDA 12 or newer. In an activated Python environment, install the GPU extra, fetch the physics resources that `woof hex doctor` asks for, and stage the static geography once. Allow about 32 GiB of disk for the unpacked geography, plus room for the analysis, model output and caches.

```sh
python -m pip install "recast-woof[gpu]"
woof hex doctor
woof hex physics-resources fetch
woof fetch-geog
```

woof hex 0.7.13 requires gpuwm 3.0.14 or later in the 3.x series. It runs on the published gpuwm 3.0.14, 3.0.15, 3.0.16, 3.0.17 and 3.0.18 (`gpuwm>=3.0.14,<4`). WeatherNext 2 starts need gpuwm 3.0.18, P3 with a convection scheme and the ensemble percentile maps need 3.0.16, and ICON starts on the RUC land surface need 3.0.15; [the reference chapter](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/manual/09-reference.md) lists them, and `woof hex doctor` names what the installed woof is too old for. The Python import namespace is `woof.hex`. For derivative runs, use a separate Python 3.14 environment with the CUDA 13 toolchain and install the AD extra there. Installing it on top of `[gpu]` would put two CuPy packages in the same environment.

```sh
python -m pip install "recast-woof[ad]"
```

## Five-minute quickstart

Start with one forecast hour on the 120 km globe; it held 19,169 MiB at its peak on one card (the default binary64 `gfs_v17` state; a 32 GB card class). With `GPUWM_FWD_SPEED=1` (experimental, binary32) a 6 h run of it held 11,734 to 11,920 MiB, so a 24 GB card runs it; the door asks 13,120.8 MiB free (13,112 from gpuwm 3.0.18). The first run downloads the GFS start and physics tables and can take longer than five minutes. With an existing geography directory, add `--geog DIR`.

```sh
woof hex global --row global-120km \
    --cycle 2026-11-30T12 --hours 1 --history-every-minutes 60 \
    --work-dir quickstart --forecast-arg=--physics-suite=gfs_v17 \
    --skip score --skip export
```

Open `hex121km_north-america_freezing_level_f001.png` under `quickstart/products/`. It maps the freezing level over North America at 13 UTC, one hour after initialization. The hourly NetCDF fields are in `quickstart/forecast/`. Check `quickstart/global-receipt.json` for the outcome of each stage. [Example run receipt](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/img/0.7/freezing-level.receipt.json)

![Freezing level over North America at forecast hour one](https://raw.githubusercontent.com/recastsystems/gpuwm-hex/v0.7.13/tree/docs/img/0.7/freezing-level-f001.png)

## Guides

- [Command options](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/cli-options.md) grouped by subcommand.
- Vertical grids, card sizes, the forward-speed option and checkpoint restarts. [GFS v17 forecasts](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/gfs-v17.md)
- Tangent runs, adjoint tests and gradient maps. [GFS v17 sensitivity](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/gfs-v17-sensitivity.md)
- Terrain and initial conditions, mesh choice and rendering of weather fields. [User manual](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/manual/index.md)
- Input files built from an analysis, and forecast maps. [Initialization](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/init-door.md) · [Product maps](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/products-door.md)
- Regional setup, its default `convection_permitting` suite and the hrrrv5 option. [Regional forecast guide](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/hex-point-hrrr.md)
- hrrrv5 derivative rows and their measured limits. The installed command `woof hex examples` locates the examples. [hrrrv5 sensitivity reference](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/differentiable/hrrrv5-reference.md)
- Coupling hex to a dynamic tripolar ocean (`--ocean-mode coupled`, experimental, off by default). [Coupled ocean](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/coupled-ocean.md)
- What is known not to work yet, and where each was measured. [Known issues](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/known-issues.md)
- Which precompiled kernel pack matches which CUDA compiler. [Kernel packs](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/kernel-packs.md)
- Waiting on regional boundaries, checking a globe folder, pairing a source-table run and adding a nest while a run goes. [Other commands](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/other-commands.md)

The bit-for-bit claims against native MPAS-A ([MPAS compatibility](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.13/tree/docs/mpas-compatibility.md)) hold per host C library: hex evaluates the single-precision geometry maths (`sinf`, `cosf`, `asinf`, `atan2f`, `powf` and related functions) through the host's GNU libm, as the native executable does, and glibc 2.39 and glibc 2.43 round some of them 1 ulp apart (`asinf` and `atan2f` among them), so hex and the reference run on one host and the receipt names its glibc.

This independent Apache-2.0 implementation derives from MPAS-Atmosphere v8.4.2. The upstream attribution and licensing terms accompany the distribution.
