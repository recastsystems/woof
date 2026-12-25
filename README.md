# Recast WOOF

**Weather Observations and Open Forecasting: GPU-native weather models that run on a single card.**

WOOF is two weather models that run on NVIDIA GPUs, in one install with
their own preprocessing and maps: WOOF-ArWen (the `woof` command) and
WOOF-HEX-A (hexagonal mesh; A for Atmosphere, as in MPAS-A), the `woof hex`
command.

| Model | What it is | Command |
| --- | --- | --- |
| WOOF-ArWen | The WRF engine: WRF-ARW on GPUs for user-drawn regions, with nests and storm-following runs. Fast numerics by default; an exact mode is checked against native WRF 4.8.0 on the cases its verification page names. | `woof` |
| WOOF-HEX-A | The MPAS engine: MPAS-Atmosphere v8.4.2 and NOAA's hrrrv5 (RRFS v2) configuration on GPUs, on hexagonal meshes: whole globes, zoom globes, limited-area and storm-following regions, with an opt-in tangent-linear and adjoint of its exact-mode hrrrv5 forecast for sensitivity work. Experimental: GFS v17 physics (`gfs_v17`), the UFS develop GFS v17 suite with TEMPO and RRTMGP, which `woof hex global` runs by default and every other command only when it is named. | `woof hex`, `woof hex global` |

WRF and MPAS are developed at NCAR; WOOF is not affiliated with or endorsed
by NCAR or UCAR.

Each engine keeps its own version number. WOOF-ArWen is also released on its
own as the `gpuwm` package, and WOOF-HEX-A as `gpuwm-hex`; WOOF 1.2.12
carries gpuwm 3.1.0 and gpuwm-hex 0.8.0. In one environment install either
`recast-woof`, or the pair `gpuwm` and `gpuwm-hex`, never `recast-woof`
beside either of them: they install the same top-level packages and the same
`rw-wps` command.

The WOOF site's API keeps its own values for the two models:

| API `model` value | Model |
| --- | --- |
| `regional`, `cyclone` (and `kind: arwen` in run lists) | WOOF-ArWen |
| `hex` | WOOF-HEX-A |

A plain WOOF-ArWen run takes the engine's fast defaults (gpuwm 3.0.13 and
later). `WOOF_FAST_DEFAULTS=0` turns them off.

WOOF-ArWen is the production model: its commands and their config and
checkpoint formats are covered by the major-version promise. That is not a
statement about forecast accuracy; see Science and limits below.

WOOF-HEX-A is a preview: it is in the package, documented and tested on CPU,
and its command says preview each time it runs; its config and checkpoint
formats may change in a minor release.

## Separate projects

ArWen Global, woof-nam and recast-woof-ocean are separate projects, not part
of this package and not extras of it. Each installs in a Python environment
of its own, because WOOF carries the engine inside `woof`, while these need
the engine's own `gpuwm` package, whose wheel writes the same top-level
packages (`configs`, `docs`, `mpas_cycle_bridge`, `tilestream`, `tools`) and
the same `rw-wps` command as `recast-woof`'s.

| Project | Package | Needs |
| --- | --- | --- |
| ArWen Global | [`gpuwm-global`](https://pypi.org/project/gpuwm-global/) 0.5.3 | Python 3.11 or newer; its `ocean` extra brings `recast-woof-ocean` |
| woof-nam | [`recast-woof-nam`](https://pypi.org/project/recast-woof-nam/) 0.3.3 | Python 3.12 or newer and a CUDA 13 driver |
| recast-woof-ocean | [`recast-woof-ocean`](https://pypi.org/project/recast-woof-ocean/) 0.1.2 | Python 3.11 or newer |

One line each, each in a new environment (for woof-nam, `python3` must be
3.12 or newer). Install recast-woof-ocean on its own only for the ocean and
sea-ice model by itself: ArWen Global's line already brings it.

```bash
python3 -m venv ~/gpuwm-global && ~/gpuwm-global/bin/python -m pip install 'gpuwm-global[gpu-cu13,ocean]'
python3 -m venv ~/woof-nam && ~/woof-nam/bin/python -m pip install recast-woof-nam
python3 -m venv ~/woof-ocean && ~/woof-ocean/bin/python -m pip install 'recast-woof-ocean[gpu-cu13]'
```

## Install

Linux on x86_64, Python 3.11 or newer, an NVIDIA GPU and driver. WOOF has
no Windows build of the native tools yet. The block below takes the
`all-cu12` extra, which works on a CUDA 12 or CUDA 13 driver; for a CUDA 13
setup use `all-cu13` instead (more below).

Give WOOF an environment of its own, as the block does. It carries its own
engines (gpuwm 3.1.0 and gpuwm-hex 0.8.0) and pins that version's kernel
packages, so `gpuwm` and `gpuwm-hex` go into another environment.

```bash
python3 -m venv ~/woof-env
. ~/woof-env/bin/activate       # puts woof and its tools on PATH; again in each new shell
python -m pip install 'recast-woof[all-cu12]'
woof fetch-tables
woof fetch-geog --datasets wrf
woof doctor
```

On Debian and Ubuntu, install the system package `python3-venv` first if
`python3 -m venv` reports that it is missing.

For WOOF-HEX-A, check the install:

```bash
woof hex doctor
```

The first `woof hex` regional, country or global run fetches the geography its mesh
reads (about 2.2 GB to download, 30 GB unpacked) and says so before it starts. To
fetch it beforehand, run `woof fetch-geog --datasets mesh`.

For a CUDA 13 setup use `all-cu13`. WOOF-HEX-A runs on either extra:
`all-cu12` works on a CUDA 12 or CUDA 13 driver, `all-cu13` needs a CUDA 13
driver, and `woof hex doctor` names the one for the installed driver. Install one
CuPy/CUDA major per environment.
The native tools (GRIB and NetCDF decoding, the WPS-equivalent preprocessor, the
renderer) come with the package `recast-woof-rda`, which pip installs with WOOF.

`fetch-geog --datasets wrf` downloads the global geography every WOOF-ArWen forecast
builds its terrain, land use and soil from: about 1.3 GB, about 17 GB
unpacked, once per computer. Without it, the first `woof go` fetches the data under
its own domains and says how large they are first; `WOOF_GEOG_FETCH=off`
makes it stop instead. `fetch-tables` adds two Thompson microphysics tables (about 314 MiB).
Reference tables and map assets arrive with the `recast-woof-data` package.
`woof doctor` reports each remedy as a command or a `#` comment explaining
the manual step.

For a developer installation from a clone of this repository, use
`bash install.sh`: it installs the checkout's `recast-woof-data` companion and
the package with its extras, builds the native tools (this needs Rust, a C
toolchain and CMake) and ends with `woof doctor`, whose exit status it returns: on a
computer whose geography is not fetched yet that is 1, with `woof fetch-geog` as
the remedy, after every install step has completed. The explicit `bash install.sh` form
also works when an extracted source archive has lost its executable bits; use
it if `./install.sh` reports `Permission denied`.

## Run a forecast

WOOF-ArWen, a 3 km regional forecast:

```bash
woof domain --point 35.3,-97.5 --source hrrr --cycle latest --hours 3 \
     --root-dx 3 --point-extent-km 300 --out forecast.toml
woof go forecast.toml --dry-run
woof go forecast.toml
```

`--dry-run` reviews the route, sizes it for the card and names anything
missing; the second line fetches, prepares, runs and draws. Pictures are drawn
as each history frame lands, beside the running forecast.

Coupled hydro is opt-in. `woof go forecast.toml --hydro on` couples NextGen
hydro wherever a hydrofabric covers the domain; a forecast without it has no
hydro.

Compare two runs, any product, as run A minus run B:

```bash
woof render --diff runA/ runB/ --out diff/
```

The pair must share the grid and the valid times; a mismatch is refused by
name.

`--source hrrr` covers the contiguous US; `woof sources` lists the others.

WOOF-HEX-A, a 120 km global forecast in one command (it fetches its mesh,
geography, start and kernels itself):

```bash
woof hex global --row global-120km --cycle 2026-10-11T12 --work-dir RUN
```

Nothing is left running when it ends. `woof hex score RUN/forecast` then compares the run with radiosondes, stations,
radar rain and the GFS and IFS forecasts. It uses the CPU and says first what it downloads: 3.0 GB for this run.

## GFS v17 physics (WOOF-HEX-A, experimental)

`--physics-suite gfs_v17` runs GFS v17's physics on WOOF-HEX-A's MPAS
dynamics: the UFS develop GFS v17 suite with TEMPO and RRTMGP, that is the
schemes and call order of ufsatm's `suite_FV3_GFS_v17_p8_ugwpv1_tempo` with
the RRTMGP radiation group, called each step as GFS's physics group, from
CUDA ports of ccpp-physics 8b1a00854f (the ccpp-physics of ufsatm 88bf5f91).
It is not the operational GFS v17
configuration, which runs Thompson microphysics and RRTMG. `woof hex global`
runs it by default, on the rows that `woof hex global --list` marks `gfs_v17`;
`--physics-row mpas` runs MPAS-A's own physics there. Every other command runs
it only when it is named.

```bash
woof hex global --row global-60km --cycle 2026-10-11T12 --work-dir RUN-GFSV17 \
     --forecast-arg=--physics-suite=gfs_v17
```

On `woof hex forecast` the switch is `--physics-suite gfs_v17`. The start
adds GFS v17's surface, land, sea-ice and ozone fields, made from the GFS
analysis, and before the forecast takes a card the run fetches the NOAA GFS
fix files the suite reads and two months of the MERRA-2 aerosol climatology
(about 1 GB a month) from NOAA's public bucket, each checked by size and
SHA-256; none of them is inside a wheel. Beside its history the run writes a
GFS-format stream (`gfs-sfcf.<valid>.nc`) with GFS's names and units.

Since gpuwm-hex 0.7.6 a plain `gfs_v17` run holds the GFS physics state in
binary32 (fast numerics; its first line says "binary32, the gfs_v17
default"); `GPUWM_HEX_GFS_V17_FAST_DEFAULT=0` runs the binary64 state, which
held 40,923 MiB at 60 km on 55 levels. Card memory of the binary32 default at
60 km on 55 levels, measured on one card per run: two 24 h runs held 28,262
and 28,306 MiB, and the run is admitted with 31,600 MiB free, which is a 32 GB
card that nothing else uses. With less free it is refused by name before the
mesh and before any download, naming the remedies (more cards with
`--devices`, a larger card, or MPAS-A's own physics with `--physics-row mpas`).

The runs behind these numbers are global, at 60 km on 55 levels, up to 5
days long. GFS v17's own 127 levels are opt-in
(`--vertical-spec gfs-v17-l127`): 60 km on 127 levels held 84,199 MiB over
24 h on one 96 GB card. In strict
numerics each scheme was compared with that ccpp-physics, built unchanged,
on 2,048 real columns of the 60 km mesh: most match in every value and the
rest to rounding. Every setting with its source, the levels and the
scheme-by-scheme results are in `components/hex/docs/gfs-v17.md`.

The WOOF-HEX-A derivative commands also run `gfs_v17` (experimental,
opt-in): `woof hex tangent`, `adjoint-test`, `sensitivity` and `param-grad`
with `--suite gfs_v17 --mesh MESH --init RUN`, where RUN is the folder of a
`woof hex global` run made with `--forecast-arg=--physics-suite=gfs_v17`, its analysis
files still in place. Each runs the coupled step over a window of that
forecast's own steps on one card and ends with its own check: PASS, AGREES
TO FIRST ORDER, FAIL or NOT JUDGEABLE (a result that reads NOT JUDGEABLE is
not offered). Read at 120 km over 2 steps on one 96 GB card: `tangent` and
`sensitivity` AGREE TO FIRST ORDER; `adjoint-test` and `param-grad` did not
complete their check on this release's code (on earlier builds of the same
window they read AGREES TO FIRST ORDER and AGREES). One limit is known: the
adjoint of the step that hands the microphysics' precipitation to the land
surface of the next step fails an independent transpose check over the
forecast window, so a sensitivity that passes through that hand-over is not
verified to the transpose bar in this release. Every reading, and what is not
offered, is in `components/hex/docs/gfs-v17-sensitivity.md`.
`woof adjoint-test --suite gfs_v17` (experimental) lists which pieces of a
`gfs_v17` step have a tangent-linear and adjoint twin; with `--columns` it
checks them on real columns.

## The derivative commands

Every derivative command is opt-in, and with them unused a forecast is
unchanged.

### WOOF-ArWen (experimental)

`woof adjoint-test` and `woof sensitivity` run the tangent-linear and
adjoint of the regional engine for one physics suite: Thompson, YSU, the
revised MM5 surface layer, Noah, RTE+RRTMGP, no cumulus, specified
boundaries and no sea ice. Any other configuration, and a CUDA major its
kernels were not checked on, is refused by name before anything runs. They
were checked on cards of compute capability 8.9 and 12.0, under CUDA 12 and
13; on a card of any other compute capability they run, and one warning line
says so (`--allow-unproven-arch` silences it). The same commands also cover the 100 m large-eddy
configuration (built-in cases `les-smag-kessler`, `les-smag-thompson`,
`les-tke-kessler`, `les-tke-thompson`).

```bash
woof adjoint-test storm32 --steps 1
```

This checks an install on a built-in 32 x 32 x 35 case, in about 10 GB of
card memory, and prints one line per check. `--wrfinput DIR` on either
command takes a real domain from a WRF-style start folder (one domain, a
cold start, the suite above). `woof adjoint-test --kernels` checks the
derivatives of the engine's own kernels (`--reach` for the 95 it offers).

### WOOF-HEX-A

`woof hex tangent`, `adjoint-test`, `sensitivity` and `param-grad` run the
tangent-linear and adjoint of the exact-mode hrrrv5 forecast
(`--physics-mode exact`), not of the correct-mode forecast `woof hex
forecast` runs by default, and `gfs_v17` in its own window (the GFS v17
section above). Every other suite is refused by name. They run only on NVIDIA cards of compute capability 12.0 and need the
`ad` extra, in a Python 3.14 environment of its own (the extra brings its
own CuPy package, and one environment holds one):

```bash
python3.14 -m venv ~/woof-ad
~/woof-ad/bin/python -m pip install 'recast-woof[ad]'
~/woof-ad/bin/woof hex adjoint-test --row hrrrv5-q12.96.2890.n40.60w91.30 --steps 15 \
     --at 40.6,-91.3 --radius-km 150 --out cut12
```

The last command is the 12 km example: one card with 28,700 MiB free (a 32 GB
card runs it) and 47,104 MiB of host memory. It fetches its own
1.20 GB of inputs and ends PASS when the adjoint passes its transpose check
over the window and the gradient test (the real model rerun from a nudged
start, against the 1 per cent bar) finds no test direction outside the bar
and two independent directions inside it; a direction it cannot resolve is
named. No PASS covers a measure of the storm itself (rain water, cloud water
or updraft), and a measure built on radar reflectivity is refused. What each example row holds, and every
measured limit, is in `components/hex/docs/differentiable/` (`LIMITS.md`).

Experimental and off by default: `--reverse compiled` on `woof hex
adjoint-test` and `woof hex sensitivity` runs the tangent and adjoint of the
dry dynamical core step through compiled derivative rules, on one card of
compute capability 12.0, on global meshes of 60 km spacing or coarser
(`components/hex/docs/differentiable/COMPILED-REVERSE.md`).

The learned column correction (`WOOF_HEX_LEARNED_CORRECTION`, from a
user-supplied checkpoint; no weights ship) and the two network options on the
hrrrv5 suite (the surface-flux network and the neural boundary layer) need
PyTorch, from the `torch` extra, which adds it to the `ad` environment:
`~/woof-ad/bin/python -m pip install 'recast-woof[torch]'`. Each is off
unless named, and no skill is claimed for them; the User Manual's chapter 11
(`components/hex/docs/manual/11-new-in-0.6.2.md`) says what each does.

## Documentation

- [FAMILY.md](https://github.com/recastsystems/woof/blob/v1.2.12/FAMILY.md): the two models, their packages, commands and
  versions, which installs can share an environment, and the separate
  projects.
- `docs/public/`: the CLI manual, physics, hardware guidance and data sources.
  The [WRF comparison](https://github.com/recastsystems/woof/blob/v1.2.12/docs/public/README-EVIDENCE.md#wrf-comparison) names
  the grids, physics and fields of WOOF-ArWen's exact-mode cases, and the
  [code verification record](https://github.com/recastsystems/woof/blob/v1.2.12/docs/public/VERIFICATION.md) keeps the earlier
  WRF v4.6.1 comparisons with their configuration and coverage limits.
- [Stage contract](https://github.com/recastsystems/woof/blob/v1.2.12/docs/public/PIPELINE-STAGES.md) for running preprocessing,
  the simulation and rendering stage by stage, outside `woof go`.
- [Smoke, dust and air quality](https://github.com/recastsystems/woof/blob/v1.2.12/docs/public/SMOKE-AND-AIR-QUALITY.md): wildfire
  smoke, dust, sea salt, carbon and CAMS air-quality species are an opt-in
  product, off unless a configuration names `chem_sets`.
- `components/hex/`: WOOF-HEX-A's manual, tests and tools;
  `components/hex/docs/gfs-v17.md` for the GFS v17 suite.
- `woof --help-all` lists every command; `woof hex --help` lists WOOF-HEX-A's
  commands.

## Science and limits

WOOF-ArWen implements a WRF-ARW-class regional model and WRF-derived physics
on the GPU.
Comparisons against WRF Fortran, ULP and byte-identity checks, and the
matched-run and ensemble consistency comparisons are **code verification**:
evidence that the tested code computes its intended equations. Each result
belongs to the build, reference version and configuration it tested. None
establishes general equivalence with WRF or skill for every combination of
physics, input data and hardware.

In strict numerics, a build of gpuwm 3.0.3 matched stock WRF 4.8.0 in every
stored value on two one-hour, 3 km cases (40 x 40 x 50 points), on one card
and one process. With
`--physics-mode exact --numerics strict`, gpuwm-hex 0.6.0's one-hour hrrrv5
forecasts on a 12 km and a 3 km limited-area mesh matched the patched native
RRFS-MPAS 44c0849 reference in every stored value, on one card and one
process. The default forecasts (fast numerics, and correct mode on
WOOF-HEX-A) are not bit for bit, by design, and other meshes, dates and
lengths are not claimed by these lines. No forecast skill is claimed for the
`gfs_v17` suite.

**Solution verification** estimates numerical error in a particular run.
Routine numerical-error budgets for weather forecasts remain a gap.
**Validation** compares model results with observations. Meteorology calls
that scoring forecast verification; in computational-science V&V terms it is
validation. Matching WRF is code verification and never validates a model.
WOOF can inherit WRF's published validation record only to the extent the
two are statistically indistinguishable for the configuration in question.

Published observation evidence is limited to specific runs and variables,
including the ASOS snow/soil comparison, the station/ceilometer fog-suite
comparison and an MRMS model-top comparison. The observation scoreboard is
in development. These do not establish a broad validation record across
regions, seasons or forecast lengths.

WOOF-HEX-A is a GPU port of MPAS-Atmosphere v8.4.2, with MPAS-A's own
physics suites as its default and ArWen physics selectable; it is not MPAS.
Use official meteorological services for forecasts and warnings.

WOOF 1.0 was the engine's release 2.8.0 and the fixes made since, under the
WOOF name, with WOOF-HEX-A inside it. Settings spelled `GPUWM_*` keep working
beside the new `WOOF_*` spelling.

## Licence

Apache License 2.0. Third-party code, tables and datasets keep their own
terms; see [NOTICE](https://github.com/recastsystems/woof/blob/v1.2.12/NOTICE) and [licenses/](https://github.com/recastsystems/woof/tree/v1.2.12/licenses/).
