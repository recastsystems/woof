# Setup details

The [README](../../README.md#install) gives the package installation and
first forecast. This page collects the platform, data and offline details.

## CUDA and native tools

Local forecasting requires a compatible NVIDIA GPU and driver. A card's VRAM
capacity alone does not establish driver or CUDA compatibility.

The README installs `all-cu13`, for driver 580 or newer. With an older driver, or on a card older than Turing,
replace it with `all-cu12` in the installation command. Install only one CuPy/CUDA major in each environment.
A driver reporting CUDA 13 support can also run CUDA 12 applications; that
display does not require switching a working CUDA 12 installation. See
[NVIDIA's compatibility guidance](https://docs.nvidia.com/datacenter/tesla/drivers/cuda-toolkit-driver-and-architecture-matrix.html).

| | `all-cu12` | `all-cu13` |
| --- | --- | --- |
| Minimum NVIDIA driver (NVIDIA's, per CUDA major) | R525: 525.60.13 Linux, 527.41 Windows | R580 |
| GPU architectures the forecast compiles for | sm_50 to sm_121 | sm_75 to sm_121 (not V100 or P100) |
| GRIB2 products on the GPU | sm_60 and newer | sm_60 and newer |

The driver minimums are NVIDIA's rules for each CUDA major, not runs of ours.
A card also needs a driver that supports its architecture (Blackwell, for
example, needs R570 or newer).

The two extras compile the forecast with different NVRTC builds, so the same
case on the same card gives different output words (on a 12 km case after
1 h, 2 m temperature differed by up to 0.34 K). Compare runs within one
extra. Details, and what was measured on which driver, are in
docs/public/HARDWARE.md under "Drivers, CUDA majors and GPU architectures".

`woof doctor` reports each remedy as a command or a `#` comment explaining
the manual step.

The GPU extra installs CuPy and the required user-space NVIDIA CUDA components
through their dependency packages. It does not install Python or the NVIDIA
device driver. Install one CuPy/CUDA major per environment. See the
[CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) and
[WOOF-ArWen hardware guidance](HARDWARE.md).

PyPI carries one `woof` wheel for every system. The native programs are in
`recast-woof-rda`, a package pip installs with it at the same version: one wheel
for Linux x86-64 (glibc 2.28 or newer), one for Windows x86-64 and one without
programs for every other system. Through 3.0.19 they were inside the `woof`
wheels, and an upgrade removes those files. For a machine without network access,
collect the wheels on a machine with the same system and Python version, then install from the folder:

```bash
python -m pip download --only-binary :all: -d wheels 'recast-woof[gpu-cu13]==1.2.13'
python -m pip install --no-index --find-links wheels 'recast-woof[gpu-cu13]==1.2.13'
```

The version belongs in both commands. Without it pip answers a requirement it
cannot meet with an older woof: on free-threaded Python 3.14t, for which
`wrf-rust` has no wheel, `recast-woof[all-cu13]` alone downloads gpuwm 1.0.0.
`gpu-cu13` holds everything a forecast and its maps need on
every supported Python; `gpu-cu12` is the one for a CUDA 12 driver. On a
standard Python, `all-cu13` adds `wrf-rust` for `woof enprod` and the
matplotlib engine of `woof render`.

woof reads the programs of its own version only. When `recast-woof-rda` is missing
or of another version, a command that needs a program stops and prints the pip
command that installs the right one.

From 3.1 on the source archive,
`gpuwm-X.Y.Z.tar.gz`, is an asset of the
[GitHub release](https://github.com/recastsystems/arwen/releases) alone, with its
SHA-256 in `DOWNLOAD-SHA256SUMS.txt` beside it. The archives of 3.0.19 and
earlier stay on PyPI.

Most scientific lookup data and the renderer's map assets (coastlines,
borders, state lines and counties) arrive with the automatically installed
`recast-woof-data` package. WRF 4.6.1's own Thompson (`thompson_version = "wrf_461"`,
which the mp_physics 28 suites do not use) reads two more tables, about 315 MiB
combined. On a computer with a card its first forecast makes them there in about
6 seconds, held to their own SHA-256 pins: WRF's files of them came from another
compiler, and the card's differ from them in the last bits (at most 1.7e-14 of a
value). A run in strict numerics, and a computer without a card, download WRF's
files and check them against the pinned release assets.
`woof fetch-tables` stages WRF's ahead of time or offline with `--from DIR`;
where they are staged, every run reads them.
An explicit `WOOF_THOMPSON_TABLE_ROOT` must already contain the tables;
automatic staging does not fill a named root. Two more Thompson sets are made
on the card at their first use, in 4 and 15 seconds on a 96 GB workstation
card, and checked against the same kind of pin: HRRR's own set
(`thompson_version = "wrf_39_noaa"`, 346 MB on disk) and the hail-aware set
(`mp_physics = 38`, 980 MB on disk, one 675 MB table among them). A computer
without a card downloads the first and builds the second with gfortran on one
processor core.
A forecast downloads the geography under its own domains when it starts;
`woof fetch-geog` stages the whole world.
`woof fetch --source era5` downloads deterministic ERA5 reanalysis from
Google's public ARCO store and needs no key. ERA5 through Copernicus CDS
(`--era5-provider cds`) requires the user's CDS configuration and dataset access.
Ensemble-member retrievals still require CDS. Remote operation requires an SSH
client and a configured, reachable forecast computer.

Local forecast integration runs on CUDA; it has no CPU fallback. The browser pages, the
terminal, native weather processing, and remote-control workflows can run on a
computer without a local CUDA installation.

Only an intentionally viewer-only or remote-control installation should use
`recast-woof[render]` without a GPU extra. It cannot execute local forecasts.

## Geography and offline setup

`woof go` downloads the geography under its own domains into the `regional`
folder of the geography root. `woof fetch-geog --config FILE --tiles` does the same
ahead of time, for a computer that goes offline afterwards.
`woof setup --with-geog` stages native tools, physics tables and the geography
of the whole world.
The default geography set is about 2.2 GB to download and 32 GB unpacked.
Use `woof fetch-geog --list` to inspect the datasets before downloading.
`woof fetch-geog --datasets wrf` stages only the regional set; the doctor
can still report missing mesh geography for global workflows.

`woof setup --from DIR` verifies and stages native tools and physics tables
from a local directory. It does not redirect the geography download.
See [data paths](DATA.md) for an existing geography installation and caches.

## Python and source builds

For a source checkout, run `bash install.sh` on Linux or
`powershell -File install.ps1` on Windows. The scripts build the native
components, install the package and run the doctor. The explicit `bash` also works when an extracted archive lacks the
executable bit and `./install.sh` reports `Permission denied`.
Use the [developer installation guide](../install.md) for toolchain requirements.

The scripts prefer free-threaded Python 3.14t. Multi-card forecasts use one
Python thread per card, so the interpreter lock affects their scheduling.
For a manual free-threaded environment:

```bash
uv venv --seed --python 3.14t .venv
.venv/bin/python -m pip install --prefer-binary 'recast-woof[all-cu12]'
```

On Windows, use `.venv\Scripts\python.exe` for the second line.
The render extra's `wrf-rust` dependency builds from source on 3.14t and
needs Rust. `--prefer-binary` selects an available binary dependency version
when a newer version has only a source distribution.

## Graphical use

and runs on Linux and Windows. [Browser guide](GUI.md)

The separate desktop application (WOOF-Desktop 1.0.10) carries engine 2.9.0 and does not start with a newer engine.
