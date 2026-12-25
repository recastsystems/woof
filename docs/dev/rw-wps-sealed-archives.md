# RW-WPS sealed archives

RW-WPS is the preprocessing part of WOOF-ArWen packaged on its own: it prepares WRF
inputs from GRIB and NetCDF sources without the model. This page is for whoever
builds and checks its sealed archives. To install WOOF-ArWen itself, see
[Install WOOF-ArWen](../install.md).

## Sealed Linux archive

From a clean Linux x86-64 checkout, build the complete artifact with one
command. The Python wheel build and vendored Rust build do not access the
network; the Rust workspace is locked and built from its vendored sources.

```bash
python tools/build_rw_wps_release.py \
  --output-dir /tmp/rw-wps-0.1.1-linux-x86_64 \
  --archive /tmp/rw-wps-0.1.1-linux-x86_64.tar.gz
```

The underlying release builder accepts and independently probes one
source-matched wheel, every Rust bridge executable the bundle declares, and
the Rust CPU library.
It refuses a dirty Git tree, wheel/source drift, missing bridge ABI markers,
CRLF shell payloads, and developer-specific absolute paths in installed text
files. It emits a deterministic gzip archive, `manifest.json`, and
`SHA256SUMS`.

Exercise the resulting archive from a temporary directory and a new virtual
environment with no CuPy, CUDA, or Matplotlib installation:

```bash
python tools/smoke_rw_wps_cpu_install.py \
  --archive /tmp/rw-wps-0.1.1-linux-x86_64.tar.gz \
  --receipt /tmp/rw-wps-clean-cpu-install.json
```

The smoke command installs only NumPy, netCDF4 and threadpoolctl, extracts with traversal and
non-regular-entry checks, invokes `install.sh --skip-gpu`, runs the public CLI
from outside the checkout, and retains a receipt. Supply `--wheelhouse DIR`
for an offline dependency install.

After extracting an archive into a new directory:

```bash
python -m venv /opt/rw-wps-venv
/opt/rw-wps-venv/bin/python -m pip install 'numpy>=1.26' 'netCDF4>=1.6' 'threadpoolctl>=3.1'

WOOF_PYTHON=/opt/rw-wps-venv/bin/python ./install.sh --skip-gpu
./bin/rw-wps --version
./bin/rw-wps --show-support-matrix
./bin/rw-wps --namelist-support-report \
  --wps-namelist /case/namelist.wps \
  --namelist-input /case/namelist.input
```

`--skip-gpu` skips only CuPy/device verification. All wheel RECORD hashes,
archive hashes, decoder identities, GRIB2 tabular ABIs, CPU-library ABI,
helper inventories, an actual serial-versus-parallel FP32 interpolation
through the native CPU library, and the library's masked surface chain (soil,
snow, skin temperature and sea ice, which every backend maps through it) and
the native HRRR route's soil stencil and the lake search and water blends at
one and three workers remain checked. ERA5, GFS, and mapped runs with
explicit `--preprocess-backend cpu` can retain setup/export state in NumPy and
do not import CuPy. `--preprocess-backend auto` selects CUDA only when a device
and a certified CUDA runtime major (12.x with CuPy 13 or newer, 13.x with CuPy
14 or newer) are available; otherwise it uses the Rust/NumPy path, prints one
line saying why, and records the same reason in the preparation receipt's
`selection` block. HRRR's public driver does not yet expose the common
backend selector.

Auto also reads live card load through the fit probe. It selects CPU when
GPU utilization is at least 50%, or free device memory is at most 25% of
total memory. The receipt records the measurements, thresholds, and reason.
A card CUDA cannot open in the probe (too full for a context, or held by
another program in exclusive-process mode) also selects CPU; the receipt
names the CUDA error and the NVML reading taken before it. In a GFS domain
tree, each child prepared on the root's backend carries the root selection.
An idle card keeps the CUDA choice. Unavailable load readings keep the prior
runtime-based choice.
CUDA preparation receipts include the measured runtime and CuPy versions.

For the CUDA path, prepare the environment with the CuPy wheel and the CUDA
toolkit packages of the box's CUDA major -- the package's `gpu` extra on
CUDA 12.x; `cupy-cuda13x>=14.0` with
`cuda-toolkit[cublas,cudart,cufft,nvjitlink,nvrtc]==13.*` on a CUDA-13-only
box -- omit
`--skip-gpu`, and verify the runtime receipt generated at install. The
launcher repeats archive, wheel, bridge, dependency, and selected-backend
checks rather than trusting an old receipt.

## Sealed Windows x86-64 CPU archive

From a clean Windows x86-64 checkout, build the dedicated wheel, every PE Rust
bridge the bundle declares in `BUNDLED_BRIDGES`
(`woof/native_wrf_distribution.py`, one row per bridge naming the cargo
workspace it builds in), and the Rust CPU DLL without network access to Cargo:

```powershell
python tools/build_rw_wps_windows_release.py `
  --output-dir C:\release\rw-wps-0.1.1-windows-x86_64 `
  --archive C:\release\rw-wps-0.1.1-windows-x86_64.zip
```

The ZIP writer fixes timestamps, modes, ordering, compression, and its single
top-level root. Rust uses the locked vendored workspace and remaps the source
checkout path. The distribution builder executes every PE bridge identity
probe, loads the CPU DLL, checks its ABI, and runs byte-identical one- and
three-worker FP32 interpolation before publishing the archive.

Exercise the archive in a new venv outside the checkout:

```powershell
python tools/smoke_rw_wps_cpu_install.py `
  --archive C:\release\rw-wps-0.1.1-windows-x86_64.zip `
  --receipt C:\release\rw-wps-windows-clean-cpu-install.json
```

The smoke extracts only regular ZIP entries beneath one root, rejects path
traversal and case-insensitive duplicate paths, installs only NumPy,
netCDF4 and threadpoolctl, and proves CuPy and Matplotlib are absent. Manual installation is:

```powershell
$env:WOOF_PYTHON = "C:\absolute\venv\Scripts\python.exe"
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1 -SkipGpu
.\bin\rw-wps.cmd --version
.\bin\rw-wps.cmd --show-support-matrix
```

The PowerShell installer and launcher re-hash every declared payload, reject
rooted/traversing/duplicate checksum paths, reject reparse points, refuse
existing install targets, bind the exact Python interpreter, and reject the
CUDA backend. The portable Windows envelope is the public CLI, descriptor and
namelist authoring, and pure Python/Rust CPU routes selected with
`--preprocess-backend cpu` or `auto`. The Bash-based named HRRR driver, a
Windows CUDA release, and real-source/stock-WRF Windows certification remain
open gates.

## What a successful install does not prove

Installation proves artifact integrity and runtime availability. It does not
prove that a new source mapping is meteorologically complete, that an
arbitrary namelist is supported, or that emitted files advance unchanged WRF.
Preserve the run's proof JSON, input manifest, static receipts, export
manifest, output hashes, exact WRF executable hash, and WRF smoke log as one
evidence set.

Before an RW-WPS archive is published, second clean Linux and Windows
machines reproduce the platform archives and representative CPU/CUDA cases.
The archives carry the repository's Apache-2.0 licence. The dedicated wheel retains the
existing internal `woof.*` module namespace for source compatibility, but its
distribution identity is `rw-wps` and its sealed payload excludes the model
driver, supervisor, dycore/physics executors, verification suite, and
forecast-only data tables.
