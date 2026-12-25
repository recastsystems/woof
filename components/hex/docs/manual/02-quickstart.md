# 2. Quickstart

One command makes a forecast: it fetches the mesh and the analysis, builds what they need, runs the model on your
card and draws the maps. This chapter installs woof hex and runs that command for the globe (2.4) and for a region
(2.5). Every stage can also be run by hand with files of your own:
[each stage by hand](appendix-by-hand.md).

## 2.1 Install

You need Linux x86-64 (Windows: below), Python 3.11 or newer, and an NVIDIA card with a driver for CUDA 12 or
newer. In a Python environment of its own (a system Python that marks itself externally managed, as Ubuntu 26.04's
does, refuses `pip install` outside one):

```sh
python3 -m venv hexgpu && . hexgpu/bin/activate   # Debian and Ubuntu: sudo apt install python3-venv first
pip install "recast-woof[gpu]"
```

That installs the model, its Rust programs, the `woof` engine whose physics it runs and CuPy. Nothing is compiled
from source and nothing else is needed to run a forecast. The packages are about 2.1 GB to download and take 4.0 GB of
disk (24 December 2026: about six minutes at 6 MB a second).

**On Windows**, WSL2 is the tested route. When PyPI lists a win_amd64 wheel for this release, `pip install recast-woof` on Windows installs it: one card in one process; the differentiable engine and mesh division run on Linux. To install it in WSL2: in a Windows terminal, `wsl --install -d Ubuntu`, and after the restart it asks for, in the Ubuntu window:

```sh
sudo apt update && sudo apt install -y python3-venv
nvidia-smi                                         # the card, through the Windows driver
python3 -m venv hexgpu && . hexgpu/bin/activate
pip install "recast-woof[gpu]"
```

The card's driver is the Windows one; no NVIDIA driver is installed inside Ubuntu. WSL2 gives Ubuntu half of the
computer's memory unless `%UserProfile%\.wslconfig` says otherwise (`[wsl2]`, `memory=24GB`), and a forecast needs 5 GB
of it at 120 km and 11 to 15 GB at 60 km. Work in the Ubuntu home folder: files under `/mnt/c` are read and written
much more slowly.

No engine version of your own is needed. woof hex 0.8.0 declares
`gpuwm>=3.1.0,<4`, any 3.x from the minimum, so installing it brings woof
up to 3.1.0 and never downgrades a newer one. `pip install -U recast-woof` in
an older environment does the same. Beside an older woof a forecast command
stops and prints the line that updates it.

**A CUDA 12 or a CUDA 13 driver runs it.** `[gpu]` installs
`cupy-cuda12x`, which runs on either, because a driver runs its own CUDA
major and every older one. On a CUDA 13 driver you may instead install
`"recast-woof[gpu-cu13]"` (`cupy-cuda13x`). The prebuilt kernels serve every NVRTC release of
CUDA 12 and of CUDA 13, so a CuPy you installed yourself loads them too. Do not install `[gpu-cu13]` on a
CUDA 12 driver: it imports, and then every device call stops with
`cudaErrorInsufficientDriver`.

Check the driver:

```sh
nvidia-smi        # the CUDA version in the header is your driver's major
```

(On recent drivers that header field is spelled `CUDA UMD Version`, driver
610.74 reads `CUDA UMD Version: 13.3`. A driver below CUDA 12 cannot open this
port's CUDA lane at all, and no pip command changes that; `woof hex doctor`
reads the driver itself, names the extra for it, and says so rather than
offering an install that cannot work. A compute capability 12.0 card, the
newest family, needs CUDA 12.8 or newer; both extras install that.)

## 2.2 Doctor

```sh
woof hex doctor
```

The first line is the answer: `READY`, `ONE STEP LEFT` or `NOT READY`. The second is the command to type next. On a new
install, before the geography of 2.3:

```
woof hex doctor: ONE STEP LEFT before the first forecast: the land and terrain data
  next: woof fetch-geog
```

`MISSING` lines come first when something stops a forecast. What a run downloads by itself is one line, and a part that
a forecast does not need never makes the check fail. It exits 1 only when it says `NOT READY`, so a script can use it as
a gate; no card, no CuPy and a woof this release cannot run on are such cases. `woof hex doctor --explain` prints every
check with its evidence and its whole fix, and `woof hex doctor --json` gives them as data.

## 2.3 Geography, once per machine

Terrain, land use and soil of a new mesh come from the WPS geography:

```sh
woof fetch-geog
```

About 2.2 GB to download with gpuwm 3.1.0 (2.7 GB with an older one) and about 32 GB on the disk, by default in
`~/.local/share/woof/WPS_GEOG`, where every command looks for it; `--geog DIR` names an archive you already have. A region and a zoom globe need it, because their mesh is
made for you. The published global meshes of 240, 120, 60 and 30 km have a ready file that is the same on every
machine: `woof hex global` takes that file from the mirror when the mirror serves it, and builds it from the geography
when it does not.

## 2.4 A global forecast

```sh
woof hex global --row global-120km --cycle 2026-12-20T12 --hours 6 --work-dir run
```

`--cycle` is the analysis to start from; any GFS cycle still served works, and a recent one is best. The command runs
seven stages and says what each does: the mesh (26 MB for 120 km) and the GFS analysis are fetched, the start is made,
the forecast runs, and the maps, the lat-lon export and the score against observations follow. A stage whose result is
already there is skipped, so the same command after an interruption repeats only the stage that was cut.

To see what a run would do and cost before anything is fetched, add `--stage plan`: it prints the plan as JSON and stops. The card is asked before the
download too: a mesh that does not fit is refused with the memory it needs and what would fit.

| row | cells | card memory asked at 55 levels | runs on |
|---|---:|---:|---|
| `global-240km` | 10,242 | 7.4 GiB | 10 GB card |
| `global-120km` | 40,962 | 12.8 GiB | 16 GB card |
| `global-60km` | 163,842 | 28.2 GiB | 32 GB card, or two 24 GB cards |

`woof hex global --help` lists the options; `--source` takes any global row of `woof hex sources`.

The first lines of a run, from the 240 km globe of 20 December 2026 12 UTC:

```
woof hex global: physics gfs_v17 (GFS v17), the default for a global run from --source gfs (the GFS analysis itself).
woof hex: timestep 1200 s with mp_tempo called once a step at 1200 s
ADMISSION mesh=hex-x1.10242-native cells=10,242 card=128 SM ... free=21,021.1 MiB of 24,100.7 MiB -> admitted
gfs_v17 start from gfs: the GFS analysis itself (pgrb2 ozone, sfcanl surface), no substitutes
```

and its last ones:

```
RECEIPT run/forecast/forecast-receipt.json
DOOR mesh=hex-x1.10242-native steps=18 frames=7 status=passed out=run/forecast
```

What is in the work folder afterwards:

| path | what it holds |
|---|---|
| `run/products/` | the maps, one PNG for each product, view and hour |
| `run/forecast/` | one NetCDF history file an hour (`cuda-history.*.nc`; the MPAS suites write `history.*.nc`), the receipts, and the store of 7.7 |
| `run/export/` | the same fields on a regular lat-lon grid |
| `run/global-receipt.json` | every stage, its result and its seconds |

`woof hex redraw run/forecast --list` shows what the store holds, and draws any product, hour and view of it again
without the history files (chapter 7.7).

## 2.5 A regional forecast

```sh
woof hex regional --point 41.5,-94 --fine-dx-m 3000 --radius-km 200 \
  --cycle 2024-05-21T18 --hours 6 --work-dir region
```

That makes a 3 km mesh around Iowa, starts it from the HRRR of 21 May 2024 18 UTC, a day of severe storms, drives its
edge with the HRRR's own hours and draws the maps: a line of storms crosses the state in the six hours. On a shared 96 GB
card it held 7,382 MiB, wrote 695 maps and left a folder of 7.2 GiB; it took 14.7 minutes, 9.7 of them the forecast, in a
run that compiled its kernels (21 December 2026, a build of 0.8.0 before its release). Outside the contiguous United States name a source that covers the place, `--source gfs` for anywhere
(`woof hex sources` lists them). `--stage plan` prints the plan and stops. The spacing without `--fine-dx-m` is
937.5 m over a radius of 100 km. The guide is [regional forecasts](../hex-point-hrrr.md); a fine area inside a coarser globe,
with no edge to drive, is `woof hex zoom --point 35.5,-97.5 --work-dir zoom` ([zoom globes](../global-vr.md)).
`--cycle latest` starts any of them from the newest cycle its source has posted.

**How far the maps reach.** `--radius-km` says how far the full spacing goes. Beyond it the cells widen, and the maps end at a
line about 1.36 times as far from the point: at 164 km for `--radius-km 120`, 272 km for 200 and 544 km for 400 (3 km regions;
the cells at the line are 4.5 to 8 km wide). Outside the line there is no forecast, and the plan does not name its distance. A place
inside the radius is always on the maps, at full spacing, so give the distance to the farthest place that matters. Three
quarters of that distance still brings it just inside the line, in wider cells. New York is 532 km from 38.21N 79.30W: with
`--radius-km 400` it lies just inside the line, with 540 in full spacing.

## 2.6 Stopping and going on

Every forecast keeps a rolling checkpoint: every hour of forecast time at 3 km, every 6 h at 15 km, once a day at 60 km. After
Ctrl-C, or a machine that went down, the same command goes on from it, and so does `woof hex resume FOLDER`; what is finished
is kept. `woof hex resume region --hours 9` runs the region of 2.5 on to nine hours. More in
[a run that stopped](../other-commands.md) and chapter 6.5.

## Where to next

- Something refused? Chapter 8 indexes the refusals you will actually meet.
- Want your own mesh, or to know what fits your card? Chapter 4.
- Want to understand what you just ran before trusting it? Chapter 3.
- Your own analysis files, a mesh from elsewhere, or one stage alone? [Each stage by hand](appendix-by-hand.md).
