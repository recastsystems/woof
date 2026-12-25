# 8. Troubleshooting

Every failure surface in this product is a **named refusal**: it states the
concrete breakage and its remedy. This chapter indexes the ones you will
actually meet, by the text you will see. Each refusal below was produced on
a real machine while proving this manual, except where a receipt is cited
instead.

**First move, always:**

```sh
woof hex doctor
```

Its first line says `READY`, `ONE STEP LEFT` or `NOT READY`, and the second is
the command to type next. `woof hex doctor --explain` prints every check with
the whole text quoted below and its fix. If doctor says `READY` and a command
still refuses, the refusal text itself is the index below.

---

## Install and environment

**`MISSING cupy (the CUDA lane)`**: the base package was installed without
a CUDA extra. `pip install "recast-woof[gpu]"`, which is `gpu-cu12` and runs on
a CUDA 12 or CUDA 13 driver; doctor names the extra for the driver it reads
(`gpu-cu13` on a CUDA 13 driver).

**`MISSING cupy (the CUDA lane): cupy imports but carries CUDA runtime
13020, and this box's driver serves CUDA 12`**, `cupy-cuda13x` is installed
on a CUDA 12 driver. It imports, and every device call then stops with
`cudaErrorInsufficientDriver`. Doctor prints the removal first because pip
leaves both wheels installed and import order, not intent, picks the winner:

```
  pip uninstall -y cupy-cuda13x
  pip install "recast-woof[gpu-cu12]"
```

**`cudaErrorInsufficientDriver: CUDA driver version is insufficient for CUDA
runtime version`** at a forecast, the same case, met at the door instead of
in doctor. Same remedy.

**`MISSING cupy (the CUDA lane): this box's driver serves CUDA 11`**, not a
pip problem. Both wheels need a driver serving CUDA 12 or newer, so no
install command opens the CUDA lane on this machine. Update the NVIDIA
driver, or run the CUDA lane on a machine that has one. Doctor deliberately
offers no `pip install` line here.

**`MISSING rw_mpas_init, rw_mpas_convert, ...: not in this install`**: the
Rust programs were not found. The Linux wheel carries them, so this is a source
checkout or a damaged install. `woof fetch-bridges` gets the ones the
installed woof publishes; from a source checkout of woof they are built with

```
  cargo build --release --locked --offline -p rw-mpas --bin rw_mpas_init
```

and named with `export WOOF_HEX_RW_MPAS_INIT=<built program>`. With
`--explain` the finding lists every place it looked.

**`$WOOF_HEX_RW_MPAS_CONVERT names ..., which is not a file.`**: an
explicit setting pointing at a missing binary is a hard error, never a
fall-through:

```
woof hex: $WOOF_HEX_RW_MPAS_CONVERT names .../rw_mpas_convert, which is not a
file.  An explicit setting is never skipped in favour of a different binary --
that is how a box runs the wrong engine and reports success.  Point it at a
built rw_mpas_convert, or unset it to continue down the ladder.
```

Fix the path or unset the variable; do not expect the ladder to route
around it.

**`WOOF_HEX_NO_LOCAL_GPU=1`** (or `GPUWM_NO_LOCAL_GPU=1`) bans device
contact outright: GPU-gated tests and lanes skip by name and
`CUDA_VISIBLE_DEVICES` is set to `-1`. If everything GPU-shaped is
skipping, check whether one of these is set.

---

## Mesh and assets

**`--grid was not given and there is no default outside a source
checkout.`**, installed doors have no default mesh, deliberately: woof hex
ships no meshes and a guessed default would name a file that does not
exist. Pass both `--grid` and `--static` explicitly.

**`static/grid dimensions disagree: {'nCells': (40962, 163842), ...}`**,
the two files are from different meshes. Get the matching static for the
grid (or vice versa); chapter 4.2's `mesh-check` digests identify which
registered bytes you hold.

**`--mesh 'NAME' is not a registered mesh and no --grid/--static pair was given`**: give the mesh's `--grid`,
`--static` and `--init` and the door reads its row from them (0.7.4), or name a registered one. The refusal prints
the whole registry, so a deliberately wrong name is also how you list it (chapter 4.1).

**`cell coordination refused before CUDA allocation. Cell N has 4 edges,
below the admitted floor 5`**: the mesh carries a cell a Goldberg
polyhedron cannot have, put there by a generator defect fixed on
2026-08-26. Do not reduce `dt`: the refusal shows the same failure at the
same model time across three timesteps. Regenerate with a current engine, or
run the replacement row the refusal names (chapter 4.5). Receipt-checked,
not reproduced here: it needs the refused mesh's own multi-GiB pair.

**`mesh 'NAME': grid byte count N != declared M`**, the file you passed is
not the registered bytes for that name (wrong file, wrong mesh name, or
grid/static swapped on the command line). The registry pins exact digests;
`--selftest` on the runner demonstrates all three directions.

**`REFUSED: the requested mesh is N %/cell at its steepest spacing
gradient`** (`woof mesh`), the refinement is steeper than the smoothness
bound. Widen the transition (fifth field on `--refine`, in km), coarsen the
refinement, or refine a smaller area. `--allow-rough-mesh` emits it anyway
and is reported as a workaround.

**`the mesh has no size` / `no resolution was given`** (`woof mesh`): a
mesh needs both a resolution spec (`--background-km`/`--refine`/`--spec`)
and a size (`--card`/`--cells`); each refusal names the missing half.

---

## Init door

**`the intermediate file has 34 distinct first-guess levels but
--nfglevels declares 5; declare at least 34`**: the refusal names the met
file's real level count; declare at least that.

**A physics switch not given**: every switch is required (chapter 5.3
maps each to its native namelist key). Transcribe from a captured
`namelist.init_atmosphere` if you have one; the refusal names the key.

**`the M1 oracle replays source-extracted Fortran fixtures that live in
the port's own checkout`** (`oracle-gate`): the fixtures do not ship in
the wheel; pass `--fixtures` pointing at a checkout's oracle directory.

**Engine refusal on a native-free mint (`--vertical-spec`)**, not
expected at this release: the native-free mint is proven end to end
(schema-complete, dycore rc 0). If the engine
refuses one naming missing init-stream variables, the door and engine
are from different releases; align the checkout and the installed wheel
(chapter 5.1).

**Forecast driver reports changed reconstruction-coefficient bytes**,
provenance mismatch, not corruption: the init was built against different
grid/static bytes than the run is pinning (chapter 5.5).

---

## Forecast door

**`device memory admission refused --mesh NAME: the fitted footprint for N
cells is ... short by ... MiB`**: the card cannot hold the mesh, decided
against memory measured at that moment (chapter 6.2). The door reads THIS
card's multiprocessor count and prices its row from that, so the number is
not a 5090's and "measure your own card" is no longer the first move. Two
real remedies, in order: free device memory (other CUDA processes, a
desktop compositor holding the card); or run a smaller registered mesh,
the refusal names the ones that fit what was measured, and how many cells
fit. Widening `--headroom-mib` past the shortfall is not a remedy: the
margin it removes is named and measured, this card's RRTMG shortwave
workspace (which moved a pool high-water by 1,707.2 MiB when it stopped
being servable from the free list) plus 11.2 MiB of instrument convention,
and the run then dies in CuPy at the first radiation call instead. If this
card's own footprint ledger HAS been run, `--device-fixed-mib` **and**
`--device-bytes-per-cell` replace the shipped core and per-cell term with
its own: an escape hatch, not the remedy of first resort.

**`--device-fixed-mib and --device-bytes-per-cell are one measured row and
must be given together`**: half a row mixes this card's fixed term with
another card's slope, which is a footprint nothing ever measured.

**`NOTE --repo ... is not used`**: informational. The forecast drivers ship
in the package since 0.3.2; drop `--repo` from the command.

**`this woof hex install is missing ... under .../hexcore/drivers`**: the
install is damaged; reinstall recast-woof.

**`no woof is installed in this interpreter and --gpuwm-checkout was not
given`**: install the pinned engine with the `pip install` line the refusal
prints.

**`--gpuwm-checkout ... is not a directory`**: the flag names a woof tree;
leave it unset to run on the installed engine (chapter 6.1).

**`... is neither a woof git working tree nor the woof this interpreter has
installed`**: you pointed `--gpuwm-checkout` at an unpacked tarball or a
copied `site-packages`. Neither names the bytes it holds (no commit, no pip
record). Leave the flag unset, or clone the tag.

**A woof other than the one this port was measured against** runs (since
2026-10-10). The door used to refuse with `the woof at ... is woof X, and
this port's physics seam is pinned to gpuwm 2.8.7`; a different engine
version names no breakage, so the refusal is retired. The one engine refusal
left is an engine whose radiation helper set no row of this release admits:
it names the installed version, the version this release was measured on and
both remedies (`pip install "recast-woof==X"`, or the woof hex release that admits
the installed engine). The run's receipt
records the comparison under `arwen_engine_pin`: the version the engine
declares, the version this port was measured against, whether the sixteen
seam files match (`matches_measured_row`), and which moved or are absent.
`woof hex doctor` prints the same comparison as an information line, not a
blocking gap. The x4 full-physics proof still requires the exact measured
bytes for its measured physics seam. It measures hex self-reproducibility
and broad native full-physics consistency. Native dry-step agreement uses
`verify-dycore`: 0 differing words against the strict native, per-field limits
against an optimised one.

**`the woof at ... carries no woof/core/mpas_column_batch.py`**: the tree
is not a woof the physics seam can call. Leave `--gpuwm-checkout` unset to
run on the installed engine, or point it at a woof source tree.

**`unstable mesh/timestep combination refused before CUDA allocation`**: the
requested step is above the acoustic limit, the forward-backward limit of the
sub-step on the hexagonal grid, measured from the mesh's own smallest
`dcEdge`; above it a sound wave grows. The message gives the Courant number
and the remedies that apply: a smaller `--dt` (the largest step under the
limit that divides the radiation interval) or more `--acoustic-substeps`.
Every physics suite's step is held to it, whether the step comes from `--dt`
or from a namelist's `config_dt`. The advective Courant number is an estimate
from an assumed largest wind (125 m/s unless the mesh row or `--max-wind`
says otherwise), and since 0.7.3 it is one line in the log, not a refusal
("advective Courant estimate ... holds for winds up to ... m/s; running").
`--max-wind` sets the wind of that estimate, so it changes that line and the
step a refusal recommends; it does not let an acoustically unstable step run.
A step that turns unstable during the run is taken again on half the step
from the newest checkpoint (chapter 6.5).

**`--out ... exists`** / **`--scratch ... exists`**, both must be fresh.
A second run into an existing output tree can be read as the first one's
continuation or silently mix frames from two trajectories; a stale kernel
cache can be loaded from another engine pin.

**`--scratch ... is inside the output tree`**: the kernel cache is not
output. Use the sibling default or point it outside `--out`.

**`--hours H is not a whole number of steps on mesh NAME, whose timestep for
this run is T s`** / **`--history-every-minutes M is not a whole number of T s
steps`** / **`--history-every-minutes M does not divide the H h run`**: the
run's length and its frame interval are counted in the step this run takes
(the mesh's own, 6 s per km of its spacing rounded down to divide the hour
and fitted to the run's frame times, a physics cap, or `--dt`), not a fixed
one. The refusal prints that step
and a length that divides by it. `woof hex regional` takes any length
(`--hours 1.5`), and without `--history-every-minutes` it writes frames at a
cadence that ends on the run's end (every 30 minutes for 1.5 hours).

**`--mesh 'NAME' is not a registered mesh`**: see *Mesh and assets* above;
give its `--grid`, `--static` and `--init`, or name a registered one.

**`the CUDA lane is not importable`** / **`cupy imported but reports no CUDA
device`**: no admission decision can be made, so none is guessed. Install
the matching CuPy extra, or check `nvidia-smi` and `CUDA_VISIBLE_DEVICES`.

**`WOOF_HEX_NO_LOCAL_GPU is set`** from the forecast door: the box has
declared that no GPU work happens on it, and the door will not open a
device even to measure it.

## Forecast lane

**Launch refusal naming a seam file with expected and found digests
(`does not match the proven manifest ... re-prove before running`), or a
dirty pinned file**: the installed engine, or the clone passed as
`--gpuwm-checkout`, is not the pinned engine, or the clone is dirty in a
pinned file. Install the pinned engine (or check out the pinned tag and
restore the bytes); do not edit the pin.

**`requested dt=... s` timestep admission refusal**: the declared timestep
fails the geometry gate against the file's real `min(dcEdge)`; the refusal
prints the measured minimum, the computed bound, and the remedy
(`Declare dt_seconds <= ... or use a mesh with a larger real minimum
dcEdge`). It is never silently reduced.

**`dual-edge geometry refused before CUDA allocation`, naming an edge and
two cells**: the mesh has a collapsed Voronoi edge and the TRiSK tangential
terms divide by it, so it cannot integrate at any timestep (chapter 4.5).
The refusal prints the edge, its `dvEdge` and `dcEdge`, the amplification,
how many edges are below the floor, and the remedy. Regenerate the mesh;
do not reduce `dt`, which is not the lever. This replaced the unattributed
step-0 `FloatingPointError` that generated meshes used to die on.

**`the forecast went unstable at forecast hour ...`**: the model declined
to publish a step it does not trust (a value that is not a number, or a
vertical wind over 200 m/s). The message names the forecast hour and step,
the latitude, longitude and height of the strongest vertical wind, the
strongest updraft and wind, the time step that was used and the one to try
(`--dt SECONDS`; from `global`, `regional` and `country`,
`--forecast-arg=--dt=SECONDS`). The same sentence is the run's status in
`status.json` and an ensemble member's reason. The frames written before
that step are complete. `forecast-stopped.json` beside them holds the same
numbers and the check that stopped the run, and `forecast-traceback.log`
the program's own trace. A shorter step cures a forecast that broke down
aloft in strong wind or over steep terrain. When a much shorter step stops
at the same place, look at the start there: a bad analysis value, or a
terrain or soil field that does not fit the mesh. With `--stop-on-refusal`
the run ends as a short forecast instead (exit 0, with the maps of the
frames it wrote).

**Out-of-device-memory partway into a run**: the mesh does not fit the
card (chapter 4.6). This is what the forecast door's admission gate exists
to prevent, so reaching it means the door was bypassed (the driver run
directly). The door and the driver cannot disagree: both answer from
`woof.hex.device_admission`, and the door forwards its own resolved
requirement into the driver's argv as `--required-free-bytes`. If the door
admitted the run and CuPy ran out anyway, that is a card the model does not
yet cover: report the card, its multiprocessor count, the cell count, the
predicted peak and where in the run it died.

---

## Render door

**Renderer/converter absent, or requested product not covered by the
history**, chapter 7.2 and 7.5: the refusal names the missing engine (with
the build line) or the product's missing fields from the real import. Group
keywords (`all`, `derived`, …) never refuse; a named product can.

**`--scratch` inside `--out` refused**: scratch may not live in the
delivered tree; use the default sibling or point it elsewhere.

---

## When output exists but looks wrong

First the [known issues](../known-issues.md), which list what is wrong in this release with the case each was measured
on, and the first lines of the forecast's own output, which name the physics that ran, what the start holds and any
correction left out.

Then what each default does by design:

- **A region or a country** runs MPAS-A's `convection_permitting`, which keeps a scale-aware convection scheme on at
  3 km. It rounds off weak showers that HRRR and RRFS, which run no convection scheme there, leave as cells. For NOAA's
  setting use `--physics-suite hrrrv5`.
- **A global forecast** runs `gfs_v17`; [its page](../gfs-v17.md) lists what is not yet right.
- **No echo at hour 0** means the source brought no rain: the [regional guide](../hex-point-hrrr.md#what-hour-zero-holds)
  says which sources do.
- **Maps end early or a window is missing**: a 24 h total needs 24 h of frames, and `PRODUCTS` lines in the output file
  name every map that was not drawn, with the reason.

A run with WOOF-ArWen's physics (`--physics-suite arwen_mpas_column`) differs from native MPAS in known ways: more explicit
rain, more condensate and an upper-level warm drift ([the register](../declared-divergences.md)). Scored on 2026-08-25
against NCEP/EMC Stage-IV hourly rain over CONUS it was **wet in all four cases** (+0.0247 mm/h paired, 95 % [+0.0041,
+0.0606]), with rain over too much area in three of the four (frequency bias at 1 mm/h 1.59, 1.35, 1.38 and 0.77);
against native MPAS-A its domain mean is about 15 % dry.

Four cases are not a skill assessment. Two of the four are the divergence cases themselves: one is truncated at 23 h and
carries the largest bias (+56.9 %), and one is +41.5 % on almost no rain (0.0156 against 0.0110 mm/h). The two clean,
complete cases are +9.8 % and +2.4 %.
