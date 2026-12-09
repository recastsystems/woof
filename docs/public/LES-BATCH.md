# Many small large-eddy runs on one card (`woof les-batch`, experimental)

Research datasets are often built from many small large-eddy runs of one
shape: for example 117 x 117 points at 120 m with 118 levels. Run as separate
processes, each one pays a fixed card cost before it holds any of its own
fields: the CUDA context, the memory the driver sets aside for the deep column
kernels, the compiled kernels and the lookup tables. With full physics at 118
levels that is about 2.3 GB per process on a 16 GB card, and more on a larger
card. `woof les-batch` builds every member of a plan inside one process and
steps them together on one card, so that part is paid once.

It is **experimental and opt-in**: nothing else in the engine calls it, and no
other run changes.

## What runs

Each member is the engine's ordinary idealized large-eddy model (the
`em_les`-style convective boundary layer of
`woof.verify.cases.convective_boundary_layer`), stepped by the ordinary
`woof.core.dycore.step`:

- closure `km_opt = 2` (1.5-order TKE) or `3` (3-D Smagorinsky), with
  `diff_opt = 2` and no boundary-layer scheme;
- sides `periodic` or `specified` (a walled domain with frozen boundaries);
- physics `dry` (prescribed surface heat flux), `thompson` (Thompson
  microphysics, MOST surface layer over water) or `full` (Thompson, RRTMGP
  long- and shortwave every `radt_minutes`, the MOST surface layer and the
  Noah land surface).

No member operation is changed. Members run side by side: each has its own
CUDA stream and memory pool (the ensemble's member CUDA scope), and either one
host thread each (`--scheduler threads`, the default) or one host thread that
steps every member in turn (`--scheduler lockstep`).

## A plan

```toml
[les]
nx = 117            # ny defaults to nx
nz = 118
dx = 120.0          # m
ztop = 4000.0       # m
dt = 0.6            # s
minutes = 60.0
km_opt = 2          # 2 or 3
lateral = "periodic"    # or "specified"
physics = "full"        # dry, thompson or full
radt_minutes = 1.0
history_interval_s = 600.0   # 0: first and last frames only
warm_steps = 15              # stepped before timing starts
check_interval_steps = 100   # health check and progress line
write_history = true
write_restart = true

[member_defaults]       # optional, shared by every member
lat = 37.7
lon = -84.1

[[member]]
seed = 1                # initial perturbation of the lowest four levels
heat_flux = 0.24        # K m/s, the prescribed flux (dry and thompson)
tsk = 300.0             # K, skin temperature (full)
landmask = 1.0          # 1 land, 0 water (full)
soil_moisture = 0.30    # (full)
lat = 37.7              # radiation latitude
lon = -84.1             # radiation longitude
start = 2012-06-02T18:00:00   # radiation clock

[[member]]
seed = 2
start = 2012-06-02T20:00:00
```

Instead of `[[member]]` rows, `[les_batch] members = N` repeats the defaults
N times with seeds 0 to N-1.

## Running it

```bash
woof les-batch run plan.toml --out runs/les        # every member, one process, one card
woof les-batch run plan.toml --out runs/alone --alone 3     # member 3 alone (the reference)
woof les-batch compare runs/les runs/alone         # byte comparison, member by member
```

Output: `member####/wrfout_d01_<time>` history frames, a final restart
archive `member####/gpuwmrst_final.npz` and `member####/member-receipt.json`,
plus `les-batch-manifest.json` for the batch.

The first history frame is the start state. Its near-ground fields, which no
surface scheme has written yet, are diagnosed from the start state's own
columns: `T2` and `TH2` are the temperature and potential temperature
extrapolated to the ground from the lowest three levels, `Q2` is the lowest
level's water vapour and `PSFC` the ground pressure. Its `OLR` (full physics)
is the first radiation call's, which radiates the start state, so the first
frame is written after the first step. Later frames, the restart and the
forecast do not change with this.

The last progress line gives the batch rate from the run's own clock:

```
les-batch: 32 of 32 members completed; timed stepping ... s wall for ... model s in total: ... model hours per card-hour
```

A member that fails or goes non-finite is written off alone (its receipt names
the step and the reason); the others keep going.

## Identity

Each member is the same run as that member alone: `compare` checks every
array of the final restart archive and every variable of every history frame,
byte for byte. With strict numerics (`GPUWM_WRF_EXACT=1`) for both runs the
comparison is the proof the engine's identity gates use.

## Measured

One NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB), gpuwm 3.0.9 with
this door, 117 x 117 x 118 at 120 m, dt 0.6 s, `km_opt = 2`, periodic, full
physics, default numerics. Rates are model hours per card-hour from each run's
own lines (`tools/les_throughput.py` for the separate processes).

| how the card was used | members on the card | model hours per card-hour | card memory at peak |
|---|---|---|---|
| one run alone | 1 | 25.96 | 6,580 MiB |
| 12 separate processes under MPS | 12 | 31.83 | 78,918 MiB |
| 14 separate processes under MPS | 14 | 32.63 | 80,413 MiB |
| `les-batch`, threads, Python 3.12 | 32 | 29.19 | 92,253 MiB |
| `les-batch`, threads, free-threaded Python 3.14t | 32 | 30.30 | 91,581 MiB |
| `les-batch`, lockstep | 32 | 25.35 | 90,667 MiB |

So on this card the batch holds about twice as many members as separate
processes under MPS, at 0.89 to 0.93 times their best measured rate, and 1.12 to
1.17 times one run alone, without an MPS daemon. It does not run faster than MPS: one
run alone already reaches 80 % of the best rate measured on this card, so the
card itself, not the per-process overhead, sets the limit at this shape.

Identity, same card: 4 members (full physics; and `km_opt = 3` with specified
sides) and all 32 members (full physics) are byte-identical to the same members
run alone in default numerics; 4 and 32 members with Thompson physics are
byte-identical in strict numerics. Strict numerics with RRTMGP is refused by the
engine itself for this low-topped column (its strict long-wave route holds at
most 128 layers including the buffer above the model top; a 40-level case of
this kind already needs 194).

## What it refuses

- `km_opt` other than 2 or 3 (this door is for the large-eddy closures);
- terrain that differs between members (the idealized builder is flat);
- unknown plan keys, a run length or history interval that is not a whole
  number of steps.

The packed member-axis kernels of `woof.ensemble.prepared_batch` (one kernel
launch for all members) still bind only `km_opt` 1 and 4 and refuse the
large-eddy closures by name.
