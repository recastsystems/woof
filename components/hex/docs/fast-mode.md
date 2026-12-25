# Fast mode: one switch

Fast mode is the default of every physics suite since 0.8.0 (of `gfs_v17` since 0.7.6). A plain forecast, regional
or global, runs the fast dynamics, transport and column physics; nothing has to be set.

The default of 0.7.13, for every suite, is one option away:

```sh
woof hex global --fast off --row global-60km --source gfs --cycle 2024-05-21T00 --hours 48 \
  --work-dir run --geog "$GPUWM_WPS_GEOG"
```

`--fast on|off` is an option of every command that runs a forecast. `WOOF_HEX_FAST_DEFAULT=0` in the environment says the
same as `--fast off`; the option wins over the environment. `--fast on` is what a plain run does, and it takes away an
environment that holds the default off.

Against that lane forecast values change in their low digits, and convective rainfall by more than that.
`--numerics strict` (the proof mode, which matches the reference and computes in binary64 where the reference does)
takes none of it: its source text and its bytes are those of 0.7.13. It refuses `GPUWM_FWD_SPEED=1` by name, and each
member below when it is asked for by its own switch.

The door sets `GPUWM_FWD_SPEED=1` and the engine's words for a run that names neither, and
`WOOF_HEX_FAST_DEFAULT=1` beside them, so every process the run starts holds the same words. `GPUWM_FWD_SPEED=1` set
by hand is the same configuration. A switch the user set is never overridden. A fast part that a run does not take is
named on one line of its log, with the reason (`fast mode: <part> not taken: <why>`), and in the run's receipt under
`fast_parts_not_taken`. At its end a run also names each part its shape calls for that never ran, and the receipt lists the
parts that did under `fast_parts_taken`.

### Several cards

A run on several cards (`--devices 0,1`), or with several ranks on one card, takes every part that one card takes:

- The replayed dynamics: a rank's step is one CUDA graph up to each halo exchange, the exchange itself, then the next
  graph. The work that runs beside an exchange is a graph too. One card and a rank follow the same rule of size, on the
  cells their card steps.
- The fast scalar transport, in regions as on globes. Its halo exchanges are those of the reference path, in its order.
- The column schemes in binary32, the boundary ring kernels, the resident wind reconstruction and the rest as on one card.

Each rank's receipt lists its own `fast_parts_taken` and `fast_parts_not_taken`; on the WOOF-ArWen route the run's receipt
holds them under `rank_fast_parts`. `tests/test_plain_run_takes_every_fast_part.py` runs one start on one card and on two
ranks and fails when a rank leaves a part out. `--numerics strict` on several ranks gives one card's words, every one.

## Binary32 throughout

A default run computes in binary32: the dynamics, transport and boundaries, every column scheme of every suite, the
physics carriers between them, the maps' diagnostics and the step's health checks. Strict numerics computes in binary64
where the reference does, and with the C library's own functions; a default run's text is made from the strict text by
one function (`woof.hex.mpasphys.binary32_source.default_text`), so the two stay one scheme.

- Land surface schemes use CUDA's accurate `expf`, `logf` and `powf` with exact division and with subnormals kept. The
  approximate `__expf` family is not used: in a trial it shut down evaporation and left tropical land 8.6 K too warm.
- The run's dry-mass record is summed in two binary32 words a column and added exactly on the host.
- `tests/test_default_is_binary32.py` fails when a default text holds a binary64 word, or when the engine's binary32
  pass (gpuwm 3.1.0 and later) cannot read a text a default run compiles.

The two suites that reproduce NOAA's fork of MPAS 8.3.1 (`rrfs_mesoscale_reference`, `rrfs_convection_permitting`) keep the
fork's own dynamics. These have one form and compute in binary32, the cell recovery and mesh scaling with CUDA's powf as
in the other suites; the column schemes take their fast forms as elsewhere, and the run's log says so on one line.

Binary64 words are left in the text of these parts, none of which a plain run takes: local time stepping, moving regions,
the column ocean, the wave model, chemistry, stochastic perturbations, the tropical-cyclone climate suite and CAM radiation.

A move of a moving region is made inside the forecast's own process, where the engine's binary32 pass is on. The kernels of
a move carry `-DGPUWM_PREPARATION_IDENTITY=1`, which tells the pass to compile them as they are written, in binary64
(`woof.hex.moving_cuda_work.BINARY64_OPTIONS`): the remap of mass and water is exact to binary64 rounding, and refuses a
column that is not. They run at a move and never in a step. `tests/test_moving_units_keep_binary64.py` fails when a kernel
of a move is without the mark. The flux records of local time stepping, where two step lengths meet, have no mark: a default
run compiles them in binary32, and strict numerics in binary64.

## gfs_v17

`gfs_v17` takes the same default as every suite. From 0.7.6 to 0.7.13 it kept `WOOF_HEX_FAST_NATIVE_MATH`,
`WOOF_HEX_FAST_GFS_FOLD` and `WOOF_HEX_MOVING_BUDGET_GPU` off; since 0.8.0 they are on with the rest, and `=0` on
each keeps it off.

The way back to binary64 for this suite alone, the default of 0.7.5 and the same bytes as before:

```sh
WOOF_HEX_GFS_V17_FAST_DEFAULT=0 woof hex global --row global-60km --source gfs --cycle 2024-05-21T00 --hours 48 \
  --work-dir run --geog "$GPUWM_WPS_GEOG"
```

The prebuilt kernels do not hold this suite's binary64 text: the first such run compiles it, about four minutes.
`GPUWM_FWD_SPEED=0` and `--numerics strict` (the proof mode against NOAA's Fortran) keep binary64 as well.
At 60 km (55 levels, 360 s, one 96 GB card, GFS 2026-12-08 12Z) it runs 3.39 s a forecast hour
with a warm kernel cache (hours 2 to 6 of a 6 h run, step times, hourly history written outside them), against 7.89 s
for the binary64 state on the same case (steps 2 to 30 of a 3 h run, cold cache); docs/gfs-v17.md has the rest.
Against the binary64 state at 60 km from GFS 2026-12-08 12Z, the two states agree to 0.1 K at the hottest land
cells of the dry-season known issue (docs/gfs-v17.md).

## Members

Each member follows `GPUWM_FWD_SPEED` when its own switch is unset. Its own switch set to `1` turns it on alone;
set to `0` it keeps that member off under `GPUWM_FWD_SPEED=1`. The words read by the engine (woof) are set by
the woof hex door when `GPUWM_FWD_SPEED=1` and the user left them unset.

| Switch | Read by | What it changes |
|---|---|---|
| `WOOF_HEX_FAST_DYCORE` | woof hex | fast dynamics, transport and acoustic kernels |
| `WOOF_HEX_FAST_IO` | woof hex | fast lossless history writer |
| `WOOF_HEX_WARM_PARENT_INCLUDES` | woof hex | kernel cache keys hash parent-directory headers; on by default since 0.7.6, 0 turns it off |
| `WOOF_HEX_PREPARE_OVERLAP` | woof hex | kernel replay overlaps the physics init step |
| `WOOF_HEX_DEFER_RUC_SYNC` | woof hex | the RUC land preflight read is taken on step 1 only |
| `WOOF_HEX_VALIDATE_CADENCE` | woof hex | prep validation on step 1 and history steps only (0) |
| `WOOF_HEX_FAST_PHYSICS` | woof hex | every column scheme and carrier in binary32; `0` takes 0.7.13's text |
| `WOOF_HEX_FAST_NATIVE_MATH` | woof hex | CUDA binary32 math functions in the MPAS physics carriers |
| `WOOF_HEX_FAST_GFS_FOLD` | woof hex | gfs-sfcf averages and extremes in one binary32 kernel |
| `WOOF_HEX_MOVING_BUDGET_GPU` | woof hex | moving balance budgets on the card |
| `WOOF_GFS_V17_FP32_POOL` | woof | GFS v17 physics state in binary32 |
| `WOOF_GFS_V17_FAST_FORWARD` | woof | fast GFS v17 forward physics kernels |
| `WOOF_SATMEDMF_FAST_FLOAT` | woof | SA-TKE-EDMF boundary layer column in binary32 |
| `WOOF_SATMEDMF_SCALAR_PROMOTE` | woof | binary32 boundary layer column scalars kept in registers |
| `WOOF_SAS_FAST_FLOAT` | woof | SAS deep and shallow convection in binary32 |
| `WOOF_BINARY32` | woof | every kernel the engine compiles for the run in binary32 (gpuwm 3.1.0 and later) |
| `WOOF_FAST_DEFAULTS` | woof | the engine's own fast defaults: one-kernel RRTMG solvers and binary32 Thompson powers |

The column physics takes its work memory in turn from one block that lives as long as the run: the MYNN boundary layer
sizes it, and TEMPO and both radiation schemes borrow it when they run. `GPUWM_HEX_PHYSICS_BLOCK=0` gives each its own.
The run's native-physics-receipt.json holds the block's size under `physics_block`. Both radiation schemes run the
engine's one-kernel solvers up to 64 layers (longwave) and wherever the card has the shared memory (shortwave), which
store no array for each g-point; `WOOF_FAST_DEFAULTS=0` returns to the engine's ordinary solvers.

Two size settings bound the fast path's scratch memory; the forecast's values do not depend on them:
`WOOF_HEX_MYNN_FAST_ARENA_MB` (default: four blocks of 64 columns for each of the card's streaming multiprocessors, 3.2 GB
on a card of 170 at 59 levels and 1.3 GB on one of 70) and `WOOF_HEX_FAST_TRANSPORT_BUDGET_MB` (default 1536).

### The card decides the work areas

A run takes these full areas where it fits with them, and small ones (half of the first, 512 for the second) where it does
not. One line of its log says which and why:

```text
woof hex: work areas: small, because full ones ask 17,861 MiB free on a card and 15,610 MiB is free; with small ones the
run asks 14,330 MiB: the same forecast, a little slower
```

`mesh-plan`, the plan of every command, the count of cards and every refusal use the same rule: a card is refused only where
the small form does not fit either. `WOOF_HEX_FAST_SMALL_WORK=1` takes the small areas on any card, `=0` never takes them.
Both forms write the same bytes. On a card with nothing to spare radiation also works in narrower pieces: a forecast hour
of a 59,327-cell region took 9.4 s against 7.9 with `hrrrv5` and 21.5 s against 17.4 with `convection_permitting`.

What one card held, in MiB (one forecast hour, one 32 GB card; the small form with the memory held to little more than the
run needs). A run asks 10 per cent more than this:

| Run | Cells | Full areas | Small areas |
|---|---:|---:|---:|
| Region, 3 km, radius 324 km, plain command | 59,327 | 15,386 | 9,634 |
| Region, 3 km, radius 324 km, `hrrrv5` | 59,327 | 18,152 | 13,984 |
| Region, 3 km, radius 480 km, `convection_permitting` | 120,470 | 21,952 | 17,492 |
| Region, 3 km, radius 480 km, `hrrrv5` | 120,470 | 31,788 | 22,914 |
| Globe, 120 km, `convection_permitting` | 40,962 | 7,942 | 6,400 |
| Globe, 120 km, `hrrrv5` | 40,962 | 13,190 | 10,704 |
| Globe, 60 km, `convection_permitting` | 163,842 | 21,956 | 18,732 |
| Globe, 60 km, `hrrrv5` | 163,842 | 30,244 | 26,494 |

A price holds the forecast alone. The live maps drawn while the forecast runs see no card (`card_lease.CPU_ONLY`) and fill
their rasters on the CPU. The README's first globe (120 km, `gfs_v17`, 1 h, RTX 5090) asked 13,112 MiB, and its forecast
process held 13,022 MiB at its peak. No other process of the run was on the card while the forecast ran.
`tests/test_live_draws_hold_no_card.py` fails if a live draw is started with a card.

On a limited-area mesh the fast dynamics (`WOOF_HEX_FAST_DYCORE`) also take these parts. Each leaves the forecast's
values the same, or the same to round-off in binary32 (the low bits), and none of them applies without fast mode:

- The acoustic substep runs the unfused pair (the rs/ts update, then the column solve) instead of the fused kernel, on
  one card and on every rank that replays its dynamics. `WOOF_HEX_FAST_AC_FUSED_COL=1` asks for the fused kernel, `=0`
  for the unfused pair, on any route. Global runs keep the fused kernel unless the switch is set.
- At 59 levels (hrrrv5) the unfused column solve is the 59-level split solve: levels 0-41 of the forward sweep in
  shared memory, 42-58 in registers, the stage-3 w average written in one pass, the generic solve's arithmetic in
  its order. Compiled without contraction it gives the generic solve's words, every one; in fast numerics the
  compiler contracts multiply-adds differently, about 1.5e-7 of the field's largest value on 4,099 random columns
  (`tests/test_acoustic_l59_split_gpu.py`). `WOOF_HEX_ACOUSTIC_L59_SPLIT=0` keeps the generic solve.
- The scalar boundary stage keeps at most four scratch buffers per stream, keyed by shape, type and, on the per-thread
  default stream, the host thread, instead of keeping one more buffer at every change of shape.
- On a multi-rank run, a rank alone on its card keeps its idle memory pool blocks while at least a tenth of the card
  is free (the 15 % headroom and idle-set rules do not apply to it); ranks that share a card keep the default rules.
  Any of `WOOF_HEX_POOL_RELEASE`, `GPUWM_HEX_RELEASE_HEADROOM` or `GPUWM_HEX_POOL_RELEASE_MIN_BYTES` set restores the
  default rules. Memory handling only: no value depends on it.

## Not members

These change speed or behaviour and are not turned on by `GPUWM_FWD_SPEED=1`:

| Switch | Why it is not a member |
|---|---|
| `WOOF_HEX_P2P_HALO` | multi-card halo over GPU peer-to-peer: needs `=1` on top of fast mode and a card pair that allows it |
| `WOOF_HEX_FAST_WAVE5` | experimental: the Wave-5 dynamics and transport kernels, `gfs_v17` global runs only (docs/gfs-v17.md, "Wave-5 kernels") |
| `WOOF_HEX_HISTORY_WRITER_NICE` | experimental: the history writer processes' CPU priority; no measured gain |
| `WOOF_HEX_NO_ROLLBACK` | behaviour: removes the step rollback snapshots |
| `WOOF_HEX_DEFER_HEALTH_LEDGER` | behaviour: `=1` moves the scheme health refusal after the step commits |
| `GPUWM_HEX_SINGLE_PASS_CLAMP` | behaviour: one-pass WSM6 clamp |
| `ARWEN_OCEAN_MIXED_PREC` | woof global ocean mixed precision: experimental in that package |

A forecast's receipt (`forecast-receipt.json`, key `speed_switches`) records every switch in these tables that
was set for the run, and `woof hex bench report` prints them.
