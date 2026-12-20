# Fast mode: one switch

`GPUWM_FWD_SPEED=1` is the one switch for the fastest supported configuration of woof hex. Set it in the
environment of any door:

```sh
GPUWM_FWD_SPEED=1 woof hex global --row global-60km --source gfs --cycle 2024-05-21T00 --hours 48 \
  --work-dir run --geog "$GPUWM_WPS_GEOG"
```

Fast mode runs the GFS v17 column physics and several other parts in binary32 and changes forecast values in
their low digits (and convective rainfall more than that). For `gfs_v17` it is the default (below); for every other
suite it is experimental, and leaving it unset gives the default forecast. `--numerics strict` (the proof mode) refuses it by name, and refuses each member below when it is asked
for by its own switch.

Speed-ups that leave every forecast value unchanged are on by default and need no switch.

## The gfs_v17 default (0.7.6)

A plain `gfs_v17` run under the default fast numerics (the default suite of the global door and of `mesh-plan --global-mesh`, or `gfs_v17` named on any
door) takes fast mode without the switch: the door sets `GPUWM_FWD_SPEED=1` with the engine's three binary32 GFS
columns (`WOOF_SATMEDMF_FAST_FLOAT`, `WOOF_SATMEDMF_SCALAR_PROMOTE`, `WOOF_SAS_FAST_FLOAT`) and keeps the
experimental parts that move values (`WOOF_HEX_FAST_NATIVE_MATH`, `WOOF_HEX_FAST_GFS_FOLD`,
`WOOF_HEX_MOVING_BUDGET_GPU`) off unless they are named. It records `WOOF_HEX_GFS_V17_FAST_DEFAULT=1` in the run's
receipt and its first line says "binary32, the gfs_v17 default". A switch the user set is never overridden.

The way back to binary64, the default of 0.7.5 and the same bytes as before:

```sh
WOOF_HEX_GFS_V17_FAST_DEFAULT=0 woof hex global --row global-60km --source gfs --cycle 2024-05-21T00 --hours 48   --work-dir run --geog "$GPUWM_WPS_GEOG"
```

`GPUWM_FWD_SPEED=0` and `--numerics strict` (the proof mode against NOAA's Fortran) keep binary64 as well.
At 60 km (55 levels, 360 s, one 96 GB RTX PRO 6000 class card, GFS 2026-12-08 12Z) it runs 3.39 s a forecast hour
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
| `WOOF_HEX_FAST_NATIVE_MATH` | woof hex | CUDA binary32 math functions in the MPAS physics carriers |
| `WOOF_HEX_FAST_GFS_FOLD` | woof hex | gfs-sfcf averages and extremes in one binary32 kernel |
| `WOOF_HEX_MOVING_BUDGET_GPU` | woof hex | moving balance budgets on the card |
| `WOOF_GFS_V17_FP32_POOL` | woof | GFS v17 physics state in binary32 |
| `WOOF_GFS_V17_FAST_FORWARD` | woof | fast GFS v17 forward physics kernels |
| `WOOF_SATMEDMF_FAST_FLOAT` | woof | SA-TKE-EDMF boundary layer column in binary32 |
| `WOOF_SATMEDMF_SCALAR_PROMOTE` | woof | binary32 boundary layer column scalars kept in registers |
| `WOOF_SAS_FAST_FLOAT` | woof | SAS deep and shallow convection in binary32 |

Two size settings bound the fast path's scratch memory; the forecast's values do not depend on them:
`WOOF_HEX_MYNN_FAST_ARENA_MB` (default 3600) and `WOOF_HEX_FAST_TRANSPORT_BUDGET_MB` (default 1536).

On a limited-area mesh the fast dynamics (`WOOF_HEX_FAST_DYCORE`) also take these parts. Each leaves the forecast's
values the same, or the same to round-off in binary32 (the low bits), and none of them applies without fast mode:

- On one card, the acoustic substep runs the unfused pair (the rs/ts update, then the column solve) instead of the
  fused kernel. `WOOF_HEX_FAST_AC_FUSED_COL=1` asks for the fused kernel, `=0` for the unfused pair, on any route.
  Global runs and limited-area runs on several cards keep the fused kernel unless the switch is set.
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
| `GPUWM_HEX_GLOBAL_ACOUSTIC_FUSION` | older experiment; no measured run in this release |
| `GPUWM_HEX_FUSED_DAMP_RU_MULTI` | older experiment; no measured run in this release |
| `ARWEN_OCEAN_MIXED_PREC` | gpuwm-global ocean mixed precision: experimental in that package |

A forecast's receipt (`forecast-receipt.json`, key `speed_switches`) records every switch in these tables that
was set for the run, and `woof hex bench report` prints them.
