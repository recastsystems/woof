# Storm-scale long-step switches (`WOOF_STORM_SCALE_FAST`)

Every switch on this page is **off by default**, experimental, and changes forecast values when enabled.
With all of them off, every forecast and restart checkpoint is byte-identical to stock `woof`.

The long step no longer needs a switch: since 3.1 `woof domain` writes it into every new file whose grid is 4 km
or finer (`max_time_step` 12 s per km, `zadvect_implicit = 1`, `w_crit_cfl = 2.2`, `target_cfl = 2.5`,
`target_hcfl = 1.1`; `docs/public/CONFIGURATION.md`). Written that way it also runs on nests, several cards and
tiles, and the terrain clock and the health recovery can still shorten it. The switch below is for a file that does
not carry those lines.

These switches are **not** turned on by `GPUWM_FWD_SPEED=1` or `WOOF_FWD_SPEED_ALL=1`: they change
timestep size, physics cadence, or column radiation refresh rules rather than kernel-level arithmetic.

## Three strictly separable switches (long step first)

| Switch | Role | Default sub-settings when enabled |
|---|---|---|
| `WOOF_IEVA_LONG_STEP` | Enables Wicker & Skamarock (2020) implicit-explicit vertical advection (`ieva`) on the final RK3 stage and lifts the single-domain storm-scale adaptive step ceiling to `36 s` (`w_crit_cfl = 2.2`, `target_cfl = 2.5`, `target_hcfl = 1.10`, `max_inc_pct = 10.0`). | `WOOF_IEVA_LONG_STEP_MAX_DT=36.0`, `_W_CRIT_CFL=2.2`, `_TARGET_CFL=2.5`, `_TARGET_HCFL=1.10`, `_MAX_INC_PCT=10.0`, `_SOUND_SPEED=300.0` |
| `WOOF_MULTIRATE_PHYSICS` | Conservative multi-rate surface/PBL (`SFCLAY+LSM+PBL`) and optional microphysics decoupling with exact accumulated `dtbl = sum(dt)` / `dt_mp = sum(dt)` on adaptive clocks. | `WOOF_MULTIRATE_PBL_STEPS=2`, `WOOF_MULTIRATE_PBL_EXTRAP=hold`, `WOOF_MULTIRATE_MP_STEPS=1` (zero-ripple MSLP default), `WOOF_MULTIRATE_MP_SMOOTH=0` |
| `WOOF_SPARSE_RADIATION` | Physics-gated sparse-column radiation (Delta-Rad): evaluates full radiative transfer only on columns whose CWP, IWP, skin temperature, albedo, terminator/low-sun geometry, or refresh age changed, and analytically scales cached shortwave heating/fluxes by `coszen_now / ref_coszen`. | `_CWP_EPS=0.010`, `_IWP_EPS=0.010`, `_REL=0.20`, `_TSK_EPS=1.5`, `_ALB_EPS=0.02`, `_MAX_AGE=5`, `_LOW_SUN=0.06` |

## Named fast profile: `WOOF_STORM_SCALE_FAST`

`WOOF_STORM_SCALE_FAST=1` composes two of the switches:
- `WOOF_IEVA_LONG_STEP=1` (`36 s` adaptive ceiling with IEVA)
- `WOOF_MULTIRATE_PHYSICS=1` (`N_pbl = 2`, `N_mp = 1` for zero-ripple MSLP)

Sparse radiation is not part of the profile: on both cases it was timed on it saved no wall time (below).
`WOOF_SPARSE_RADIATION=1` beside the profile still adds it.

Set either profile switch to `0` to keep that part off under the profile:

```bash
# Long step alone (likeliest future default for 3 km storm-scale runs)
WOOF_IEVA_LONG_STEP=1 woof go case.toml

# Full storm-scale profile (clean zero-ripple N_mp=1 default)
WOOF_STORM_SCALE_FAST=1 woof go case.toml

# Maximum throughput with conservative 50/50 2-step microphysics spreading
WOOF_STORM_SCALE_FAST=1 WOOF_MULTIRATE_MP_STEPS=2 WOOF_MULTIRATE_MP_SMOOTH=1 woof go case.toml

# Profile with sparse radiation added
WOOF_STORM_SCALE_FAST=1 WOOF_SPARSE_RADIATION=1 woof go case.toml
```

### What each part measured

On the 3 km 200 x 160 x 49 HRRR-route case (GFS 2026-12-03T12) over 6 h, on a 16 GB card of compute capability
12.0 with nothing else running (three runs each, word-identical):

| Run | Steps (mean step) | Stepping wall time | Median per step |
|---|---:|---:|---:|
| Default | 914 (23.6 s) | 58 to 59 s | 52 to 55 ms |
| Long step alone | 604 (35.8 s) | 43 to 45 s | 60 to 61 ms |
| Long step with multi-rate physics | | 38 to 39 s | 53 to 54 ms |
| Long step, multi-rate physics and sparse radiation | | 38 to 39 s | 53 to 55 ms |

The profile runs at 1.5 times the default's pace. Sparse radiation bought nothing on this case, nor on a steep
3 km 300 x 240 x 49 case (GFS 2024-01-09T12) over 12 h, where it recomputed 55 to 96 percent of the columns at
each call.

### When `WOOF_SPARSE_RADIATION` could matter

No case has yet shown a gain (above). It skips work only in columns whose clouds, skin, albedo and sun did not
change since the last full call, so it can only pay where radiation is a large share of the step and most columns
stay unchanged between calls: short radiation intervals (`radt` of 5 to 10 minutes), RRTMG on the default
RTE+RRTMGP arm (`ra_lw_physics = 4`, `ra_sw_physics = 4`), and wide clear or slowly changing skies. Time it on
your case before you keep it on.

With a long `radt` (15 to 30 minutes), radiation is a small share of the step, and the long step and multi-rate
physics give the speedup.

### Multi-rate microphysics and MSLP smoothness

With `WOOF_MULTIRATE_PHYSICS=1`, `WOOF_MULTIRATE_MP_STEPS` defaults to `1` so microphysics runs every step with baseline-grade MSLP isobar smoothness along intense squall lines. Setting `WOOF_MULTIRATE_MP_STEPS=2` cuts microphysics calls in half; pairing it with `WOOF_MULTIRATE_MP_SMOOTH=1` splits `(post - pre)` 50/50 conservatively across steps `k` and `k+1`, conserving 100% of total latent heat and water mass while halving per-step diabatic pressure-perturbation impulses.

## Mid-cadence restarts

When any of `WOOF_MULTIRATE_PHYSICS` or `WOOF_SPARSE_RADIATION` is active, checkpoints carry their exact internal cadence accumulators (`step_idx`, `dt_accum`, `bldt_seconds`, AB2 rates, pending `mp_smooth` remainder arrays, and sparse-radiation reference snapshots) under the `"longstep/"` namespace. Resuming from a checkpoint written strictly between physics evaluations reproduces the uninterrupted run bit-for-bit (`0` differing words). When all switches are off, no `"longstep/"` metadata or arrays are written.

## Refusals (by name)

Every switch and the named profile are **refused by name** under:
1. `--numerics strict` and `GPUWM_WRF_EXACT=1`;
2. regional adjoint / launch-observer recording (`woof.core.ad_seams.HANDLER` or `woof.core.launch_observer.OBSERVER`);
3. nested domain trees (`len(domains) > 1` or `cfg.nested`): flat storm-scale `max_dt` overrides, held tendencies/deferred microphysics, and uncoupled radiation snapshots are single-domain only;
4. multi-card `[devices]` split runs (`tilestream`) and `[tiles]` streamed runs: `WOOF_IEVA_LONG_STEP` can raise `time_step_sound` past static split-slab halo widths, `WOOF_MULTIRATE_PHYSICS` pending remainders/accumulators are not halo-exchanged or stored in split checkpoints, and `WOOF_SPARSE_RADIATION` conflicts with `tilestream.radiation_halo` owned-column subsetting.
