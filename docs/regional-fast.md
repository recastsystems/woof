# Regional fast switches

Every switch on this page changes forecast values when it is on. Five of them are on by default in fast numerics
since 3.0.13 (next section); the rest are off by default and experimental. Strict numerics (`--numerics strict`) and
`GPUWM_WRF_EXACT=1` refuse each of them asked for by name: `woof go`, `woof run`, `woof sim` and the forecast
runners refuse a switch that is set on at their door, in one line, before anything is fetched or written. With all of
them off (`WOOF_FAST_DEFAULTS=0` and none set) every history variable of a forecast is word-identical to one without
them.

## On by default in fast numerics (3.0.13)

`GPUWM_RRTMG_FAST` (the legacy RRTMG lane), `WOOF_THOMPSON_FAST_POW`, `GPUWM_DYCORE_FAST_ACOUSTIC`,
`GPUWM_DYCORE_FAST_ADVECTION` and `GPUWM_DYCORE_FAST_DEFORMATION` are on in every fast-numerics forecast unless set
to `0`. Each applies only where its scheme runs (classic Thompson for the powers, legacy RRTMG for the radiation).

They apply in WOOF-ArWen's own doors: every `woof` command (and `python -m woof`), the two prepared forecast runners
(`woof-prepared-forecast`, `woof-prepared-tree-forecast`), and the library entry points `run_prepared_forecast`,
`run_prepared_tree` and the regional adjoint's `woof.ad.regional.attach()` (the PyTorch front calls it), which takes
the defect fixes and keeps the ordinary kernels of the five parts. Entering one sets `WOOF_FAST_DEFAULTS=1` in the
process, so the processes a run starts inherit it; a value already set is kept. A program that imports the engine's
physics directly (woof hex, for one) runs 3.0.12's arithmetic unless it sets a switch by name or
`WOOF_FAST_DEFAULTS=1`.

- Turn one off by name: `GPUWM_DYCORE_FAST_ADVECTION=0 woof go case.toml`.
- Restore the whole 3.0.12 default arithmetic: `WOOF_FAST_DEFAULTS=0 woof go case.toml`. On 3.0.13 every history
  variable of that run is word-identical to 3.0.12's default run (the files differ in the `GPUWM_VERSION` attribute).
  Defect fixes made since stay on.
- Strict numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint keep the ordinary kernels without a word; their
  history variables are word-identical to 3.0.12's. (Set by name, a switch is still refused there.)
- Under strict numerics, `GPUWM_WRF_EXACT=1` and `WOOF_FAST_DEFAULTS=0` the positive-definite limiter is the
  one-pass `pd_renorm_apply`. Its two-pass form writes the same words there but measured slower at working shape
  (0.56 to 0.76 times the one-pass speed at 500 x 400 x 49 and 674 x 540 x 50 on a 24 GB card of compute capability
  8.9; CHANGELOG 3.0.14), so it is not used in those modes.
- `GPUWM_RRTMG_FAST`'s RRTMGP reach is not part of the default: RRTMGP takes its fast form only with
  `GPUWM_RRTMG_FAST=1` set.
- A run records the fast defaults it has on: `report.json` key `fast_numerics_defaults` (`on`, `taken`, and
  `not_read` for a part its suite does not read, such as the Thompson powers under `mp_physics = 28`), and each
  history file's global attribute `GPUWM_FAST_NUMERICS_DEFAULTS`. A restored or strict run writes neither.

How far values move: the differences are round-off size. At 3 h on the 3 km 200 x 160 x 49 HRRR-route case
(`mp_physics = 28`, MYNN, RUC, legacy RRTMG; GFS 2026-12-03T12), the five against the ordinary kernels moved 2 m
temperature by RMS 0.019 K (largest 0.23 K, mean -0.00003 K) and surface pressure by RMS 0.28 Pa; a +0.001 Pa nudge to
one cell's dry-air mass moved them by RMS 0.019 K (largest 0.22 K) and 0.21 Pa, and two such nudges at different cells
differed from each other by the same amount. On the same box with classic Thompson, YSU and Noah, the five moved 2 m
temperature by RMS 0.0069 K and surface pressure by RMS 0.28 Pa against 0.0072 K and 0.32 Pa for the nudge. The
pattern is the same as the nudge's (a thin strip at the east boundary included), with no mean shift.
Speed: on a 16 GB card of compute capability 12.0 held alone, the 6 h 3 km 200 x 160 x 49 HRRR-route forecast
(legacy RRTMG and the three dynamical-core parts taken; `mp_physics = 28` does not read the Thompson powers) stepped in
a median 52 ms against 53 to 54 ms with `WOOF_FAST_DEFAULTS=0` (three interleaved runs each; trimmed mean 51.98 against
53.55 ms, 2.9 % less). Its whole run, start-up and history writing included, took 72.4 to 72.9 s against 72.5 to 76.1 s.

A run with any of them set (or with a gfs_v17 switch of docs/gfs-v17.md) says so on its console
(`note: experimental switches on ...`), names them in its `report.json` (`experimental_switches`) and in each history
file's global attribute `GPUWM_EXPERIMENTAL_SWITCHES`, as set (`NAME=value`). A switch set by name that the run's
suite does not read is said once (`note: ... is not read by this run`) and listed under `not_read` in the report.

`WOOF_FWD_SPEED_ALL=1` (3.0.13) turns every switch on this page on at once (next section).

Turn one on with its environment variable before `woof run`, `woof sim` or `woof go`, for example:

```bash
GPUWM_FWD_SPEED=1 woof run case.toml
WOOF_THOMPSON_F32=1 WOOF_REGIONAL_LES_FAST_LIBM=1 woof run les.toml
```

## Land-surface fixes on by default (3.0.16)

Two defects of WRF's own surface code are fixed in fast numerics at the same doors as the defaults above. Strict
numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint keep WRF's arithmetic word for word. Setting the name to `0`
keeps it in a fast run, and the run records that.

- `WOOF_MYNN_ZOLRI_SOLVE`: the HRRR surface layer (`mynn_sfclay_variant = "gsl_wrf39"`) searches for z/L in five
  passes and, where that is not enough, takes 8 x Ri (5 x Ri unstable), several times the root. The root is solved
  for there instead. On a 292 x 230 3 km winter forecast that was 89 of 276,666 stable land columns, where the heat
  flux ran at about half its value. Every other column keeps its words.
- `GPUWM_RUC_CANOPY_DRIP`: the water a full canopy sheds over snow. RUC drops it where rain falls on a pack with no
  fresh snow, and adds it as a depth to a rate where rain and snow fall together on partial cover. With a full canopy
  (LAI 4, 90% vegetation) that lost 19.5% of the rain, or added 185% of the precipitation, of a 20 s step.

## Every switch at once: `WOOF_FWD_SPEED_ALL=1` (3.0.13)

`WOOF_FWD_SPEED_ALL=1` turns on every switch on this page: it acts as `GPUWM_FWD_SPEED=1` for that group of six,
and turns on `WOOF_REGIONAL_LES_FAST_LIBM`, `WOOF_THOMPSON_F32`, `WOOF_THOMPSON_FAST_POW`, `GPUWM_RRTMG_FAST`,
`GPUWM_DYCORE_FAST_ACOUSTIC`, `GPUWM_DYCORE_FAST_ADVECTION`, `GPUWM_DYCORE_FAST_DEFORMATION`,
`GPUWM_DYCORE_FAST_SLOW` and `GPUWM_NEST_FAST_INTERP`. Set any of them to `0` to keep that part off. Each switch
applies only where its scheme runs. Strict numerics and `GPUWM_WRF_EXACT=1` refuse it by name. It covers the switches
on this page only; the experimental switches of other suites (the gfs_v17 suite's, docs/gfs-v17.md) are not in it.

```bash
WOOF_FWD_SPEED_ALL=1 woof go case.toml
WOOF_FWD_SPEED_ALL=1 GPUWM_RRTMG_FAST=0 woof go case.toml   # everything but the fast radiation
```

## The `GPUWM_FWD_SPEED=1` group (since 3.0.9)

`GPUWM_FWD_SPEED=1` turns on the six switches below together. Set any one of them to `0` to leave that
part off, or set one alone to `1` to turn on only that part.

| Switch | What it changes |
|---|---|
| `WOOF_REGIONAL_FAST_LIBM` | The regional physics units' software binary64 math words (YSU, revised MM5 and MYNN surface layers, Noah, RUC, Noah-MP, MYNN PBL, WSM/WDM/Morrison microphysics, Grell-Freitas and others) become CUDA's binary32 hardware math, and the acoustic Rayleigh damping uses `__sinf`. Since 3.0.13 it also covers the upper-level wind limiter's power, the Rayleigh damping of the map-factor column kernel and of `GPUWM_DYCORE_FAST_ACOUSTIC`'s fused kernel, and a mixed-scheme nest edge's Thompson-to-NSSL number diagnosis (binary64 `pow(x, 0.25)` becomes two binary32 square roots). It also takes the fast physics forms below. Thompson, the large-eddy closure and the RRTMG and RRTMGP solvers are not in it. The memory plan prices the fast Noah-MP images from their own frame readings (`tools/measure_noahmp_frames.py measure --fast-libm`; 456 B a thread at most on sm_89 and sm_120), as it prices the ordinary ones. |
| `WOOF_REGIONAL_DYCORE_FAST` | Fused face mass fluxes, the acoustic substeps replayed as one CUDA graph, cached unit map factors for the sixth-order filter. |
| `WOOF_REGIONAL_PHY_PREP_REUSE` | One fused kernel for the physics preparation (destaggered winds, heights) into reused scratch. |
| `WOOF_REGIONAL_YSU_REUSE` | YSU's column workspace and outputs reused across steps. |
| `WOOF_REGIONAL_RUC_DEVICE_EXNER` | RUC's 2 m Exner powers on the card instead of a host round trip. |
| `WOOF_REGIONAL_MYNN_SCRATCH` | MYNN's scalar-mixing workspace reused across steps. |

No whole-forecast speed for this group has been measured yet; 3.0.9 stated none.

### What `WOOF_REGIONAL_FAST_LIBM` also does since 3.0.13

- **Fast forms of five units.** MYNN PBL (all three generations), WSM6, P3, Grell-Freitas and Tiedtke
  (`cu_physics = 6`) are compiled from their ordinary files with a fast form laid over them as they are composed
  (`woof/core/kernels/fast/<file>.diff`; MYNN's through the shared loader's fast-libm hook, P3's in its own loader,
  the others in `woof/core/physics_fast.py`, so the shared loader is unchanged). Each form puts binary32 words
  beside the ordinary ones under the unit's own define (`MYNN_FAST_MATH`, `WSM6_FAST_F32`, `P3_FAST_F32`,
  `GF_FAST_MATH`, `TIEDTKE_FAST_MATH`), and adds kernels: MYNN's mass-flux plumes marched in registers without the
  plume scratch, its tendency and prediction kernels without local memory; a WSM6 column kernel held to 96
  registers that reads the step from device memory; Tiedtke at 128 threads a block. Morrison has no fast form: its
  driver and kernel are frozen for `mp_physics = 10`, and it keeps the fast libm words it had. The ordinary files are
  not changed: a default or strict process compiles exactly what it compiled before. A hunk that no longer matches its
  ordinary file is refused by name, and so is a physics parameter whose literal the fast form repeats.
- **Binary32 intermediates.** MYNN's, Noah's and the wrf_461 YSU unit's (`ysu`, with its topographic-drag header)
  binary64 intermediates (`AD_WIDE`) and MYNN's `atanf` become binary32. YSU's default wrf_480 generation (`ysu_480`)
  keeps its binary64 intermediates.
- **More units.** The 1980s Kain-Fritsch (`cu_physics = 99`), both Tiedtke schemes, Dudhia shortwave, the legacy RRTMG
  solar geometry and nest microphysics take the fast libm words.
- **Multiply-adds.** The fast WSM6 unit and the WSM family's fast build compile with contraction (the ordinary units'
  no-FMA request serves the WRF column oracles, which grade the ordinary build).
- **CUDA graph.** The WSM6 call is recorded once and replayed; its column kernel reads the step from device memory,
  so a changed adaptive step needs no new graph. MYNN has no graph: its call cuts a 3 km domain into column pieces.

`WOOF_PHYSICS_CUDA_GRAPH=0` turns every physics graph off (the calls run eagerly, with the same arithmetic). A graph is
also off on a card that two threads share (two slabs of a split run on one card).

## Binary32 Thompson: `WOOF_THOMPSON_F32=1` (3.0.10)

The classic Thompson scheme (`mp_physics = 8`, the WRF 4.6.1 generation) keeps WRF's binary64 collection
and freezing tables and does its rate arithmetic in binary64. On cards whose binary64 rate is 1/64 of
binary32 (RTX 5090, RTX PRO 6000, the B300 class) each of those instructions runs at that rate. With the switch on the scheme runs as a
separate unit whose tables, rates and constants are binary32: its compiled code for compute capability 12.0
has no binary64 instruction (6,442 before). The tables are copied to binary32 once per card.

Since 3.0.13 the switch also covers the aerosol-aware scheme (`mp_physics = 28`): its five units are compiled as
binary32 units (`thompson_aerosol_<unit>_f32`: every `double` a `float`, binary32 literals, a subnormal literal 0 and
one beyond binary32 its largest value, the binary64 rounding words and libm calls their binary32 forms, and the
scheme's add, subtract, multiply and divide words plain operators, so multiply-adds contract). Its snow and graupel
fallout runs one thread per column, which since 3.0.13 is also the default form for `mp_physics = 28` in every
numerics mode (the same words as the level-parallel form it replaced).
Since 3.0.17 every binary32 unit is rewritten from the source the same run compiles without the switch, so it keeps
the run's limiter: in a fast run that is Thompson's closed limiter (`WOOF_THOMPSON_CLOSED`, on by default), and
WRF's with `WOOF_THOMPSON_CLOSED=0`. Before, the aerosol-aware units were rewritten from the kernel files as
written and kept WRF's limiter, which creates water, while the run without the switch did not. On compute
capability 12.0 the closed limiter's bound picks are integer-pipe code on binary64 words; the binary32 unit takes
their portable form.
On steps without a reflectivity diagnostic and without moist potential temperature, the aerosol-aware call is recorded
once as a CUDA graph and replayed (fixed and adaptive steps, with or without a named profile); its binary32 kernels
(the classic unit's among them) read the step from a module word the graph sets, so a changed adaptive step needs no
new graph. The classic call runs without a graph: its adapter makes array temporaries, which a capture cannot
allocate. With `thompson_cloud_surface_booking`, the booked column water is summed in binary32 in one kernel (gated by
`thompson_f32.enabled()` and refused under strict numerics).
`GPUWM_FWD_SPEED=1` does not turn this switch on.

Not covered: the WRF 4.4 generated column route and TEMPO. With
moist potential temperature (`use_theta_m`) the adapter's entry and finish kernels keep the ordinary unit. The
regional adjoint refuses the switch by name.

## Large-eddy closure math: `WOOF_REGIONAL_LES_FAST_LIBM=1` (3.0.10)

The TKE closure (`km_opt = 2` and `3`: calculate_N2 and tke_km) and the `km_opt = 5` closure call float32
math words that compute in binary64, on every cell of every step. With the switch on they use CUDA's binary32
`powf`, `expf` and `logf`; their compiled code for compute capability 12.0 has no binary64 instruction
(892 and 587 before). The units keep their IEEE division and square root. Since 3.0.13 the closure units' fixed
0.5 and 1.5 powers are taken as square roots: the stable mixing length's `(|g/theta dtheta/dz|)**0.5` is `sqrtf`, and
the dissipation's `tke**1.5` is `tke * sqrtf(tke)`. `GPUWM_FWD_SPEED=1` does not turn this switch on.

## Fast legacy RRTMG: `GPUWM_RRTMG_FAST=1` (3.0.12)

The legacy RRTMG lane (`ra_lw_physics = ra_sw_physics = 4`, or `ra_physics = 4`, with
`ra_rrtmg_variant = "rrtmg_legacy"`) rounds every shortwave and longwave operation as WRF's Fortran does. Its shortwave
solves each g-point in its own thread with its profiles in global memory; its longwave march and flux sums run as one
kernel, one block per column, the radiances in shared memory and summed in WRF's order
(`rlw_rtrn_march_accum_ordered`, 3.0.12). With the switch on, both engines compile a second module, assembled from the
ordinary one when the first radiation call runs; the ordinary modules are not changed:

| Part | What it changes |
|---|---|
| Shortwave solver | The spectral solver and the band sums run as one kernel, one block of 128 threads per column (the 112 g-points), with the upward sweep in shared memory. It replaces `rsw_spcvmc_gpt_b` and `rsw_spc_accum_b` and their per-g-point slabs. A column with no subcolumn cloud stops after its clear-sky pass. Columns whose two profiles do not fit the shared memory the card grants a block on request keep the ordinary pair: deeper than 108 layers on cards that grant 96 KiB or more, deeper than 71 layers on cards of compute capability 7.5 (64 KiB). |
| Longwave march | `rlw_rtrn_march_accum_fused` replaces `rlw_rtrn_march_accum_ordered`: also one block of 160 threads per column, but the sums are reduced across the block (warp shuffles) instead of in WRF's band order, and a cloudy layer's gas source is formed as (Planck fraction x source) x transmittance from the untabled optical depth. Columns deeper than 64 layers take the ordered kernel, compiled with the fast arithmetic below. |
| Arithmetic | In both modules the round-to-nearest words become plain operators the compiler may fuse into multiply-adds; shortwave division becomes `__fdividef`; the software binary64 `logf`, `expf` and `powf` become CUDA's binary32 ones; the shortwave's exponential table lookups become `__expf`. |

The band sums are added in a different order, the shortwave multiplies by the reciprocal of the cosine of the zenith
angle where the ordinary solver divides by it, and the arithmetic above rounds differently, so every flux and heating
rate moves and the forecast with them. `GPUWM_FWD_SPEED=1` does not turn this switch on. Its group is the six switches
above, and its fast libm leaves RRTMG longwave out on purpose.

### RRTMGP under `GPUWM_RRTMG_FAST` (3.0.13)

The switch also covers RRTMGP (`ra_lw_physics = ra_sw_physics = 4` with the RTE+RRTMGP variant): its solver and McICA
units take their fast form (`kernels/fast/rrtmgp_rte_default.cu.diff` and `rrtmgp_mcica.cu.diff`, composed when the
units are loaded with `RRTMGP_FAST_MATH`): binary32 exponentials and divisions in the two-stream solvers, McICA masks
as one bit per g-point (a column with no cloud writes zeros and stops), and, without chemistry aerosols or staged
solvers, one kernel per column for the longwave gas optics and solve and one for the shortwave, on 50,000-column
chunks (both standalone and with a resident `SharedRRTMGPChunkWorkspace` attached). The McICA input checks and
gas-optics range validation stay. `GPUWM_FWD_SPEED=1` and `WOOF_REGIONAL_FAST_LIBM=1` leave RRTMGP alone.

## Algebraic powers in classic Thompson: `WOOF_THOMPSON_FAST_POW=1` (3.0.12)

The classic Thompson scheme (`mp_physics = 8`, the WRF 4.6.1 generation) forms its drop and crystal size slopes and its
rain fall speeds with library power calls whose exponents are constants. With the switch on, the scheme runs as a
separate unit whose source has:

- `powf(x, 1.0f / 3.0f)` replaced by `cbrtf(x)` (14 places);
- binary64 `pow(x, 3.0)`, `pow(x, 4.0)`, `pow(x, -5.0)`, `pow(x, 2.5)` and `pow(x, -3.5)` replaced by products of `x`,
  still in binary64 (19 places);
- `powf(x, 3.0f)` replaced by `x * x * x` (2 places).

On a 24 GB card of compute capability 8.9 the binary64 products are within 5 units in the last place of the `pow` they
replace and `x * x * x`
within 2 of `powf(x, 3.0f)`. `cbrtf` is within 1 unit of the true cube root; `powf(x, 1.0f / 3.0f)` raises to the
binary32 one third and lies up to 9.5 units from it, so the two differ by up to 10 units. No form equals the call it
replaces, so the forecast moves.
With `WOOF_THOMPSON_F32=1` set as well, the binary32 unit is built from the rewritten source. Not the WRF 4.4 column
route, `mp_physics = 28` or TEMPO: on those a run that sets it says once that it does not read it. With moist
potential temperature, the adapter's entry and finish kernels keep the ordinary unit. The regional adjoint refuses the switch by name. `GPUWM_FWD_SPEED=1` does not turn it on.

## Dycore acoustic columns: `GPUWM_DYCORE_FAST_ACOUSTIC=1` (3.0.12)

The acoustic substep runs two column kernels. With the switch on, the mass, theta and Omega update forms the
stage's reference mass divergence once, on the first substep, and reads it back on the later substeps (the winds and
the stage-start mass it is built from do not change within a stage); it takes one reciprocal of the map factor and
copies the old theta and pressure in the same pass. The w-phi solve runs as two column passes in registers: the
forcing with the forward sweep, then the backward sweep with the Rayleigh damping, the geopotential update and the
pressure diagnosis. The reassociated arithmetic moves values at the 1e-7 relative level per call. It applies to
map-factor domains with specified or periodic lateral boundaries; radiative open boundaries and the joined column
launch keep the ordinary kernels. `GPUWM_FWD_SPEED=1` does not turn this switch on. The regional adjoint refuses it
by name.

## Dycore scalar advection: `GPUWM_DYCORE_FAST_ADVECTION=1` (3.0.12)

On a domain with specified lateral boundaries at fifth-order horizontal advection, the scalar flux divergence shares
each x face flux across a warp and each y face flux through shared memory, so every face is formed once, and the 1/60
and 1/12 of the fifth- and third-order stencils become reciprocal multiplies (the advection unit compiled with
`GPUWM_ADVECTION_RECIPROCAL`). In RK stages 1 and 2 the same kernel writes the coupled update of each moisture species
that has no lateral tendency of its own (not qv), so its tendency array is never written or read. The u momentum flux
divergence uses the same reciprocals. The positive-definite limiter of the last stage forms each cell's scale once,
into one more domain-sized scratch field that the memory plan prices only with the switch on, and writes the same
words as the one-pass limiter. Where the last stage allows it (no IEVA, no exported qv forcing for cumulus 16,
fifth-order horizontal advection) the limiter instead runs as three kernels of its own: the six face fluxes with
1/dt taken once and the stencils' 1/60 and 1/12 as reciprocal multiplies, then each cell's low-order divergence
stored once beside its scale, then the limited divergence read back from that store with the specified-zone ring
excluded and the coupled update with its clamp in the same pass. That needs a second planned domain-sized field
and moves values at the 1e-7 relative level. `GPUWM_FWD_SPEED=1` does not turn this switch on. The regional adjoint
refuses it by name.

## Smagorinsky deformation: `GPUWM_DYCORE_FAST_DEFORMATION=1` (3.0.12)

With `km_opt = 4` each step forms WRF's deformation tensors D11, D22 and D12 for the Smagorinsky coefficient. With
the switch on they come from `wrf_smag_deform_fast`: one thread per mass cell on a 32 x 8 block, the 1/g of each
slope folded into the grid spacing once per thread, the vertical interpolation pairs formed only where they are read,
and the unit compiled with contracted multiply-adds and flushed subnormals (the ordinary unit is IEEE). On synthetic
terrain-following fields the tensors differ from the ordinary kernel's by at most 1.1e-6 of their largest value, so
the forecast moves. The ordinary kernel keeps the diff_opt = 2 TKE route, the km_opt = 5 package and the ensemble
batch. Strict numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint refuse it by name; `GPUWM_FWD_SPEED=1` does not
turn it on.

The ordinary kernel (`wrf_smag_deform`, the one strict numerics, `WOOF_FAST_DEFAULTS=0` and `GPUWM_WRF_EXACT=1`
take) launches on the same 32 x 8 block since 3.0.14 (`dycore.launch_wrf_smag_deform`, every route but the ensemble
batch). It computes each cell from its inputs alone, so the shape changes no word; only its time changes.

## Nest boundary interpolation: `GPUWM_NEST_FAST_INTERP=1` (3.0.13)

Each parent step a nest's boundary tables are interpolated from the parent (WRF's `bdy_interp1`): the SINT
interpolation is compiled without multiply-add contraction so it rounds like its binary64 mirror, and the boundary
tendency multiplies by the reciprocal of the parent step in binary64. With the switch on, the tables come from a
second build of the same unit with contraction allowed and the reciprocal in binary32. The VALUE tables (the child's
own boundary) do not change; the TENDENCY tables move at the binary32 rounding level, and the nest's forecast with
them. Feedback, nest initialization and preparation keep the ordinary unit. Strict numerics and
`GPUWM_WRF_EXACT=1` refuse it by name; `GPUWM_FWD_SPEED=1` does not turn it on.

## Dycore large-step forcing: `GPUWM_DYCORE_FAST_SLOW=1` (3.0.13)

Each Runge-Kutta stage forms the large-step forcing of the acoustic system (the equation of state, the horizontal
pressure gradient, the w buoyancy, the Coriolis and curvature terms and the geopotential forcing) and seeds the
acoustic perturbations. With the switch on:

- the equation of state runs one thread per cell instead of one per column, with its power p0 x^(cp/cv) formed as
  `x * exp2f(0.4f * __log2f(x))` (hardware base-2 exponential and logarithm);
- the horizontal pressure gradient forms each cell's terms once and shares them with the x neighbour by warp shuffle
  and with the y neighbour through shared memory;
- the w buoyancy and the Coriolis and curvature terms run as one pass; with the Thompson schemes (`mp_physics` 8 and
  28) the w water loading reads the stage's moisture factor `cqw` instead of the six species;
- the geopotential forcing runs on a 3-D grid;
- the first stage's acoustic seed, whose time-t copies are the stage state, is written as zeros without reading
  anything; the later stages form it on one 3-D grid.

The sums are added in another order than the ordinary kernels' and the power is a hardware pair, so pressure moves at
the 1e-6 relative level and the forecast with it. It applies to map-factor domains with fifth-order horizontal
advection of scalars and momentum, dry potential temperature (`use_theta_m = 0`) and periodic or specified
lateral boundaries; anything else, and an IEVA stage (`zadvect_implicit = 1`), keeps the ordinary kernels. Strict
numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint refuse it by name; `GPUWM_FWD_SPEED=1` does not turn it on.

## Storm-scale long-step switches (separate profile, not in `WOOF_FWD_SPEED_ALL`)

The storm-scale long-step switches (`WOOF_IEVA_LONG_STEP`, `WOOF_MULTIRATE_PHYSICS`,
`WOOF_SPARSE_RADIATION`) and their named profile (`WOOF_STORM_SCALE_FAST`) are documented in
[docs/storm-scale-fast.md](storm-scale-fast.md). They are off by default, are **not** turned on by
`WOOF_FWD_SPEED_ALL`, and are refused by name under strict numerics, `GPUWM_WRF_EXACT=1`, regional
adjoint recording, nested trees, and `[devices]` / `[tiles]` runs.

## MYNN boundary layer: two experimental forms

Both are off by default, and a run without them is unchanged. Neither is a port of a WRF or NOAA build, and no forecast
skill has been measured with either.

- `GPUWM_MYNN_RADIATION_CLOUD=preserve` changes what radiation sees under MYNN subgrid cloud (`icloud_bl = 1`). WRF and
  the GSD fork set radiation's cloud fraction to MYNN's in every layer after the first step, so resolved cloud in a
  layer MYNN gives no fraction is radiated as clear sky. `preserve` keeps the larger of the two fractions and of each
  phase's water in every layer, on legacy RRTMG, RTE+RRTMGP and every other coupling that takes MYNN cloud. `wrf` is the
  default. On a 3 km December stratus forecast over the Ohio Valley it lowered surface sunlight by 31 W/m2 and 2 m
  temperature by 0.3 K at 4 h. Little of that is cloud the reference merge drops, which there is 7 to 9% of a thin ice
  path and no liquid: it is MYNN's subgrid water counted where it exceeds the resolved water, which WRF leaves out.
- `WOOF_MYNN_W30=1` replaces the transport and the plumes of `bl_mynn_version` `wrf_461` and `gsd_41`. The columns
  are solved in dry mixing ratios over dry-air mass with an implicit upwind mass flux; water is projected onto
  nonnegative vapour, liquid and ice of the same total instead of repaired; heat is an enthalpy flux. A TKE sink is
  taken implicitly, and TKE keeps the limits of the scheme it replaces: 0.001 to 150 m2 s-2 on `wrf_461`, a floor of
  0.0001 on `gsd_41`. The run's report counts the cells they hold (`mynn_w30_tke_limits`). Plumes are integrated in
  kinetic energy, a stalled plume stops alone, the surface heat-flux limiter is gone, and plume condensate is an
  equilibrium liquid and ice mix at any height, its ice transported as ice. A column that cannot go on (a value that
  is not finite, a layer with less water than its sinks take) stops the run and the message names the cause. It needs
  fast numerics; strict numerics, `GPUWM_WRF_EXACT=1`, an attached adjoint, `bl_mynn_cloud_tendency_form = "gsd_41"`
  and the generated `wrf_471` and `wrf_480` MYNN refuse it by name.
