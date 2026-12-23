# What the regional gradients measure

A descent direction depends on the model advanced inside the window, the
observations admitted at each time and the transform from controls to state.
Neither regional engine has a certificate for the derivative of the full
forecast. The production CUDA arithmetic here is single precision. A
double-precision sum reduces cancellation in a test but cannot restore
digits lost in that arithmetic.

## Checks on the 15 km grid

These results use 94,592 cells and 59 levels cut from the 2,621,442-cell
mesh. The spacing of the manufactured vertical grid is 300 m. The inputs,
directions and observations are constructed. The bounds below are observed
errors for these cases. They give no upper bound for an arbitrary analysis.
For two nonzero results the relative error divides the absolute difference
by the larger absolute value.

| Path | What changed or remains approximate | Measured effect |
| --- | --- | --- |
| Fast directed fluxes and divergence | Reverse gathers now read the peer's stored coefficient. Rescaling a rounded local coefficient could choose a different upwind cell. | A wind nearly tangent to one edge lost the entire incoming temperature sensitivity. The recovered FP32 coefficient is 0.0001620180846657604, identical to the forward weight. This construction measures severity only. |
| Fast one-step dynamics | The experimental state tangent differentiates eight fields with fixed geometry and background and the forward branch choices. | Nine step sizes from 1 to 0.0001 gave slope 1.999999999 and zero reported transpose discrepancy with the CUDA expressions compiled for a CPU in double precision. |
| Fast cloud humidity and composite reflectivity | Differentiate the cloud gate once. Keep the dependence of floored exponentials on the maximum and divide ties among maxima. | The cloud direction went from 0.500001 relative error to below 0.000001. A weak level in a column had a gradient of the wrong sign. A double-precision isolated test now recovers 5.714131721259614e-14. |
| Fast one-hour nonlinear solver | Mixed controls, 300 steps of 12 s, radar at steps 0, 150 and 300. Dense reflectivity, composite, cloud humidity, core and surface terms at the endpoint. Background thermodynamics and gates are fixed. | In the cloud-gradient repair run the initial relative error at step 0.01 fell from 0.195024 to 0.00017833. The initial costs and all ten perturbed costs were unchanged. After one iteration the RMS water-vapour increment went from 3.32708e-5 to 2.51441e-5 kg/kg. Cost after that iteration rose from 29094021.93 to 29112174.38. |
| 4dvar radar and relative humidity | Restore temperature, density and saturation paths. Block sensitivities through clipped vapour. | Previously missing directions gave relative error 1. Tested errors after repair were below 0.000219. |
| 4dvar infrared and lightning | Differentiate relative humidity and saturation at the active branch, and include density and the graupel floor. | Infrared humidity error fell from 0.995439 or less to below 0.000125. A false graupel contribution vanished. The formerly absent lightning density contribution agreed within 0.000009. |
| 4dvar surface diagnostics | Pressure and density contribute to stability and saturation. | Two previously zero responses agreed within 0.000458 on the varied columns. |
| 4dvar mixing, land and radiation | Return pressure, density, Exner and layer-mass gradients. Propagate momentum exchange coefficients by default. | Eight directions previously had relative error 1. With skin temperatures spanning 294 to 296 K the largest was 0.000369 or less. The uniform-column pressure and density checks still exceeded 0.005 at the tested steps. |
| 4dvar skin and soil controls | A copied padding entry must return its seed to the source column. | A padding-only seed previously gave zero instead of a live response. The two corrected relative errors were below 0.000001. Costs that never read that entry do not use this path. |
| Distributed halo packets | Every rank must agree on the transport and packet offsets even if it has no output seed. | Two ranks, on separate devices with host barriers, agreed exactly for integer-valued FP32 seeds on cells and edges with FP64 dot products. This covers four sparsity patterns. |

The one-hour cost differences reach a rounding floor. At steps 0.01,
0.001, 0.0001, 0.00001 and 0.000001 the corrected relative errors in the
cloud-gradient run were 0.000179, 0.001576, 0.145343, 0.344202 and 0.441331
or less, respectively. The remainder fell from 868.625 to 14.0254 and then
rose to 96.5053. A four-decade quadratic regime was absent. Before 1.2.7,
parallel radar scatter changed the last bits of gradients across repeats.

### Checks of the column formulas on the CPU

The following tests compile the same CUDA expressions for the CPU with
double arithmetic. An independent forward tangent propagates a value and
its directional derivative together through the forward expressions.
The dot test compares that tangent with the package reverse calculation.
The Taylor slope uses nine logarithmically spaced steps from 1 to 0.0001.
These are isolated checks on 94,592 manufactured columns. They leave out
launch order, device math, trajectory storage and inter-column transport.

| Operator | Levels | Previous relative dot error | Corrected relative dot error | Taylor slope |
|---|---:|---:|---:|---:|
| Boundary layer and surface layer | 28 | 0.20956 | 0 | 1.99892 |
| Shortwave and longwave | 59 | 0.01195 | 1.48e-16 | 1.99670 |
| Land | 1 | 0.01758 | 0 | 2.00055 |
| Surface diagnostics | 1 | 0.001515 | 2.03e-16 | 1.99729 |
| Radar reflectivity, five inputs | 59 | 1.27e-9 | 7.51e-16 | 1.99827 |

For a uniform 2 m temperature seed the pressure and density dot errors
were 0 and 1.66e-16. In the FP32 finite difference, all columns round at
the same points. Summing more identical columns cannot recover those bits.
In the radar test the previous error came from a shortened logarithm
constant in the promoted reverse formula. The FP32 host values and all
five FP32 sensitivities stayed bitwise identical.

## Limits by route

* `fast` uses its own transport, buoyancy, damping and fall speeds. It has no
  derivative of the full microphysics, land or radiation forecast. At an
  upwind switch, moisture floor, tie or limiter kink the selected branch
  can differ from a two-sided difference. A missing or reversed flux
  sensitivity can move an increment to the wrong cell.
* The two regional `4dvar` recipes ask 36 steps of 25 s and observations
  every five minutes. The window runs at 25 s where the engine admits that
  on the mesh, else at the longest whole second below the limit that
  divides five minutes (45 steps of 20 s where the smallest edge is
  2371 m), and again at a shorter step, with one line in the log, when the
  model leaves its valid range. Since 1.2.5 both size the device memory they keep
  from the mesh (`woof_rda.vram_need`) and send the tape to host memory
  beyond `--max-vram-gib`; before, both required 80 GiB free at entry and
  declined a device with 31.35 GiB free. Measured for a complete analysis
  with radar and surface stations (45 steps of 20 s, 125,667 cells x 59
  levels, one 32 GB RTX 50-series card, `--max-vram-gib 28.2`): card peak
  29.2 GiB,
  host memory 98 GiB. Along the first gradient the adjoint and central
  differences agree within 4.5e-3 over steps 0.1 to 3. Since 1.2.7 the
  gradient is the same bits on every run on the same card, build and
  input: every sum of the reverse runs in one fixed order
  (`woof_rda/engines/det_scatter.py`; `tests/test_repeatable_gradient_gpu.py`).
  Before, parts of the reverse added in the order the card's threads
  arrived. In five runs of one case its norm spread 0.1 % while the first
  cost was the same to the digit.
  The column test below omits dynamics and microphysics explicitly.
* The regional `4dvar` reverse holds the transport limiter's bounds (each
  cell's least and greatest value over itself and its neighbours) along
  the trajectory and differentiates its weights; it leaves out how the
  bounds move with the state. Before 1.2.6 it differentiated them, and on
  one 15-minute window of a summer storm (129,042 cells, one 32 GB RTX
  50-series card) the surface-station gradient was wrong at a few
  rain-shaft columns: along its own direction the adjoint gave 181,345 and
  centred differences 78,600 to 81,500 at steps 3 to 0.1, and one point
  under heavy rain carried a vapour gradient of 7.2e8, against 6.3e5 for
  the 99.99th percentile elsewhere, grown about 1.5 to 2 times a step by
  the reverse of the dynamics. Holding the limiter one kernel at a time
  located it: held in the bounds kernel alone, that point's vapour
  gradient is 5.2e5, and no other kernel held alone removes it. With the
  bounds held, on the same window (one 96 GB card at `--max-vram-gib
  27.8`, the dynamics tape in windows): surface stations alone, 118,911
  against 119,181 and 119,328 at steps 0.3 and 0.1 (relative 2.3e-3 and
  3.5e-3); the whole storm cost, 124,738 against 124,892, 123,816 and
  123,607 at steps 1, 0.3 and 0.1 (relative 1.2e-3 to 9.1e-3). The
  analysis of that window lowered the storm cost by 60 % in ten sweeps. On
  a 540 km case over Georgia (148,296 cells, radar terms only) the check
  agreed within 7.4e-4 with the bounds differentiated; it was not rerun
  with them held. `WOOF_RDA_HOLD_FCT_BOUNDS=0`, or the recipe's
  `hold_fct_bounds_ad: false`, differentiates them.
* The inner model uses a smooth microphysics twin and simplified boundary
  layer, land and radiation. The outer-model discrepancy has no measured
  bound. Freezing mixing coefficients removes feedback through mixing.
  Damping the microphysics reverse scales the contribution. Passing the
  seed through omits microphysical feedback. Disabled packages cannot
  transmit increments through their tendencies.
* The single-rank L-BFGS cost uses radar reflectivity, clear air, radial
  velocity, radar humidity, upper winds, upper temperature and humidity,
  dense surface observations, infrared and lightning when weighted and
  supplied. Direct stations are off by default. Set a positive
  `w_asos` in `run_preconditioned_lbfgs_window` or on every rank in
  `run_distributed_r2_lbfgs_window`. Supply a separate
  `obs_map[step]["asos"]` to include the experimental level-zero
  temperature, humidity and wind terms. Avoid duplicate dense surface
  reports. Pass global reports through `partition_obs_slot_for_rank`
  before calling the distributed solver. The rank check covers report
  ownership and cost routing only. The full distributed gradient for
  this option has no measured bound. The gridded composite placeholder remains zero and contributes
  no increment. A zero weight, including the default zero upper temperature and
  humidity weight in the solver function, removes the corresponding term.
  Observation selection, background bias corrections, interpolation
  indices and the initial clear-air weight adjustment are held fixed.
* The solver applies gradient clipping, preconditioning and control
  bounds after computing the raw gradient. Those steps modify the search
  direction. They do not certify the cost derivative. The distributed
  minimisation path of the regional route has no end-to-end bound here.
* The global driver checks its first gradient against one-sided
  differences at step 2e-4 of the control's scale before it minimises,
  and against centred differences at the steps given to `--fd-steps`
  (new in 1.2.6). On the 60 km globe (163,842 cells, 59 levels) from the
  GFS analysis of 31 March 2023 12Z with GDAS observations, as two ranks
  on one 96 GB card: on a 30-minute window of 5 steps of 360 s, centred
  differences gave 0.96, 0.79 and 0.92 of the adjoint's prediction at
  steps 1e-3, 3e-4 and 1e-4; on a 60-minute window of 10 steps, where the
  driver passes the microphysics seed through and holds the boundary
  layer's diffusion coefficients (its rule for windows over 30 minutes),
  0.87, 0.59 and 0.72 with the limiter's bounds held and 0.88, 0.59 and
  0.77 with them differentiated. Those ratios are the measured scope of
  the global gradient on that case. On the 15 km globe (2,621,442 cells,
  59 levels, the same analysis and observations) as eight ranks on eight
  96 GB cards, on a 15-minute window of 10 steps of 90 s, centred
  differences gave 0.99979, 0.99971 and 0.99984 of the adjoint's
  prediction at steps 1e-3, 3e-4 and 1e-4 (1.2.7, at the default budget of
  60 GiB a rank); from the 1.2.7 wheels the 60 km globe's 60-minute window
  gave 0.870, 0.611 and 0.752.
  Since 1.2.7 the global driver's gradient is the same bits on every run
  on the same card, build and input: every sum of its reverse runs in one
  fixed order (`woof_rda/engines/det_scatter.py`;
  `tests/test_global_repeatable_gpu.py`). Its log and receipt carry each
  gradient's digest (`g_sha`, `grad_sha`) and the exact cost (`J_exact`).
  On the 60 km globe two runs gave the same 9 gradient digests and the same
  analysis in all 156 variables; on the 120 km globe the same 9 and all 141.
* Holding the transport limiter's weights fixed in the reverse
  (`freeze_fct_limiter_ad`) gives a wrong gradient: on the storm window
  above the first gradient was 2.6e21 against centred differences of 3 to
  90, with the tuned reverse kernels on and off alike. It is off by
  default on every route; before 1.2.5 the global driver turned it on for
  windows over 30 minutes. `--freeze-fct-limiter-ad` is experimental.
  Holding only the bounds (above) is the default.

With atmospheric lateral boundary forcing off, the clamp is the identity
even on the extra cell and edge. Its reverse used to erase those seeds.
At 163,842 cells and 59 levels with a direction on two real entries and
the extra entry, the FP32 dot error was 0.9375 for all five atmospheric
arrays. It is now zero. With prescribed boundaries the 94,592-cell test
was zero both times. The surface clamp still fixes the extra skin and
soil entries. No impact was measured for costs confined to real cells.

## Reproduction and opt-in checks

From the package source directory, provide the unit-sphere 15 km mesh as
`MESH` and start with no `cut.nc` present. The CPU checks need a C++
compiler. Run the remaining checks only with the requested CUDA devices.

```sh
python tests/make_adjoint_cut.py "$MESH"
python tests/check_column_tangents.py woof_rda/engines/fourdvar/pbl_sfclay_lsm_rad_ad.py
python tests/check_reflectivity_tangent.py woof_rda/engines/fast/tempo_refl_gpu.py
python tests/check_fast_flux.py cut.nc
python tests/check_fast_tangent.py cut.nc
python tests/check_fast_tangent.py cut.nc gpu
python tests/check_fast_window_gpu.py 300 mixed 18
python tests/check_fast_window_gpu.py 300 qv 18
WOOF_RDA_TEST_COLUMNS=94592 python tests/test_observation_derivatives_gpu.py
WOOF_RDA_TEST_COLUMNS=94592 python tests/test_column_gradients_gpu.py
python -m pytest tests/test_repeatable_gradient_gpu.py
python -m pytest tests/test_global_repeatable.py tests/test_global_repeatable_gpu.py
python tests/check_surface_padding_gpu.py
python tests/check_boundary_adjoint.py
python tests/check_shm_adjoint_gpu.py 2
python tests/check_shm_adjoint_gpu.py 2 state
python tests/check_shm_adjoint_gpu.py 2 filters
python tests/check_shm_adjoint_gpu.py 2 stream
python tests/check_fast_seam_gpu.py 2
python tests/check_fast_seam_gpu.py 2 double
python tests/check_fast_window_gpu.py 300 mixed 18 five
python tests/check_inner_physics_gpu.py 1 control solver
python tests/check_inner_physics_gpu.py 1 control solver stations
python tests/check_inner_physics_gpu.py 12 control
```

The experimental `Mpas4DVarTrajectory.step_tl` takes a state, a direction
and the same three background arrays as `step_fwd`. All eight arrays in
each tuple are contiguous FP32 cell-by-level arrays on the active GPU.
The experimental `check_direction` argument of `solve_nl4dvar_window`
samples the initial cost along a flat control direction. Set `check_steps`
to select positive step sizes. The experimental `checkpoint_stride`
defaults to 1. Larger strides reconstruct intermediate states during the
reverse pass. No derivative check or replay is enabled by these additions
unless requested.

In the inner solver the experimental `check_direction` and `check_steps`
sample the initial control gradient before clipping and preconditioning.
A step whose two costs are equal is reported with `judged` false and no
relative error: a centred difference of exactly 0 tests nothing. Every
difference check in the package follows `woof_rda.engines.fdcheck`,
which counts such points as not judged, reports how many it judged and
passes only when it judged at least one and every judged point agrees.
On 94,592 manufactured columns with 59 levels, 36 steps of 25 seconds,
four observation times and 13 control blocks, the FP32 directional
error at a step of 0.03 was 1.54e-5 with nine observation costs and
1.16e-5 with direct stations added. With stations it rose to 0.0172
at 0.0001. One iteration decreased the cost by 3.2 percent. The solver
flagged that short run as degraded. These tests use the column physics
part of the inner trajectory and omit dynamics and microphysics.
The fast five-time test on the same horizontal and vertical shape
gave 1.41e-4 at 0.01 and 0.437 at 1e-6 in a one-hour window.

### One-pass stage-a reverse (experimental)

`WOOF_RDA_TEMPO_STAGE_A_REVERSE=adjoint` changes the stage-a part of the
microphysics reverse. The default runs one tangent pass per input field:
three passes in a dry cell, five with rain and five more with ice. The
switch replaces them with one reverse-mode pass per cell. That pass records
each binary operation on two different nodes of the cell and sweeps the
record back once from the 28 seeded outputs, in binary32.

The pass is its own module, cut from the twin's source. Without the switch
it is not built or run and the twin's source does not change. Any other
value stops the construction. Two kinds of cell run the per-field passes:
a cell with more than 512 record entries (reported), and a cell whose
branch flags differ from the forward's.

On the 129,042-cell, 59-level analysis on a 32 GB RTX 50-series card,
5,703,943 cells ran microphysics:

- **Time.** Stage a took 25.1 ms, against 61.6 ms for the per-field passes.
  The microphysics reverse took 82.9 ms, against 121.5 ms. Forward and
  reverse together took 100.5 ms, against 139.1 ms. Outputs repeated
  bitwise.
- **Adjoint against the per-field passes.** On seven random directions the
  products differed by 1.5e-8 to 8.9e-5 relative. Per field, the norm of
  the difference was 2.3e-8 to 1.0e-5 of the norm of the per-field result.
- **Primal.** The one pass's primal differs at round-off from the
  binary32 cell in about 2 percent of cells. The per-field passes share the
  tangent's primal. `<yabar, TL dx>` from the twin's tangent differed from
  `<xbar, dx>` by up to 8.9e-5 relative for the one pass, against 1.1e-7
  for the per-field passes. In three cells the branch flags differed; those
  cells ran the per-field passes.
- **Centred differences.**
  - Cell-by-cell centred differences in binary32 covered 25.1 million
    (field, cell) entries.
  - The one-pass reverse was off by more than 1 percent in 498 entries
    where the per-field passes were within it. The per-field passes were off
    in 1,500 entries where the one pass was within it.
  - Whole-domain directional differences gave the same best relative error
    for both reverses, to three digits.

### Observations at rank boundaries

A rank owns an observation if it owns the first cell of its horizontal
stencil. The other two cells can be in the halo. If a weighted cell is
absent, extend the halo or use one rank. An incomplete stencil now stops
the analysis. Substituting the first cell for a missing cell with weight
w moved w times the observation seed to that first cell, split across the
two levels. The error in the predicted value was w times the difference
between the two vertically interpolated values. There is no uniform
increment bound.

Run `python tests/check_rank_observations.py` beside the same cut.nc.
This CPU check compiles the observation CUDA expressions with serial
scatter. It uses two partitions, 94,592 cells and 59 levels, with one
synthetic report per cell. Four deliberately incomplete stencils used
to relocate weights of 0.2 or 0.3. The complete forward values were
byte-identical after the guard. For interpolation and Huber loss together,
the promoted dot error was 1.94e-16 and the Taylor slope was 2.0000
from 1 to 0.0001. In FP32 the dot error was 2.78e-9, the slope was
1.096 and the smallest relative remainder was 8.82e-8. This does not
bound concurrent device accumulation or the rest of the trajectory.

Run `python tests/check_rank_stations.py` with the same mesh. In a CPU
routing test with repeated cell IDs all 103,192 reports reached their
owner once. With the switch off, the first cost reduction had the same
bytes with and without the supplied slot. The test tags the station
cost by report count at the observation callback. It does not measure
the station gradient.

## Observation times

Both solvers require observation steps between zero and the final
step, including both endpoints. A fractional or unreachable index
used to shift or remove the entire slot contribution. No finite bound
on that missing gradient follows from the observation count. Fast
accepts multiple reports at the same step. Supply one entry in each
radar list per time, using `None` for an absent field. The regional
drivers refuse two separate slots rounded to the same step before
either slot can overwrite the other. At 25 s the slots are
steps 0, 12, 24 and 36, at 20 s steps 0, 15, 30 and 45. Run `python -m pytest tests/test_window_slots.py`.

## Two radar weights make the cost discontinuous

The regional clear-air term switches on above 0.5 dBZ and measures the
residual from zero. The fast composite term multiplies its weight by
2.5 above an overshoot of 0.15 dBZ. In either case, at the switch the
Huber loss is already positive for a nonzero weight. The cost jump per
report is the change of weight times the unweighted Huber loss at that
residual. The gradient on one side omits the jump. A centered difference
across it includes the jump divided by twice the perturbation. There is
no finite derivative or general bound on the resulting increment at
that point. A line search crossing it can reject a local descent step.

Run `python tests/check_radar_switches.py` on the CPU. These samples
start at the predicted observation, after interpolation or vertical
reduction. They use one valid zero observation in each of 94,592
columns. The clear-air weight is 0.8 with inverse error 0.25. The
composite weight is 3.5 with error 1.2 dBZ. The test compiles the Huber
kernel for serial accumulation and preserves single-precision constants.

| Term | Change in total cost from the switch to 0.000001 dBZ above it, FP64 promotion | Relative error of the centered gradient at the switch, step 0.00001 dBZ, FP32 and FP64 | Relative error 0.2 dBZ above the switch, step 0.1 dBZ, FP32 and FP64 |
| --- | --- | --- | --- |
| Regional clear air | 591.20237 | 1 in both | 2.67e-8 or less and 2.75e-16 or less |
| Fast composite | 3879.83634 | 0.999822 in both | 9.11e-8 or less and zero |

The selected clear-air gradient at the switch is zero. The promoted
composite gradient projected on a common increase is about 34,487.
The centered difference there is about 194 million at the smaller
step. The weights and the cost definitions are unchanged.

### Read the inner model's physics lists

The two lists report selected paths. A listed derivative can still be
approximate. In passthrough mode the microphysics seed passes through
unchanged and the heating feedback is lost. Damped mode on the tuned
zero-tape path blends the identity with the microphysics response. The
untuned reverse uses the full response even if damping was requested.
The omissions also name disabled heating and frozen diffusion terms.
Freezing momentum mixing removes the drag and momentum coefficient
response. Freezing all diffusion also removes the heat and moisture
coefficient response. None has a uniform relative error bound, since
the omitted path can supply the entire sensitivity or cancel another
path. These labels do not change the gradient or the forecast.

### Small widths in the smoothed TEMPO gate

The original single precision reverse squared a cubic ratio. At a
width of 1e-9 with positive amounts from 0.003 to 0.005 kg/kg, its
forward remained finite while more than five million reverse entries
became nonfinite. At 1e-18 both sweeps overflowed. Such a seed could
invalidate the entire gradient. For ratios above 2^21 the gate now
uses its rounded saturated value and the reverse evaluates the
complementary derivative with the reciprocal ratio.

In the CPU check of the kernel bodies on 94,592 × 59 points, both
widths gave finite arrays and the projected products matched at
printed precision. At width 5e-6 the outputs and reverse were unchanged
byte for byte and the discrepancy was below 4.57e-9 against a double
precision tangent. This checks the gate in isolation. It gives no
bound on the gradient through subsequent microphysics calls.

Run from the package root with a C++ compiler. Add `--gpu` for a CUDA run.

```sh
python tests/check_smooth_gate.py woof_rda/engines/fourdvar/pbl_sfclay_lsm_rad_ad.py
```

### Held diffusion over a 15 minute column window

Use `python tests/check_inner_physics_gpu.py 6 control cadence RLP`
beside the test cut. Replace RLP with a mode from the table. R means
radiation, L means land and P means the surface and boundary layer.
Radiation runs every sixth step when enabled. Its downward fluxes are
held between calls. This is a column test without dynamics or TEMPO.

The single precision test uses 94,592 columns, 59 levels, a 28 level
boundary layer, 36 steps of 25 seconds, 13 control blocks, the prior and
ten observation costs at steps 0, 12, 24 and 36. The state and observations
are manufactured. The slope uses the absolute scalar cost remainder at
nine perturbations from 0.1 to 0.00001. The relative error divides by the
larger magnitude of the centered slope and the projected gradient.

| Mode | Slope | Best relative error | Step |
| --- | --- | --- | --- |
| RLP | 1.134 | 0.000166 | 0.03 |
| RP | 1.243 | 0.000080 | 0.03 |
| RL | 1.489 | 0.000034 | 0.01 |
| R | 1.434 | 0.00000724 | 0.01 |
| LP | 1.299 | 0.0000368 | 0.0001 |
| P | 1.407 | 0.0000282 | 0.01 |
| L | 1.537 | 0.000112 | 0.01 |
| RLP_freeze_mom | 0.996 | 0.00249 | 0.0001 |
| RLP_freeze_all | 0.907 | 0.0434 | 0.0001 |

The initial and perturbed costs matched across all three RLP runs.
The directional derivative at step 0.03 was 108,767,950. The full reverse
gave 108,785,962. Freezing momentum coefficients increased that projection
by 647,217. Freezing all diffusion coefficients increased it by 5,325,187
and failed the 0.005 check. The negative gradient step in this direction
therefore changes even though the cost is unchanged. These numbers measure
one direction only. Neither hold is enabled by default.

### One hour with a rank boundary

The following probes use the 94,592 by 59 grid with manufactured
fields. They cover 300 steps of 12 s. Each half owns 47,296 columns
and sends 392. Both partitions ran on one device. These are measured
differences for this state and direction. An observation crossing a
switch in the cost can behave differently.

* In a two-part trajectory using single precision, the state and the
  tangent matched their whole-grid counterparts byte for byte. The
  relative transpose error was 3.48e-8. It grew to 0.322 when the
  reverse omitted the halo contributions. The vector remainder had
  slope 0.352 with a minimum relative value of 9.20e-8.
* In a diagnostic build with double arithmetic and double packets,
  the two products both printed 3145.070538091758. Over four decades
  the slope was 1.979 and the minimum relative residual was 4.68e-14.
  This precision is confined to a test build.
* A separate solver test used two local dynamics calls, one-ring gathers
  in every forward and replay step, and reverse additions to the owners.
  Observations and controls used the joined arrays. Across five observation
  times, the best centered error in double precision was 9.52e-12.
  The scalar slope was 2.00037 from 0.01 to 0.000001.
  Dropping just the reverse messages preserved all 19 sampled costs.
  The slope fell to 0.982 and the best centered error was 0.003875.
  A tolerance of 0.005 on that error alone would miss the defect.
  After one iteration the cost was 23,366.22 higher.
* With return messages, the relative Euclidean difference from the whole
  gradient across 44,647,424 controls was 1.84e-17 in the promoted test
  and 1.47e-8 in single precision. Without them, both differences were
  about 0.03184 and the water vapour increments differed by up to
  3.88e-5 kg/kg. Dropping messages is a deliberate fault in the test.
  The fast solver does not provide this partitioned route.

Repeated whole solves can differ in the low bits. On this case the
relative change in the control gradient was 1.15e-18 in double precision
and 1.82e-9 in single precision. Sequencing the three horizontal additions
in the radar interpolation reverse made the two whole runs match for
this observation layout. Reports sharing a donor within a pass could
still change summation order.

### Distributed column solver

The single precision control transform, with ten active costs at steps
0, 12, 24 and 36 and radiation at every step, gave relative directional
errors of 9.17e-5 at 0.1 and 0.126 at 0.0001. This used 25 s steps and
the same two partitions. It held the observation weights fixed and
included the background term. The scalar slope was 0.614 over these
three decades. The initial cost was printed to hundredths, with a
possible centered slope error of 0.005 divided by the step size.
This test exchanged full states but omitted dynamics and microphysics.

### Recorded TEMPO columns

The double precision column operator can transpose its recorded branch
and still miss the change in the forecast. A 25 s test used 94,592
constructed columns of 59 layers with the GFS constants and TEMPO
v3.2.5. It tested the recorded operator below the single precision
wrapper. Mixed inputs and the ice mass to ice number direction each
gave equal global inner products. Before summing across columns, the
relative Euclidean differences were 7.18e-16 and 1.76e-16.

Across nine steps from 0.1 to 0.00001 the ordinary forward remainder
had log slope 1.44108. All outputs were finite. The smallest relative
remainder was 7.49e-9. Forcing the original decisions on perturbed
inputs gave nonfinite values in 3,498 columns at 0.1 and two columns
at 0.0001. Only the final two steps were finite throughout. Even at
0.00001, 14 columns gave different values with and without replay.
Do not use forced decisions to evaluate trial costs. A local gradient
does not include the cost of crossing a switch. These observations
give no upper bound on the resulting analysis error.

### Zero-tape TEMPO in single precision

The cell reverse now carries a rounding residual in a second float
for each derivative and evaluates each active input with the same
scalar dual expression as the tangent. The lists of active cells and
the forward value arithmetic stay unchanged. This repeats the cell
calculation for the active inputs. It can cost more than the previous
vector calculation. The compiled derivative still uses FP32.

To check the ice response with the analytical tables installed, run
this from the package root on a GPU.

```sh
WOOF_GFS_V17_ANALYTICAL_AD=1 WOOF_HEX_NUMERICS=fast python tests/check_tempo_ice_gpu.py
```

On a 32 GB RTX 50-series card with 94,592 constructed 59-layer columns, one 25 s
call gave the following relative errors. The column norm compares the
two projections before summing across columns. The mixed probe can
hide large errors in a single field.

| Ice mass to ice number | Previous dot | New dot | New column norm error |
|---|---:|---:|---:|
| Smoothed | 0.51907 | 5.63e-9 | 1.14e-7 |
| Raw | 1.19e-4 | 4.65e-9 | 5.70e-8 |

The old smoothed reverse gave −0.17227 for a projection now measured
as −0.36738. An ice number observation could therefore give the ice
mass control too little weight along this direction. Activating every
cell made no difference to this example. All nine predicted arrays
matched the earlier build at the base and at three perturbations in
each mode.

There are remaining errors. Across the 12 input fields and nine output
fields the largest relative dot differences were 4.83e-7 smoothed
and 8.46e-5 raw. For the smoothed ice direction the best of five
centered differences still differed from the reverse by 0.84952.
The mixed Taylor slopes from 0.1 through 0.00001 were 0.06527 and
0.70016. With 36 smoothed calls the mixed dot error fell from
1.95e-5 to 1.13e-6. The vector slope was 0.06499 and the best
centered difference missed by 0.01473. This test fixed pressure,
vertical velocity and interface heights. It does not bound the error
after dynamics, other physics or minimization.
