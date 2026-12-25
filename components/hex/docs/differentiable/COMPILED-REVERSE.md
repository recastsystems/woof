# The compiled reverse (EXPERIMENTAL, opt-in, off by default)

> **Experimental, opt-in, off by default: one card, or one rank per card with `--cards`; any architecture and any
> mesh size.** Scope: the dry dynamical-core step. Measured: sm_120 and sm_89 (`ARCHS_CHECKED`) and meshes up to
> the 210,178-cell variable 60-15 km mesh (`SIZES_CHECKED`; 60 km runs in the card tape at about 55 GiB free at 55
> levels, its measured peak plus 10 %). Since 0.7.4 another architecture or a larger mesh runs with one line saying
> it is outside what was measured, and `adjoint-test --reverse compiled`'s dot check is its proof; memory is priced
> against the card in hand (15 km on one card is refused on its measured memory, 100.26 GB before the backward ran
> out). Until 0.7.4 both were refused. Two more doors, also experimental: `--cards A,B,...` on `adjoint-test` and
> `sensitivity` runs the step as one rank on each card (the multi-rank halo adjoint), and `param-grad --reverse
> compiled` gives the gradients of one call of four physics schemes to ten of their constants (below).
> `--compiled-model regional-moist` (0.7.6, experimental, off by default) is a third: the regional moist step on a
> limited-area mesh, with its boundary zone held and TEMPO v3.2.5 with GFS v17 settings (below).

`--reverse compiled` runs the tangent and the adjoint of hex's **dry v8.4.1 dynamical core step** through compiled
derivative rules, one per CUDA kernel of the step, on one card. The default, `--reverse window`, is the route the
doors ran before this option existed, unchanged: a recorded window of the whole forecast.

Not every rule is generated: the five analytical rules of `kernels/mpas_special_ad.cu` (`prep_mass`,
`couple_cells`, `recover_wsm6`, `enforce_rw_endpoints`, `acoustic_prepare`), the Python rules of the clamp
(`clamp_wsm6_v841_f32`) and the lagged heating (`add_lagged_diabatic_theta_v842_f32`), the binary64 Python paths of
`enforce_rw_endpoints` and `acoustic_prepare` (`--reverse-precision f64`) and the window route's
`external_tendency_rule` (Rust, `wrules.rs`) are written by hand and checked by their own tests where they have
one (the clamp, the heating and `couple_cells` by unit tests of tangent and reverse, the binary64 paths by the
true-double whole-step transpose of `tests/test_ad_compiled_reverse_gpu.py`, the Rust rule by its unit test),
and otherwise only through the transpose of the step or window they run in.

## What was checked (sm_120, 26 to 27 Nov 2026)

- **The door, run as a user would on the built wheel at 120 km** (`x1.40962`, a 32 GB sm_120 card, at the door's own
  defaults: 45 levels and dt 60 s):

  | `--reverse-precision` | dot 1 | dot 2 | repeat | zero | backward |
  | --- | --- | --- | --- | --- | --- |
  | f64 (the default) | rel 5.8e-16 | rel 0 | 0 B | 0.0 | 2.98 s |
  | f32 | rel 9.2e-8 | rel 4.8e-7 | 0 B | 0.0 | 1.00 s |

  Both runs: no kernel without a rule, no NaN, card peak 17.1 GB. A 55-level door run needs `--dycore-levels 55`.
- **The whole step with the verifiers' own driver, on the real start at 55 levels** (the init's levels and the mesh
  row's step):
  - in true double at 120 km (dt 600 s), the transpose reads 1.83e-14;
  - the forward is untouched (0 bytes differ).
- **The gather reverses against the taped rules, kernel by kernel, on real 60 km launch arguments** (55 levels,
  dt 360 s): 57 CORRECT, 0 WRONG, 2 NOT TESTED of 59. The two not tested are `add_pair_inplace_f32`, which the step
  never launches, and `acoustic_prepare_v841`, whose tangent and reverse are both exactly 0 on the captured launch.
  The forward's branches are taken in every limiter: 0 branch differences in all 18 limiter launches.
- **60 km (27 Nov 2026).** The whole one-card reverse in the card tape (the door's own engine call), 55 levels,
  dt 360 s, held 65.27 GiB of card memory for one step on an earlier build. Through the door on a 96 GB card
  (30 Nov 2026) its whole-card peak was 51,532 MiB and its dot, repeat and zero tests passed (worst dot 8.980e-16 in
  double precision, 0 bytes differ between two adjoint runs, the adjoint of zero 0.0, no kernel without a rule). On a 32 GB card the host offload ran out of card memory at
  32.42 GB in its recorded forward (the snapshots on disk), so the door refuses the host offload above 60,000 cells
  and runs the card tape where it fits. The vertical limiter's taped rule takes its branch from the forward: its
  real 60 km launch reads 6.3e-16 in double (2.95e-5 without the forward's branch).
- **Owed, before the scope widens:**
  - a 60 km run on a 32 GB card (the host offload's card memory bounded);
  - the 30 km whole step (only its multi-rank halo transpose has run);
  - the compiled-against-taped whole-step gradient, per field. The taped route does not fit a 32 GB card: it needs
    about 40 GiB at 120 km.
- **Measured on sm_89 (RTX 4090, 3 Dec 2026):** the door at 120 km x1.40962, 55 levels, in host offload: f64 worst
  dot 1.604e-14, f32 1.104e-05, repeat 0 B, zero 0.
- **Fixed (27 Nov 2026):** the taped double rule of `fct_vertical_low_order_v841` decided its branch on a
  recomputed residual; it now takes it from the forward's `vres` (a hand edit in
  `generated/mpas_transport_v841_ad.cu`, not yet in its generator).

## What it covers

> **In WOOF 1.2.12** recording a plan from a start of your own (`--init FILE`, `--init example`) is not supported: the derivative commands run on the example rows' own plans (`--row`).

- **Covered:** one or more steps of `woof.hex.cuda_driver.CudaDryDycoreDriver` (`step_device`): the split-explicit
  dynamics, the acoustic substeps, divergence damping, the upper damping layer and the monotonic third-order
  transport of six moisture species. The step's forward kernels are the forecast's own, launched unchanged, with
  one difference in form: where the default forecast fuses kernels (the divergence damping into the momentum
  update, the column solve into one kernel), the observed step runs them separately, through the forward's own
  switches (`WOOF_HEX_FUSED_DAMP_RU=0`, `WOOF_HEX_FUSED_COL_SOLVE=0`), which give the same output words; they are
  set only while a step is observed and put back afterwards. Two kernels that re-tile a ruled kernel (the same
  arguments and operations: `transport_vertical_flux_hoist`, `acoustic_ru_chunk_v841`) take its rules
  (`woof/hex/ad/compiled/forward_forms.py`).
- **Built from a real start:** `--grid` (an MPAS grid file) and `--init` (an MPAS init file, such as
  `woof hex global --stage init` writes). The init's columns are interpolated to a 45-level hybrid
  terrain-following grid with a 30 km top (`--dycore-levels N` for another count); moisture species the init carries
  are used, the others start at zero. The time step is `--dt` (default 60 s).
- **Where the recording goes (chosen before anything is built, and printed as the run's `mode` line):** on a mesh
  of up to 60,000 cells, the card tape when it fits in the card's free memory beside the forward; otherwise the
  recorded snapshots go to host memory (host offload), and with `--spill-dir DIR` those of 4 MiB and up go to a
  private folder under DIR (a fast local disk), removed when the adjoint ends. Above 60,000 cells, the card tape
  where its need fits, else a refusal by name: the host offload is not offered there, because at 60 km, 55 levels,
  dt 360 its recorded forward ran out of a 32 GB card at 32.42 GB. Where nothing fits, the door refuses before
  anything is built and says the need. The needs are scaled from measured runs: the forward alone held 86 GiB at
  15 km with 55 levels, so a whole-globe 15 km start does not fit one 96 GB card; the card tape's whole-card peak
  was 51,532 MiB for 1 step at 60 km with 55 levels through the door, priced with the one 10 % margin, and each
  further step adds the growth an earlier build held between 1 and 2 steps (65.27 and 72.9 GiB).
  The per-kernel taped rules do not run with host offload, and asking for both is refused by name.
- **What it costs (measured, 60 km x1.163842, 45 levels, 1 step, host offload, on a shared 96 GB card):**
  recording 22.5 s, backward 179.2 s, host peak 41.5 GB; the door's whole run (build, three adjoints, two tangents)
  8 min 19 s. That build ran four kernels on their per-kernel taped rules. This build runs two of them on gather
  reverses again (below), and its cost has not been measured yet. With every kernel on its gather reverse the
  backward was 15.8 s.
- **Precision (`--reverse-precision`).** f64 (the default) is the true-double step: the tangent, the taped rules and
  their tapes in double, with a dot bar of 1e-10. f32 runs the tangent and the taped rules in single precision, with
  a dot bar of 1e-4. In both modes the gather reverses accumulate in double. The tangent and adjoint kernels compile
  without flush-to-zero.
- **Gradient type (`--ad-grad-prec`, experimental).** The type the reverse accumulates its gradients in: f64 (the
  default; also when the word is absent and `HEX_AD_GRAD_PREC` is unset), f32, or auto: f32 when
  `--reverse-precision f32` runs on a card whose double rate is 1/16 of its single rate or less (compute capability
  12.0), else f64. The dot bar is the one of `--reverse-precision`. Without `--reverse compiled` the
  word is refused by name. With f32 (or auto picking f32) the gradient is not bit-repeatable (cause not yet
  traced): the door's repeat test reads FAIL while its dot stays inside the bar. Measured at 60 km
  x1.163842, 45 levels, one step, on a 96 GB card of compute capability 12.0 shared with another run: no
  word (f64) PASS, dot 8.0e-08, repeat 0 bytes, backward 2.1 s; `--ad-grad-prec auto` FAIL on repeat only,
  dot 1.8e-07 and 4.5e-07, about 105 MB differing, backward 2.4 s (no faster there).
- **Sizes on one card** (the door runs one rank on one card):

  | mesh | levels | what happens |
  | --- | --- | --- |
  | 120 km `x1.40962` | 45 or 55 | fits (whole-step runs on 32 GB and 96 GB cards) |
  | 60 km `x1.163842` | 55 | the card tape, a 51,532 MiB card peak for 1 step: a card with about 55 GiB free. Refused by name on a 32 GB card |
  | variable 60-15 km `x1.210178` | 55 | checked: a whole-step door run in card tape on a 96 GB sm_120 card (55 levels, dt 90: f64 worst dot 2.54e-15, card peak 61.4 GiB) |
  | 30 km `x1.655362` | any | runs with one line: no whole-step run at that size yet |
  | 15 km `x1.2621442` | 45 | **refused**: the compiled reverse ran out of card memory at 94.35 GiB (a separate run) |
  | 15 km `x1.2621442` | 55, dt 90 | **refused**: on a whole 97 GB card the forward alone peaked at 85.97 GiB, and the 1-step reverse (host offload) ran out in the backward with 100.26 GB allocated (the 2-step checkpointed one the same way); host memory held 759.8 GB (785.2 GB checkpointed) |
- **Not covered, refused by name before any card is taken:**
  - any physics: a row or a plan (`--row`, `--plan`, `--mesh`, `--init` without `--dycore-only`), `--cumulus`,
    `--hrrrv5-rules`, `--tempo-image`, `--boundary-layer`, `--radiation-seed`, `--physics-mode`;
  - the window route's rank words (`--record-ranks`, `--rank-plans`): the compiled door's ranks are `--cards A,B,...`
    (below); `--ad-grad-prec` with more than one card (the multi-rank reverse takes no gradient type);
  - a limited-area mesh (a `--grid` or `--init` with cells whose neighbour is outside the mesh, or a lateral-boundary
    zone): the compiled reverse is the global dry dynamical core step and has no lateral-boundary, specified-zone,
    relaxation-zone or regional-solve rule. A limited-area gradient runs on the default `--reverse window` with a
    limited-area row;
  - the window route's own words (`--inner-model`, `--plant-error`, `--directions`, `--taylor`, `--session`,
    `--objectives`, `--gradient-mesh`, and the rest): each is named in the refusal.

## Running it

    woof hex adjoint-test --reverse compiled --dycore-only \
        --grid x1.163842.grid.nc --init init.nc --out at60 [--steps 2] [--dot-directions 2] [--seed 1] [--card 0]

prints, for each test direction, the whole-step dot test `<TL dx, w>` against `<dx, AD w>` and its relative
error; the repeat test (bytes that differ between two adjoint runs of the same seed, expected 0); the zero test (the
adjoint of a zero seed, expected exactly 0); the count of launched kernels without a compiled rule (expected 0) and
of NaN in the adjoint. PASS needs every dot within 1e-4 relative (the tangent runs in single precision), repeat 0,
zero 0, no kernel without a rule, no NaN. `receipt.json` in `--out` holds every number.

    woof hex sensitivity --reverse compiled --dycore-only --grid G --init I --out s60 \
        --metric theta_m --circle 40,-100,800 --levels 1-10 [--steps N]

writes `sensitivity.npz` (`dJ_drho`, `dJ_drho_theta`, `dJ_drho_u`, `dJ_drho_w`, `dJ_dscalars` on the dynamical
core's own arrays, with `latCell` and `lonCell`) and `receipt.json`, for J the mean of `theta_m` (or `rho_theta`)
over the region and levels after the steps. This route draws no map.

From Python:

    from woof.hex.ad_session import SensitivitySession
    s = SensitivitySession("runs/c", reverse="compiled", steps=2,
                           words=["--dycore-only", "--grid", G, "--init", I])
    g = s.gradient("theta_m", circle="40,-100,800", levels="1-10")
    g["fields"]["dJ_drho_theta"]        # numpy, [levels, cells]

Each `gradient` is the command's answer in its own folder (`runs/c/g0001`, ...); no program stays loaded.

## EXPERIMENTAL: the regional moist model (`--compiled-model regional-moist`, off by default)

    woof hex adjoint-test --reverse compiled --compiled-model regional-moist \
        --grid region.grid.nc --init init.nc --compiled-start RUN/history.2026-12-07_00.15.00.nc --case RUN \
        --steps 45 --metric theta_m --levels 1-20 --out fd
    woof hex sensitivity  --reverse compiled --compiled-model regional-moist --grid G --init I --case RUN \
        --steps 45 --metric qv --circle 41.5,-75,100 --levels 1-10 --out s

`--compiled-model regional-moist` takes the place of `--dycore-only`. Without it nothing changes: the compiled
route is the dry global step and refuses a limited-area mesh as before.

**What the model is.** One step is the v841 split-explicit dynamical core on the limited-area mesh of `--grid` and
its regional `--init`, with the eight TEMPO scalars (`qv qc qr qi qs qg ni nr`) transported, then TEMPO v3.2.5 with
the GFS v17 settings, as the woof engine's twin runs it (`woof.ad.tempo_gfs.phase2.TempoPhase2` with the analytical
binary32 twin), then the lateral-boundary zone set to the driving states. The TEMPO heating reaches the next step's
dynamics as a lagged potential-temperature tendency. The start is `--compiled-start` (default `--init`); the driving
states are the history files in `--case` (a forecast of the same mesh, such as `woof hex forecast
--history-every-minutes 15` writes), linearly interpolated in time; the step is `--dt`, else the case's own
`config_dt`, else 6 s per km. binary32 throughout, one card.

**What it is not.**

- Not hrrrv5's forecast. Its microphysics is TEMPO v3.2.5 with GFS v17 settings, not hrrrv5's RRFS-fork TEMPO. It
  has no boundary layer, surface layer, land, radiation, convection or gravity-wave drag. The model's own forward
  is what is differentiated, not `woof hex forecast`.
- Not MPAS's lateral boundary. The WHOLE boundary zone (every cell and edge with `bdyMaskCell` / `bdyMaskEdge` > 0,
  the specified rows and the relaxation rows) is held at the driving states after every step, and its cotangent is
  zero. MPAS relaxes the forecast toward the driving data over the relaxation rows; this model clamps them.
- Not smoothed. The derivative follows the branch the forward took at every switch (the transport limiter,
  TEMPO's thresholds, the clamps at zero).

**How the reverse runs.** The forward keeps each step's start state and its post-dynamics state in host memory
(pinned; about 0.2 GB a step at 30,120 cells and 59 levels). The reverse goes back one step at a time: it records
that step's dynamics with hex's compiled rules (`woof.hex.ad.compiled.card_tape.CardTapeStepEngine`, whose primal
snapshots stay on the card) and reverses it, and it reverses the step's TEMPO call with the engine twin's own
adjoint. The card holds one step's tape.

**The card it needs.** The 30,120-cell 3 km region at 59 levels peaked at 23,860 MiB on a 32 GB card
(nvidia-smi, per process; 24,564 MiB on the card pool's whole-tree reading). The door prices a mesh as the larger,
scaled by cells x levels, plus 10 % (27,020 MiB free for that region, so a 32 GB card), and refuses a card with
less free memory by name before the model is built, naming the price and the free memory: a 16 GB or 24 GB card is
refused for that region. The card holds the model and one step's tape whatever the window, so fewer `--steps`
does not lower the price. A step that still runs out of card memory stops with the door's named error and writes
no receipt.

**adjoint-test on this model** is a finite-difference check, because the model has no tangent-linear (no dot test;
`--seed` and `--dot-directions` are refused). J is the `--metric` (`theta_m`, `rho_theta` or `qv`) averaged over the
region's interior cells (`--box`, `--circle`, default every interior cell) and `--levels` at the window end. For
each state block (`rho`, `rho_theta`, `rho_u`, `rho_w`, `qv`, the condensate `qc qr qi qs qg`, the numbers `ni nr`,
and the whole state) the door takes the block's own gradient as the direction, scaled so the largest change is
SIZE x 1e-3 of the block's largest value (a scalar changes by at most SIZE x 1e-3 of its own value, so it keeps its
sign), and compares the centred difference of the model's forward with the gradient's directional derivative at
SIZE 0.1, 1 and 10. A block passes when one size reads within 10 % of 1. A block with no size inside that is
outside the bar (a FAIL) when its differences at two neighbouring sizes agree with each other within 5 % (of the
gradient's directional derivative where that is larger) and they, or the gradient's own claim, change J by at least ten
times its rounding (|J| 2^-24 over the root of the number of values it averages), and "not resolved" (named, not judged)
otherwise: such differences are below the binary32 forward's noise. PASS needs
every resolved block to pass, at least two blocks resolved, the reverse to repeat (byte for byte with
`--ad-grad-prec f64`; within 1e-4 relative with the default binary32 accumulation), the reverse of a zero cotangent to be exactly zero and no NaN. Every number is in `receipt.json`, with the
engine's version and the SHA-256 of the twin's module files.

**Measured** (a 32 GB sm_120 card, 7 Dec 2026): the 30,120-cell 3 km region `q3.96.30120.n41.50w75.00` (REFS 2026-12-07 00Z case, 59
levels, 2,341 cells in the boundary zone), started from a 15-minute hrrrv5 history and driven by the same forecast's
histories at 00:15 and 00:30 Z, dt 20 s, 45 steps (15 minutes), J the mean theta_m over every interior cell and
levels 1-20. Forward 6.9 s, reverse 19.6 s; the door's process peaked at 23,860 MiB on the card (nvidia-smi, per
process). The finite-difference ratio (centred difference / the gradient's directional derivative) at sizes 0.1, 1
and 10:

| block | 0.1 | 1 | 10 |
|---|---|---|---|
| rho | 0.982 | 0.982 | 0.980 |
| rho_theta | 0.982 | 0.982 | 0.981 |
| rho_u | **0.839** | **0.855** | **0.854** |
| rho_w | 1.000 | 0.999 | 0.980 |
| qv | 0.990 | 0.992 | 0.989 |
| condensate qc qr qi qs qg | -0.163 | 0.800 | 0.896 |
| numbers ni nr | 0.634 | -0.240 | 0.065 |
| whole state | 0.986 | 0.985 | 0.976 |

With J the mean qv instead (same window): qv 0.999, rho_w 1.005 / 0.987, condensate 0.909 / 0.924, rho and
rho_theta 0.91, rho_u 0.87, whole state 0.93.

Over 2 steps every block passes (rho_u 1.000, the numbers 1.03 at size 10). Weak, by name: **`rho_u` at 15
minutes (0.85, flat in size)**, and with a qv measure rho and rho_theta at 0.91. Measured where it comes from
(45 steps, J the mean theta_m): the one-sided differences on either side agree with the centred one (0.856 and
0.858: no switch at the start state); the dynamics alone gives 1.000, with the run's heating held as a fixed forcing
and without it; TEMPO on with the lagged heating off gives 0.991; the full model with the heating held fixed gives
0.850; the derivative with respect to one step's heating agrees (1.001); the forward is the same words in the
reverse's kernel forms. These runs pointed at the TEMPO twin's derivative along the heated trajectory; the second
check below does not reproduce the 0.85, so the cause is not found. The condensate reads 0.80 to 0.90 and moves with the binary32 run-to-run differences of the gradient
direction; the numbers `ni nr` are not resolved by these measures (their finite differences are below the
forward's noise). The repeat test: with gradients accumulated in binary32
(the default) two reverses differ in their last bits because the gather reverses add atomically in a different
order each run (relative L2 difference 1.5e-06 over 2 steps, 3.9e-06 over 45; the bar is 1e-4).
On another region (3 km, 10,752 cells, 59 levels, 5 steps, `--compiled-tempo zero-tape --compiled-tempo-smooth
--inner-physics simplified`) the two part by 2.3e-04 to 3.3e-04, so `adjoint-test` reads FAIL there on this one test, with
0.7.15 as with 0.8.0, while its finite differences pass in all 8 resolved blocks. `--ad-grad-prec f64` accumulates in
binary64 and repeats byte for byte (2 steps, and the 5 steps of that region, where the whole check then passes), at about
4.7 times the reverse's time.

**A second check** (8 Dec 2026, a script written apart from the door, the model class driven directly; same region,
window and dt; the start and driving states from a separate run of the same hrrrv5 forecast, whose J above agrees
with the first to eight digits: 286.7682868 against 286.7682871). Four measures at the window end: J0 the door's mean theta_m above; J1 the mean
theta_m within 120 km of the centre, levels 6-25; J2 the mean rho_u squared over every interior edge, levels 1-30;
J3 the mean rho_w squared within 120 km, interfaces 10-40. Card peak 24,934 MiB (whole process tree).

- Along the gradient, built as the door builds it (sizes 1, 3, 10): rho_u for J0 reads **0.983 / 0.983 / 0.982**
  here, not 0.85, and the whole state 0.994 / 0.993 / 0.985. For J2, its own gradient: rho 0.997, rho_theta 0.994,
  rho_u 1.000, rho_w 1.000 / 0.999 / 0.987, condensate 1.02 / 0.91 / 0.90, and **qv 0.82 / 0.80 / 0.80** (weak).
- Along smooth random directions (plane waves of 60-250 km, each level's spread over the interior; sizes 3e-2, 1e-2,
  3e-3 of that spread): rho, rho_theta and rho_u read 0.96-1.03 at the two smaller sizes for all four measures,
  except rho for J0 at 1e-2 (1.08); qv 0.80-1.04 (J1 0.44 at the largest size); the condensate **0.82-0.85 for J2
  and 1.21-1.23 for J3**; the whole state 1.14-1.17 for J2 and 0.96-1.04 for the others; rho_w 0.99-1.04 for J2
  and not resolved for the others; the numbers are not resolved.
- With the lagged heating switched off on the built model (`model.lagged_heating = False`, not a door word) the
  check reads worse, not better: rho_u along J0's gradient 0.64, rho for J2 0.17 along a smooth direction. The
  figure of 0.991 above is not reproduced; whether switching the attribute after the build is itself at fault is
  not settled.

So the weak parts, by name: the moisture blocks (qv and the condensate, 10-20 % in some measures), rho_u along one
measure's gradient on one start state (0.85 there, 0.98 on the other), and the heating-off reading. The dynamics
blocks hold to a few per cent in every resolved direction here.

**Refused by name** (before any card): `--dycore-only` with it, `--reverse-precision f64` (the model is binary32;
`--ad-grad-prec f64`, the binary64 accumulation of the gradients, is admitted), `--cards A,B`, `--spill-dir`, `--dycore-levels`, every physics word of the window route (`--tempo-image`,
`--physics-mode`, `--boundary-layer`, `--cumulus`, `--hrrrv5-rules`, `--inner-model`, ...), a global mesh, a
`--case` whose history files do not cover the window, and an engine without the twin's modules
(`woof.ad.tempo_gfs.phase2`, `woof.ad.gfs_v17.analytical.tempo325_ad_fast`).

Checked by `tests/test_ad_compiled_regional.py` (no card) and `tests/test_ad_compiled_regional_gpu.py` (a card; with
`WOOF_HEX_REGIONAL_GRID`, `WOOF_HEX_REGIONAL_INIT` and `WOOF_HEX_REGIONAL_CASE` set, the forward is the same bytes
after a reverse, the reverse repeats, the boundary zone's gradient is zero and the door's check passes over 5
steps).

## EXPERIMENTAL: `--inner-physics simplified` on the regional moist model (off by default)

    woof hex adjoint-test --reverse compiled --compiled-model regional-moist --inner-physics simplified \
        --grid region.grid.nc --init init.nc --compiled-start RUN/history.2026-12-07_00.15.00.nc --case RUN \
        --steps 45 --metric t2m --out fd
    woof hex sensitivity  --reverse compiled --compiled-model regional-moist --inner-physics simplified \
        --inner-physics-keep radiation,boundary-layer,land --grid G --init I --case RUN --steps 45 --metric q2m \
        --out s

It runs only with `--compiled-model regional-moist`; anywhere else it is refused by name. Without it the regional
moist model is unchanged (the same bytes). After TEMPO each step, it adds three small column schemes
(`woof.hex.ad.compiled.simplified_physics`, coupled by `simplified_model`). Each is a hand-written binary32 forward
kernel with its exact reverse:

| piece (`--inner-physics-keep`) | what it is | what it is NOT |
|---|---|---|
| `radiation` | Broadband grey long-wave: emissivity from the water-vapour path, a smooth cloud optical depth from qc, qi, qs and qg, and a small CO2 term. A bulk short-wave transmittance. A tanh-limited heating rate, and the surface down-welling fluxes. The sun comes from the start file's xtime, updated every 5 minutes. | RRTMG: no bands, no gas optics, no subgrid cloud |
| `boundary-layer` | A bulk surface layer with Louis (1979) stability functions and Bolton (1980) saturation. A K-profile diffusivity: a local Richardson closure (N^2 and S^2 smoothed over three interfaces), plus a non-local term whose depth follows the surface heat flux. An implicit solve for theta and qv on the lowest 28 levels, and for the edge wind with surface drag. 2 m and 10 m diagnostics. | MYNN-EDMF (no TKE, no mass flux, no MYNN constants) or the MYNN surface layer |
| `land` | A two-layer force-restore skin and top-soil temperature on land cells, one 2x2 implicit step. | The RUC land model: no 9 levels, no soil moisture, snow or vegetation dynamics |

The skin and top-soil temperature join the state as `tskin` and `tsoil`, one value per cell. They are held on the
boundary zone and at sea. adjoint-test checks them as two more blocks, and sensitivity writes `dJ_dtskin` and
`dJ_dtsoil`. `--metric t2m`, `q2m`, `u10` and `v10` come from the diagnostics: the mean over the region's interior
cells at the window end.

Held fields: snow, soil moisture, sea-surface temperature and sea ice. The surface fields come from the start file,
or from the init file where the start file lacks them; the receipt names which. Roughness is `znt`; without it,
0.08 + 0.35 x vegetation fraction m on land and 2e-4 m at sea. The air density is `rho_zz * zz`, and the pressure is
MPAS's.

These schemes are a smooth, few-parameter stand-in. They let an inner loop feel the surface, the boundary layer,
the land and radiation through a derivative with no branch switch. The forward that is differentiated is a
different model from the hrrrv5 forecast. hex's generated derivatives of MYNN, the MYNN surface layer, RUC and
RRTMG stay on the window route.

**Checked.**

- On the card (`tests/test_ad_compiled_simplified_physics_gpu.py`): every reverse kernel against centred finite
  differences of its own forward, built in double (relative error at most 1e-5; measured 1e-9 to 2e-6). Every
  forward against a NumPy transcription of the same equations. The single-precision build against the double one.
  No double arithmetic in the single build. The edge reverses repeat byte for byte.
- One physics step on the 30,120-cell case, reverse against finite differences (sizes 0.3, 1, 3 x a small
  per-block perturbation): rho_u 1.000, qv 0.994 to 1.002, tskin 0.997 to 0.998, tsoil 0.999 to 1.003,
  rho_theta 1.015 to 1.03, rho 0.975 at the smallest size.

- The whole model through the door (a 32 GB sm_120 card, 8 Dec 2026). The case is the 30,120-cell 3 km region
  `q3.96.30120.n41.50w75.00` (REFS 2026-12-07 00Z, 59 levels), driven by the histories of a 30-minute hrrrv5
  forecast of it, dt 20 s, all three pieces on. The finite-difference ratio is the centred difference over the
  gradient's directional derivative, at sizes 0.1, 1 and 10 (adjoint-test's own sizes):

| block | t2m, 15 min from 00:15 | theta_m levels 1-20, 15 min from 00:15 | t2m, 30 min from 00:00 |
|---|---|---|---|
| rho | 0.979 / 0.979 / 0.974 | 0.995 / 0.995 / 0.993 | 0.913 / 0.910 / 0.888 |
| rho_theta | 0.985 / 0.984 / 0.975 | 0.994 / 0.993 / 0.992 | 0.936 / 0.935 / 0.917 |
| rho_u | 0.946 / 0.957 / 0.953 | 0.866 / 0.902 / 0.900 | 0.890 / 0.910 / 0.908 |
| rho_w | 1.000 / 1.000 / 0.983 | 1.000 / 1.000 / 0.984 | 1.000 / 1.000 / 0.967 |
| qv | 0.897 / 0.946 / 0.936 | 1.011 / 0.990 / 0.987 | 0.950 / 0.932 / 0.922 |
| condensate qc qr qi qs qg | 3.12 / 1.54 / 0.633 | 0.686 / 0.482 / 0.887 | -2.30 / 0.638 / 0.782 |
| numbers ni nr | 2.96 / 6.21 / 0.122 | 3.61 / 0.860 / 0.258 | -11.5 / -15.7 / 1.061 |
| tskin | 1.000 / 1.000 / 1.005 | 1.001 / 1.000 / 1.018 | 1.000 / 1.000 / 1.005 |
| tsoil | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.001 | 1.000 / 1.000 / 1.000 |
| whole state | 0.993 / 0.993 / 0.983 | 0.995 / 0.995 / 0.992 | 0.960 / 0.957 / 0.934 |

  Every state block agrees within 10 % at one of the sizes, except the condensate and the numbers. Their gradient
  is not noise: along each block's plain gradient (not weighted by the field) the condensate's finite difference
  is between -0.17 and 0.004 of the gradient's prediction at every size, on the regional moist model alone too.
  These rows were read before 0.8.0, when TEMPO's derivative to a condensate that is absent was exactly 0. A
  centred difference along such a gradient also takes condensate away where there is none, which the forecast
  cannot do, and cells that hold a trace answer with the derivative of the trace ("Condensate added to clear
  air", below); with the physics on, the radiation's cloud optical depth reads both. The condensate rows have not
  been read again: read the condensate and number gradients as not checked. (The model without the physics reads rho_u
  0.854 on the theta_m check.) The zero test is exact and there is no NaN. Two binary32 reverses
  part at a relative 1.4e-5 to 3.2e-5, from the model's own gather reverses (above the model's repeat bar of
  1e-5, so the binary32 verdicts read FAIL on repeat); with `--ad-grad-prec f64` the same check over 5 steps repeats
  in 0 bytes and passes in all 10 blocks. Cost on that card, 15 minutes: forward 6.4 s, reverse 15.9 s; the physics adds about 1 ms a step forward
  and 3 ms a step in the reverse; card peak 23,864 MiB.
  Started cold from the init file (dt 18 s, 50 steps, the boundary zone held at the start), the same check reads:
  whole state 0.980 / 0.979 / 0.971, rho 0.94, rho_u 0.88 to 0.89, qv 0.58 to 0.65 (weak, documented), tskin and
  tsoil 1.000.

- Checked again with other measures and other directions (8 Dec 2026, same case and card, 45 steps of 20 s from
  00:15, binary32, each block along its own gradient, scaled to the block's largest value, sizes 1e-4 / 1e-3 /
  1e-2). Finite difference over the gradient's prediction:

| block | t2m over interior land | q2m over interior sea | u10 over the interior | t2m over land, sun at local noon |
|---|---|---|---|---|
| rho | 0.975 / 0.974 / 0.969 | 0.997 / 0.920 / 0.399 | 0.998 / 0.998 / 0.984 | 0.966 / 0.968 / 0.944 |
| rho_theta | 0.981 / 0.981 / 0.972 | 0.997 / 0.918 / 0.390 | 0.998 / 0.997 / 0.973 | 0.961 / 0.966 / 0.950 |
| rho_u | 0.951 / 0.948 / 0.946 | 0.983 / 0.985 / 0.983 | 1.000 / 1.000 / 1.000 | 0.959 / 0.941 / 0.940 |
| rho_w | 1.000 / 1.000 / 0.975 | 1.000 / 0.999 / 0.959 | 0.997 / 0.998 / 0.995 | 1.007 / 1.000 / 0.970 |
| qv | 0.912 / 0.962 / 0.939 | 1.000 / 0.999 / 0.999 | 1.052 / 1.126 / 1.086 | **1.117 / 1.151 / 1.105** |
| tskin | 1.000 / 1.000 / 1.015 | 1.000 / 1.000 / 1.004 | 1.001 / 0.999 / 0.963 | 1.005 / 1.000 / 1.008 |
| tsoil | 1.000 / 1.000 / 1.000 | 1.029 / 0.985 / 0.944 | 0.997 / 1.000 / 1.003 | 0.997 / 1.000 / 1.000 |

  The "sun at local noon" column is the same state with the model's clock moved 17 hours, so the radiation and
  the land see daylight and the boundary layer turns convective; there qv reads 1.10 to 1.15 (weak, documented).
  The other columns are night (00:15 Z in December). On the regional moist model alone, t2m over land reads
  rho_u 0.67 to 0.70 against 0.95 with the physics on. Two binary32 reverses parted at 1.3e-5 to 9.0e-5 relative
  at night and up to 2.0e-4 at noon.
- One coupled physics step and the 2 m / 10 m diagnostics on the real start, in double, against centred
  differences along a random relative change of each input block: 7e-13 to 1.4e-7 relative
  (`tests/test_ad_compiled_simplified_physics_gpu.py`, with a real regional case named). The cell-wind kernel and
  its gather reverse are a transpose pair to 6e-8.
- `--inner-physics-keep`: radiation alone reads 0.94 to 1.00 over 45 steps; the boundary layer alone reads qv
  0.80 to 0.88 over 45 steps (weak); land without radiation is refused (below).

**Defects found and fixed before release.**

- *A miscompile.* NVRTC 12.9 (cupy-cuda12x 14.2, sm_120) miscompiles the boundary-layer kernels when the K-profile
  and the Thomas solvers are inlined. In the forward, the shear read 2.505 where the code gives 0.0301. In the
  reverse, the values came out at 1e31. These three functions are `__noinline__`, and the NumPy test guards the
  forward. Inlined, the same kernels pass the card tests under NVRTC 13.4 (cupy-cuda13x 14.2), so the fault is the
  12.9 compiler's; the out-of-line form passes under both.
- *A growing mode in the reverse.* With each interface's own Richardson number, the linearised mixing grew a
  two-level theta oscillation about 2x a step in a cloudy, weakly sheared layer. On the 15-minute t2m check the
  reverse then read 20 to 1,000 times its finite difference. The smoothed N^2 and S^2 remove it.
- *Land without radiation.* With `--inner-physics-keep land` or `boundary-layer,land`, the land sees no sun and a
  fixed 350 W m-2 long-wave, the skin stays warmer than the air, and over 45 steps the reverse leaves its finite
  difference (t2m over land: land alone qv 0.29 to 0.35; boundary layer and land rho_theta 0.035, qv 0.0002; both
  0.95 to 1.00 over 5 and 15 steps, and one coupled step is exact in double). It is refused by name.

`sensitivity --metric t2m` over the same 15 minutes writes `dJ_dtskin` and `dJ_dtsoil` beside the atmosphere's
fields: positive everywhere off the boundary zone, largest over sea and lakes (where the skin is held and t2m follows
it), soil sensitivity on land only.

## EXPERIMENTAL: the multi-rank halo adjoint and the physics-parameter gradients

Each is a door and a Python call, off unless asked for; the doors call the Python functions below. On a 120 km start
(RTX 4090, 3 Dec 2026) each door gave the same numbers as the direct Python calls, to the float: `param-grad`
for the MYNN, non-orographic and (strict numerics) orographic constants, and `adjoint-test --cards 0,0` for its
tangent and adjoint dots.

    woof hex adjoint-test --reverse compiled --dycore-only --grid G --init I --cards 0,1 --out mr [--steps N]
    woof hex sensitivity --reverse compiled --dycore-only --grid G --init I --cards 0,1 --out smr         --metric theta_m --circle 40,-100,800 --levels 1-10

run the dry step as one rank on each named card, in order, through `halo_ad` (a card named twice holds two ranks).
`adjoint-test` prints the one-card door's dot, repeat and zero tests and adds the halo transpose test; `sensitivity`
writes the one-card door's `sensitivity.npz`, gathered onto the whole mesh. Every card's architecture is named
against `ARCHS_CHECKED` (one line off it),
each rank's memory share is priced as the one-card door prices a run (a rank's cells plus 15 % for its halo; a card
with two ranks gives each half its free memory), and the size record's line is printed at every rank count. The receipt states
that a split run's scalar-transport gradient is not the one-card gradient (below). `--spill-dir` is offered;
`--ad-grad-prec` with more than one card is refused by name.

    woof hex param-grad --reverse compiled --grid G --init I --out pg         [--knobs mynn,oro,sas,ngw | NAME,...] [--columns N] [--circle LAT,LON,KM | --box ...]         [--reverse-precision f64|f32] [--check]

gives the gradients of two stated scalars of ONE call of each scheme asked for (the MYNN surface layer, the GSL
orographic drag, the GFS SAS convection, the UGWP non-orographic drag) on the start's columns, to its constants
in `param_ad.PARAM_SPECS`: ten of them, every one but `sas_pgcon` (asked for, one line: no output of the released
SAS depends on it, so its gradient is 0 and is not reported). With gpuwm 3.0.9 the SAS constants were checked after the evaluator's workspace was given the
installed SAS's slot count (it was two short, and its reverse failed its checks): `--knobs mynn,sas --check` on all
40,962 columns of a 120 km start (sm_120, 4 Dec 2026) read primal 0 of 36,374,256 B differ, joint dot rel 5.7e-14,
tangent against reverse 1.8e-13, repeat 0, zero 0. It is not the gradient of a forecast: no model step runs. The scalars, and the inputs a start does
not hold (boundary-layer height 800 m and the rest), are written in `receipt.json`. Cloud water or cloud ice that the
init does not hold (MPAS init_atmosphere writes qv, qc and qr from a GFS analysis) is taken as zero, as the forecast
starts it, and the receipt names it (`inputs_absent_from_init_taken_as_zero`). `--check` adds each scheme's
primal against the released kernel, the joint state and parameter dot test, each constant's tangent against the
reverse, and the repeat and zero tests. The orographic constants run on any architecture; off sm_120 one line names
it (on sm_89 in the default numerics the evaluator's primal differs from the released scheme by 52,614 of
145,491,696 B in the last bits, both being compiled with contraction, which differs by architecture; under
`WOOF_HEX_NUMERICS=strict` it is equal to the bit on all 60 km columns); MYNN and SAS are refused under strict
numerics. Without `--reverse compiled`, `param-grad` runs as before.

- **`woof.hex.ad.compiled.halo_ad`:** the exact transpose of the v8.4.1 halo exchange, and the multi-rank tangent
  and reverse of the dry step over it (`build_partitioned_dry_dycores`, `run_multi_rank_dycore_tl`,
  `run_multi_rank_dycore_adjoint`, `run_multi_rank_halo_transpose_test`). Checked: the transpose alone at 1e-15 to
  1e-14 at 60 km and 30 km (2 and 4 ranks, one 32 GB card); the whole step at 120 km, 2 ranks, dot 1.8e-14, forward
  equal to the one-card forward to the bit. Limits: the scalar-transport gradient differs from the one-card gradient
  by a relative L2 of 6.4e-3 at 120 km (the dynamics fields by 1e-6 or less); there is no memory plan, and 60 km at
  2 or 4 ranks does not fit one 32 GB card (60 km at 2 and 4 ranks was measured on a 96 GB
  card with errors of 1.47e-15 and 2.51e-14). These measurements used the same-host link.
  The experimental process and NCCL link classes also expose `exchange_tl` and `exchange_ad`.
  Pass the same ordered fields on all ranks, using a missing buffer for a zero derivative.
  Give process links a fresh shared directory. NCCL links use double precision on the wire
  to match byte counts even for an absent seed. A separate transfer stream synchronizes
  before reading a packet or scattering a received one. The link checks in
  `tests/test_ad_packet_links.py` exercise the protocol with a CPU stand-in for the devices
  and communicator. They do not bound a distributed forecast.
- **`woof.hex.ad.compiled.param_ad`:** tangent and reverse with respect to scheme literals, over one scheme call's
  argument arrays given by the caller: `MynnSurfaceParamAD` (three surface-layer constants), `UgwpOroParamAD` (four
  orographic drag constants), `GfsSasParamAD` (`sas_c0_autoconv`, `sas_c1_downdraft`), `UgwpNgwParamAD`
  (`ngw_amp`), with `ParamTLContext` holding the values, tangents and gradients. Checked on all 163,842 columns of a
  real 60 km start (27 Nov 2026, the woof of that day): dots in double and single; the tangent against finite
  differences within 0.03 % on smooth columns for the MYNN, orographic and SAS knobs (columns where the scheme
  switches branch are counted apart), and within 0.3 % on the column totals for `ngw_amp`. A tangent on
  `sas_pgcon` runs with one line (no output of the released SAS depends on it: it is 0); the orographic evaluator
  runs off sm_120 with one line (sm_89: equal under strict numerics, last-bit differences in the default). Refused
  by name: MYNN and SAS under strict numerics. `run_rrtmgp_chunked` is a forward only (no radiation gradient), chunked
  under the RRTMGP index overflow at 60 km.

## EXPERIMENTAL: `--compiled-dycore-kernels hoisted` (off by default)

    woof hex adjoint-test --reverse compiled --dycore-only --grid G --init I --out at \
        --reverse-precision f32 --compiled-dycore-kernels hoisted
    woof hex sensitivity  --reverse compiled --dycore-only --grid G --init I --out s \
        --reverse-precision f32 --compiled-dycore-kernels hoisted --metric theta_m --circle 40,-100,1500 --levels 1-10

**What it is.** Faster reverses of ten kernels of the same dry v8.4.1 dynamical-core step
(`kernels/mpas_v841_hoisted_ad.cu`, `kernels/mpas_v841_hoisted.py`): the theta and w edge fluxes, the vector
momentum, the transport edge values (standard and monotonic), the standard transport finish, the column sweep and
the post-sweep w update of the acoustic step, the PV/APVM edge values and the terrain-following w recovery. Each is
the transpose of hex's own forward kernel, as the gather reverse it replaces is; what changes is the layout: one
thread holds 4 or 8 levels of an edge or cell, the mesh tables are read once for those levels (from edge-major copies
made once a run), and the scatter to neighbours adds with atomicAdd in binary32. Every other kernel of the step runs
its gather reverse as before. With host offload, the inputs of a launch are copied to the host only when the reverse
reads them (`PRIMAL_READ_INDICES`, 19 kernels); the others keep their identity alone. A launch the hoisted kernels
do not cover (more than 8 tracers in one transport edge-value launch, more than 64 levels in the column sweep, more
than 10 edges a cell in the transport finish) runs its gather reverse.

**What it is not.**
- Not binary64: it needs `--reverse-precision f32` and a gradient type of f32 (`--ad-grad-prec f32`, taken when the
  word is absent). It is refused by name with f64, with `--ad-grad-prec f64`, with `--ad-grad-prec auto` where the card
  picks f64, with `--cards` of more than one card, and without `--reverse compiled`.
- Not byte-equal to the stock reverse and not bit-repeatable: the additions' order is not fixed. adjoint-test judges
  its repeat by the largest relative L2 difference over the state blocks between two runs (bar 1e-4, the f32 dot bar)
  instead of 0 bytes, and also runs the stock reverse once and reports the difference block by block.
- Not a new derivative: it differentiates exactly the step `--reverse compiled` covers (the dry step of a global
  mesh, and the dynamics of the regional moist model: see "The options together" below).

**Not folded, by name.**
- `theta_finish_corrected_chunk_v841_f32`: its hoisted reverse ran slower than its gather reverse (1.315 against
  1.019 ms a call, median of 10, 120 km, 45 levels); the gather reverse runs it.
- `acoustic_rs_ts_chunk_v841`, `acoustic_ru_v841`, `divergence_damping_f32`: the source this came from held hoisted
  reverses of them that were compiled but never dispatched or run. They keep their gather reverses (their rows of the
  primal-read table stay: the gather reverses read only those inputs, which the table's test checks).

**Measured** (a 32 GB Blackwell card of compute capability 12.0, shared, 7 Dec 2026; 120 km `x1.40962` from the GFS
2026-12-04 00Z start, 45
levels, dt 60 s; binary32 step and gradients):

- one step, hoisted against stock (`tests/test_ad_compiled_hoisted_gpu.py`), relative L2 by block: rho 1.4e-7,
  rho_theta 6.1e-7, rho_u 1.8e-7, rho_w 2.3e-6, scalars 1.3e-7, in the card tape and in host offload alike; no NaN;
  every hoisted kernel ran (103 hoisted launches a step);
- the dot test of the hoisted adjoint against the stock binary32 tangent: 1.1e-6 (bar 1e-4);
- the primal-read table, with every input it leaves out given to the reverse as NaN: no NaN in the gradient; with the
  read input `ru` taken out of `theta_edge_flux_hoist_f32`'s row, the gradient holds NaN (the test bites);
- the NVRTC PTX of the ten kernels holds no binary64 instruction;
- the door, `adjoint-test --reverse-precision f32 --compiled-dycore-kernels hoisted --dot-directions 2`: PASS, dots
  1.7e-7 and 7.8e-7, repeat at most 2.3e-6 relative (rho_w), zero 0, no NaN (its first backward, 410 ms, includes
  loading the hoisted module);
- over 15 minutes (15 steps), against centred finite differences of the forward
  (`tools/ad/compiled_reverse_fd_check.py`, J the mean theta_m within 1,500 km of 40N 100W, levels 1-10), AD/FD at eps
  1e-2, 1e-3, 1e-4: rho 1.0081, 1.0002, 1.0007; rho_theta 1.2907, 1.0067, 0.9960; rho_u 0.9973, 0.9488, 0.9540; rho_w
  1.0005, 0.9956, 0.9445; moisture 0.9312, 1.0686, 0.2398; all blocks at once 0.9167, 0.9954, 1.0011. The stock
  reverse gives the same ratios to 4 digits: the spread is the binary32 forward's (nonlinearity at the large size,
  rounding at the small), and moisture barely moves this metric in the dry step;
- speed, one step, warm (median), the same process: in the card tape the backward 166 ms stock against 150 ms hoisted
  (1.11x); in host offload 5.15 s against 3.20 s (1.61x), recording 3.20 s against 1.73 s, with 16.7 GB against 11.3
  GB copied to the host; each of the ten kernels 1.16x to 2.02x faster a call than its gather reverse (median of 10
  profiled runs). The card was shared with other work while this ran;
- with the option off, the 3 km hrrrv5 forecast (30,120 cells, 1 h) and the default `adjoint-test` and `sensitivity`
  at 120 km are byte-identical to the build without it.

**At 60 km** (`x1.163842`, 163,842 cells, 55 levels, dt 300 s, GFS 2026-11-20 00Z; 15 minutes, 3 steps; the
step-checkpointed reverse `run_dycore_revolve_adjoint` with host offload and the snapshots of 4 MiB and up on disk;
the same 32 GB card, shared; check of 8 Dec 2026), called through the engine:

- hoisted against stock, relative L2 by block: rho 9.4e-7, rho_theta 2.8e-6, rho_u 2.3e-6, rho_w 3.7e-5, scalars
  1.7e-6; no NaN; 339 hoisted launches;
- against centred finite differences of the forward (J: mean theta_m plus the mean squares of rho_u and rho_w,
  levels 8-25, within 2,000 km of 45N 30W; per-level random directions), AD/FD at eps 1e-2, 1e-3, 1e-4, the same in
  both reverses to 4 digits: rho 1.0092, 0.9974, 1.0155; rho_theta 1.0052, 1.0002, 0.9974; rho_u 1.0006, 1.0062,
  0.8788; rho_w 1.036, 0.713, -0.055 (its response, about 1e-5, is below the binary32 forward's difference floor
  at the two smaller sizes); moisture 0.9332, 0.9210, 0.5054; all blocks at once 0.9791, 1.0019, 0.9845. Moisture
  sits 7 % under a finite difference that agrees with itself to 1.3 % at the two larger sizes, in the stock reverse
  as in the hoisted one: a shortfall of the compiled reverse's moisture gradient, not of this option;
- card peak 10.9 GB in both (pool samples); the reverse of the three steps 1,774 s hoisted against 3,342 s stock
  (1.88x), most of it writing and reading the snapshots on disk (about 55 and 82 GB a step).

The door does not admit that run on a 32 GB card: it prices the host offload above 60,000 cells from a 32.42 GB
out-of-memory of an earlier build (27 Nov 2026) and refuses 60 km at 55 levels (at 45 levels it needs about
27 GiB free). The 3 km regional check is in "The options together on the regional moist model" below.

## EXPERIMENTAL: dead-tape pruning and the card tape arena (host offload, off by default)

    WOOF_HEX_AD_DEAD_TAPE_PRUNE=1 WOOF_HEX_AD_TAPE_ARENA_GIB=16 python ...   # or dead_tape_prune=True, tape_arena_gib=16

on `run_dycore_uncheckpointed_adjoint`, `run_dycore_revolve_adjoint` and `NativeCompiledAdjointEngine`. Both are
read when the engine opens, so a door run (`adjoint-test`, `sensitivity`, the regional moist model) takes them from
the environment. Both act only with host offload (`offload_intermediates=True`); the card tape is unchanged.

**What it is.**
- `WOOF_HEX_AD_DEAD_TAPE_PRUNE=1`: with host offload and the gather reverses, a launch copies to the host only the
  primal inputs its gather reverse reads (`PRIMAL_READ_INDICES` in `kernels/mpas_v841_fast_gather.py`, a row for each
  of the 77 gather kernels; 27 linear kernels read none). Every other input keeps its identity alone, for the
  gradient store. With `freeze_fct_limiter_ad=True` the limiter's bounds and ratios, and the forward outputs only
  the limiter's branches read, are not kept either. Under `--compiled-dycore-kernels hoisted` the hoisted table
  keeps the ten hoisted kernels' rows. Refused by name without the gather reverses (`use_fast_gather=False`).
- `WOOF_HEX_AD_TAPE_ARENA_GIB=G` (or `auto`): the snapshots host offload keeps go to one card-resident arena of G GiB
  (256-byte aligned, reset in O(1) after each reverse) instead of host memory; a snapshot that does not fit goes to
  the host as before. `auto` takes 55 % of free card memory on a card of 40 GiB or more and stays off below that; the
  engine says in one log line why the arena is off whenever the variable is set, and the run's info carries
  `tape_arena_note`, `tape_arena_capacity_bytes`, `tape_arena_peak_bytes`, `host_snap_spills`.

**How it stops instead of giving a wrong gradient.**
- A kernel taped with pruning on that has no row stops the recording with `RuntimeError` naming it.
- A row that leaves out an input its reverse reads: the reverse is handed an identity where a value belongs, and the
  engine stops it with `RuntimeError` naming the kernel and the inputs it held as identity only. The few gather
  reverses that take a null pointer for an absent input say for each such input when the kernel does not read it;
  any other pruned input there stops the same way.
- `tests/test_ad_compiled_dead_tape_prune.py` (CPU) checks the table against the gather dispatch, both stops, the
  defaults and the arena.

**What it is not.** Not on by default, and not a new derivative: the reverse kernels are the same.

**Measured.**
Host offload, record plus backward a step, read from each run's own timing line (8 Dec 2026):

| case | card | both off | pruning | pruning + arena |
|---|---|---:|---:|---:|
| 60 km `x1.163842`, 163,842 cells, 55 levels, 3 steps of 300 s, binary32, the 2024-05-21 00Z start | 96 GB Blackwell (RTX PRO 6000), other jobs on the box's other cards | 99.5 s | 28.9 s | 28.9 s (16 GiB) |
| 120 km `x1.40962`, 55 levels, 3 steps of 600 s, binary64 | 32 GB Blackwell (RTX 5090), shared | 17.88 s | 4.19 s | 2.63 s (8 GiB) |

- Gradients, word for word, every state block (rho, rho_theta, rho_u, rho_w, scalars): 0 differing words of 99.3
  million at 60 km and of 27.1 million at 120 km, pruning and pruning with the arena each against both off, and both
  off against the build before the switches (3017d265). The forward with the adjoint off: the same sha256 in every
  run (60 km fbd0881b..., 120 km 2aed69e5...). Dot test of the same reverse: 1.4e-7 (60 km, binary32), 4.5e-15 and
  2.7e-15 (120 km, binary64).
- What pruning leaves out at 60 km over the 3 steps: 4,319 inputs, 248 GB not copied to the host; 86.8 GB still
  copied. The 16 GiB arena held 17.2 GB of that and gave no further time at 60 km; at 120 km the 8 GiB arena held
  8.6 GB and took the step from 4.19 to 2.63 s.
- The stop by name on a real reverse: with index 0 taken out of `divergence_damping_f32`'s row, the 60 km and 120 km
  reverses stop with `RuntimeError: divergence_damping_f32: its reverse read a primal input the read-index table said
  it does not read (inputs kept as identity only: [0, 10])`.
- `WOOF_HEX_AD_TAPE_ARENA_GIB=auto` on the 32 GB card logs `no tape arena: auto sizing needs a card of 40 GiB or more
  with 16 GiB free; this card has 31.4 GiB, 30.4 GiB free; set a size in GiB to force one`.
- Not measured here: the 15 km mesh (its single-card compiled reverse does not fit a 96 GB card; the multi-rank
  route on 8 cards was not run for this option).

## EXPERIMENTAL: the compressed card tape (`HEX_AD_TAPE_COMPRESSION`, off by default)

    HEX_AD_TAPE_COMPRESSION=int8_block python ...   # or fp16_scaled; or tape_compression="int8_block"

The card tape keeps a copy of every buffer a recorded launch overwrites, so the reverse can put it back. With this
setting those copies of binary32 and binary64 buffers are stored compressed on the card, in blocks of 256 words:
`fp16_scaled` keeps each word as a binary16 scaled by its block's largest magnitude (about half the bytes of
binary32), `int8_block` as an 8-bit step between its block's least and greatest value (about a quarter). The
reverse rules then read the restored, rounded inputs: the derivative is that of a forward whose saved inputs were
rounded so, not the exact one, and the gradient is checked against the exact tape below. The forward run itself is
not changed, and the gradient arithmetic is not either.

- Left exact whatever the setting: the snapshots of the FCT limiter kernels (`fct_*`, whose reverse divides by the
  limiter's near-zero denominators: compressed, they gave a gradient wrong by eight orders of magnitude on dry
  columns), any buffer that is not binary32 or binary64, the halo exchanges' snapshots, and every snapshot of an
  engine with host offload (`offload_intermediates`, and with it the card tape arena above): that engine keeps its
  snapshots on the host and prints one line that the setting does not reach them.
- Unset, `none` or empty: the tape copies bytes exactly as before and keeps no record of buffer types; the run's
  receipt and `info` carry no compression keys. With the setting `info` names the codec, the raw and stored bytes
  and the ratio (`tape_compression`, `tape_raw_bytes`, `tape_stored_bytes`, `tape_compression_ratio`).
- Measured by its builder on woof hex 0.7.5 (6 Dec 2026; 60 km x1.163842 L55, one 96 GB RTX PRO 6000, one step):
  the tape of a step held 25,514,645,736 bytes exact, 13,699,382,528 with `fp16_scaled` and 7,838,268,408 with
  `int8_block` (3.26 times smaller); the gradients' aggregate relative L2 difference from the exact tape 1.3e-5 and
  3.5e-4. Two steps without checkpoints ran out of memory on that card with the exact tape and ran with `int8_block`
  (14.6 GiB of tape). Not yet measured beside dead-tape pruning and the tape arena of this release.
- `tests/test_ad_compressed_steptape.py` (card tier): the default tape bit for bit, each codec's round trip at awkward
  lengths and scales, the lossless cases, host spill and streams, `reverse_many`, and a multi-step adjoint against the
  exact tape.

## Condensate added to clear air

Three places gave a derivative of exactly 0 to cloud, rain, ice, snow or graupel where the forecast has none, so no
gradient could ask for any: the transport's limiter (`fct_finish_v841`, whose bound on what a cell may lose is 0 where the
cell is empty), a region's second floor at zero one launch later (`fct_copy_back_v841`, recorded route), and TEMPO, which
sets a mixing ratio at or below 1e-12 kg/kg to zero before it does anything. All now answer with the derivative from above,
since an absent amount can only rise. The forecast does not change.

- **Transport:** the one-sided derivative at the tie of the limiter and of max(0, value). Exact. A published kernel set has
  both kernels replaced when it is loaded (`woof.hex.ad.kset_repair`, by the image's own sha256).
- **TEMPO:** two further passes over the same columns, read for the condensates a cell holds less than 1e-6 kg/kg of: one
  with cloud water at 1e-6 and rain at 3e-5 kg/kg in those cells, one with ice at 1e-5, snow and graupel at 3e-5. Every other
  input keeps the pass at the forecast's own state, and the tangent and the reverse read the same passes. Rain is read beside
  no ice, snow or graupel that is not there: read in one pass with 1e-6 of all five, rain below 0 C froze onto them, and the
  derivative said +0.31 to +0.33 K for each g/kg of rain where the forecast cools by 0.05 to 0.08; with two passes it says -0.05
  to -0.08 (real storm columns, TEMPO alone, one 20 s call). gpuwm 3.1 holds the rule and the measurements
  (`woof.ad.tempo_gfs.clear_air`, `TempoPhase2(clear_air_amount=...)`, 0 for the old zero); the zero-tape phase two and the
  window runner (`AD_TEMPO_CLEAR_AIR`, RUNNER.md) follow it.
  Rain put into clear air colder than about -20 C is not answered for: the forecast freezes it by a table read by bin
  number, which has no slope. Built columns, one 20 s call: at -30 to -25 C the forecast warms by 0.21 K for each g/kg and the
  derivative says -0.08; from -20 C up the two agree.
  `--compiled-tempo-smooth` keeps its own smoothed derivative.

Checked on the regional moist model: a real 3 km region (10,739 cells, 59 levels, hrrrv5 start, boundary zone held), two
steps of 20 s, one 96 GB card, 22 Dec 2026. Condensate went into the 66,197 clear cells of the lowest 20 levels (of 180,480)
and J is the mean theta_m of those cells at the end. Change of J, K:

| Added | Forecast | Gradient before | Gradient now |
|---|---|---|---|
| cloud water 0.3 g/kg | -0.580 | -0.017 | -0.602 |
| cloud ice 0.3 g/kg | -0.675 | 0.0001 | -0.703 |
| snow 0.3 g/kg | -0.117 | 0.0001 | -0.168 |
| graupel 0.3 g/kg | -0.078 | -0.0001 | -0.168 |
| rain 0.3 g/kg | -0.047 | -0.045 | -0.103 |
| cloud water 0.003 g/kg | -0.00603 | -0.00017 | -0.00602 |
| cloud ice 0.003 g/kg | -0.00706 | 0.0000 | -0.00703 |
| snow 0.003 g/kg | -0.00118 | 0.0000 | -0.00168 |
| graupel 0.003 g/kg | -0.00150 | 0.0000 | -0.00168 |
| rain 0.003 g/kg | -0.00048 | -0.00045 | -0.00103 |

Cloud water and ice hold within 4 %. Snow reads 1.4 times the forecast's change, graupel 1.1 times for a little and 2.1 for
0.3 g/kg. **Rain now reads 2.2 times the forecast's change, where the old sum agreed by accident.** The old gradient was large in 5,621
of the cells: transport has brought a trace of rain into 5,474 of them by the time TEMPO is first called (median 1.5e-10
kg/kg), and TEMPO's own derivative at a trace says that it evaporates whole: -1,624 K per kg/kg against the forecast's -39,
before and now. In the other 60,576 cells the forecast gives -169, the old gradient gave -14 and the new one gives -225. So
the rule brings the empty cells from nothing to 1.3 times the forecast's change, and the cells with a trace stay as they were.

The recorded route, on the packed 12 km example `hrrrv5-q12.96.2890.n40.60w91.30` (15 steps of 60 s, region boundary on, same
card and day): 0.3 g/kg of cloud water in the 14,757 clear cells of the lowest 20 levels within 150 km changes the forecast's
measure, the mean theta_m there, by -0.1721 K (-0.1714 to -0.1722 per unit for sizes 1 to 0.01). The gradient said -0.0084 with the
published kernels and says -0.1765 now. Other species were not run on this route.

Where the answer is not to be used: cloud water added to air colder than 236 K. It freezes at once, and the forecast's own
answer per kilogram changes sign with the amount.

Cost: the second pass adds 90 to 108 ms to a reverse step of 921 to 934 ms on this region (binary64 derivative), 10 to 12 %.

## EXPERIMENTAL: TEMPO options of the regional moist model

On `--compiled-model regional-moist`, `--compiled-tempo zero-tape` (a faster reverse of the same TEMPO forward) and
`--compiled-tempo-smooth [Q]` (the derivative of a smoothed TEMPO, not of TEMPO) are opt-in, off by default:
[COMPILED-TEMPO.md](COMPILED-TEMPO.md). Each is refused by name on the dry `--dycore-only` step and on the window
route.

## EXPERIMENTAL: the options together on the regional moist model (off by default)

    woof hex adjoint-test --reverse compiled --compiled-model regional-moist --grid G --init I --case RUN \
        --compiled-start RUN/history.2026-12-07_00.15.00.nc --steps 45 --metric t2m \
        --inner-physics simplified --compiled-dycore-kernels hoisted --compiled-tempo zero-tape

Every word of this page that names an option of the regional moist model can be given with the others:
`--inner-physics simplified` (SIMPLIFIED linearised physics, not RRTMG, MYNN or RUC), `--compiled-dycore-kernels
hoisted` (the level-hoisted binary32 reverses of ten dynamical-core kernels, run by the model's own step engine),
`--compiled-tempo zero-tape` and `--compiled-tempo-smooth [Q]`. Each stays off by default. On this model
`--compiled-dycore-kernels hoisted` needs no `--reverse-precision` word (the model is binary32 throughout) and is
refused by name with `--ad-grad-prec f64`. The receipt says what ran (`dycore_kernels`, `compiled_tempo`,
`compiled_tempo_phase2`, `inner_physics`).

Measured on 8 Dec 2026 on a 32 GB card of compute capability 12.0 through the home card pool: the
30,120-cell 3 km region q3.96.30120.n41.50w75.00 (59 levels), REFS 2026-12-07 00Z, 45 steps of 20 s (15 minutes) from
the 00:15 history of a 30-minute hrrrv5 forecast of the region, its boundary zone held between that forecast's 00:15
and 00:30 histories; the door's own finite-difference check (each block along its own gradient, sizes 0.1 / 1 / 10).

- **With every option off** the model is the one above: its binary64-accumulated sensitivity over 5 steps is the
  same bytes in all 8 fields as before the options were joined, and adjoint-test gives the same ratios.
- **hoisted on this model gives the stock gradient.** Against binary64 accumulation of the stock reverse, the hoisted
  binary32 gradient parts by what the stock binary32 one does: over 3 steps rho 2.64e-6 (stock 2.65e-6), rho_theta
  2.06e-6 (2.05e-6), rho_u 2.32e-6 (2.33e-6), rho_w 4.67e-6 (4.62e-6), scalars 6.1e-7 (1.3e-6); 104 hoisted
  launches a step.
- **Under strict numerics** (`WOOF_HEX_NUMERICS=strict`, as the test battery runs) the model's binary32-accumulated
  reverse is not the same from one reverse to the next in a process: over 3 steps with a random rho_theta seed, the
  second reverse of a trajectory parts from the first by 1.06e-3 (rho), 6.5e-4 (rho_theta), 3.3e-5 (rho_u) with the
  stock kernels, against 2e-6 under the default fast numerics; with `--ad-grad-prec f64` the two are the same bytes.
  Under strict numerics the hoisted reverse matched one of the two stock reverses to 2e-6, so this is the model's,
  not the option's. The cause is not found; the door's adjoint-test under strict numerics may read its binary32
  repeat above the 1e-4 bar.
- **Speed** (sensitivity through the door, one forward with its tape and one reverse; the second of two rounds,
  measured by the model):

  | options | forward | reverse |
  | --- | --- | --- |
  | none | 4.85 s | 15.54 s |
  | `--compiled-dycore-kernels hoisted --compiled-tempo zero-tape` | 4.56 s | 8.86 s |
  | `--inner-physics simplified` | 6.15 s | 15.97 s |
  | `--inner-physics simplified` with hoisted and zero-tape | 5.75 s | 9.39 s |
  | all four, `--compiled-tempo-smooth` included | 5.60 s | 9.30 s |

  The two speed options take the 15-minute reverse from 15.5 s to 8.9 s (1.75x), and to 9.4 s from 16.0 s (1.70x)
  with the simplified physics on.
- **Finite differences, `--inner-physics simplified` with hoisted and zero-tape: PASS on both measures.**
  - J the mean theta_m of levels 1-20: rho 0.995 / 0.995 / 0.993, rho_theta 0.994 / 0.993 / 0.992, rho_u 0.915 /
    0.903 / 0.900, rho_w 1.001 / 1.000 / 0.984, qv 1.04 / 0.986 / 0.987, condensate -1.07 / 1.06 / 0.91, tskin 0.999
    / 1.000 / 1.018, tsoil 1.000 / 1.000 / 1.001, whole state 0.995 / 0.995 / 0.992; the numbers ni nr not resolved.
  - J t2m: rho 0.979 / 0.979 / 0.974, rho_theta 0.985 / 0.984 / 0.975, rho_u 0.969 / 0.955 / 0.953, rho_w 1.000 /
    1.000 / 0.983, qv 1.036 / 0.939 / 0.936, condensate -3.6 / 0.95 / 0.74, tskin 1.001 / 1.000 / 1.005, tsoil 1.000
    / 1.000 / 1.000, whole state 0.993 / 0.993 / 0.983; the numbers not resolved.
  - Each option added alone to the simplified physics leaves the theta_m ratios of rho, rho_theta and qv where they
    were (0.99, 0.99, 0.99).
- **With `--compiled-tempo-smooth` too (all four): t2m PASS, theta_m FAIL.** J t2m: rho 0.984 / 0.985 / 0.977,
  rho_theta 0.988 / 0.988 / 0.980, rho_u 0.983 / 0.988 / 0.986, qv 0.960 / 0.946 / 0.935, whole state 0.995 / 0.994
  / 0.984. J theta_m: rho 0.713 / 0.709 / 0.709, rho_theta 0.749 / 0.752 / 0.752, qv 0.81 / 0.78 / 0.78 (resolved:
  the three sizes agree, so the gradient is wrong there, not noisy); rho_u, rho_w, tskin, tsoil and the whole
  state 0.946-1.018.
- **`--compiled-tempo-smooth` is the weak option, by name.** On theta_m over 15 minutes its gradient fails on the
  model alone (rho 0.38-0.39, rho_theta 0.39, rho_u 0.12-0.13, qv 0.12-0.22) and with the simplified physics (above); over 5
  minutes (15 steps) with the simplified physics it holds (rho 0.998, rho_theta 0.998, rho_u 0.999, qv 0.998 at size
  1). With a larger scale, `--compiled-tempo-smooth 1e-4`, on the model alone it reads rho 0.77, rho_theta 0.81,
  rho_u 0.74, qv 0.84: closer, still outside. Without it the same model and measure hold (rho 0.98, rho_theta 0.98,
  qv 0.99; rho_u 0.86, the model's known weak block). Its one-call reverse is the transpose of its own tangent; where the 15-minute gradient goes wrong is
  not found. The door says so when the word is given on a window longer than 300 s.

## How it is built

- **Every FCT limiter takes its branches from the forward.** In both the tangent and the gather reverse of
  `fct_horizontal_low_order_scale_elem_v841`, `fct_finish_elem_v841` and `fct_vertical_low_order_v841`, each clamp,
  positivity and flux-sign branch is taken from the forward's own float output, never from a recomputation. So the
  derivative follows the float forward's branches, and no kernel is held off the gather dispatch (`GATHER_OFF` is
  empty).
- **`recover_terrain_w_f32` is on the gather dispatch**, with its interior-level terrain-flux terms.
- `tests/test_ad_compiled_reverse_gpu.py` compares each of these four gather reverses with its taped rule on a real
  start, and runs the true-double whole-step transpose against 1e-10. It runs on a card, with
  `WOOF_HEX_COMPILED_GRID` and `WOOF_HEX_COMPILED_INIT` set.
- `woof/hex/ad/compiled/`: the engine, the compiled rules (`kernels/`, NVRTC only, through CuPy; no compiler other
  than NVRTC runs), a step tape in CuPy, the dycore builder and the door. Nothing in it is imported by the forecast.
- The dycore this route builds is given an `ObservingKernelCache` (a subclass of the forecast's kernel cache): each
  launch is passed to the engine only while an adjoint or tangent is being recorded. A proxy for that dycore's `cp`
  records explicit buffer copies only inside the recorded block; leaving it, normally or by an exception, gives the
  dycore its own `cp` back. No module of cupy, woof or hexcore is patched.
- Nothing outlives the adjoint object: closing the engine (or leaving its `with` block) releases its tape, its
  buffers, its mesh tables and every compiled module and kernel the rules loaded. One engine is open at a time.
- No pointer of a shipped rule carries a restrict qualifier (a test reads every shipped `.cu`, `.cuh` and the CUDA
  held in Python strings).

## Checked

- `tests/test_ad_compiled_reverse.py` (no card): the refusals above, the default route, the shipped kernels and
  their includes, package-relative imports, the help text.
- `tests/test_ad_compiled_reverse_gpu.py` (a card): the dycore's `cp` and the cache after an exception, nothing of
  the engine left after it closes, the tape's restore order; with `WOOF_HEX_COMPILED_GRID` and
  `WOOF_HEX_COMPILED_INIT` set, the door's PASS and the forward check below.
- `tests/test_ad_compiled_hoisted.py` (no card) and `tests/test_ad_compiled_hoisted_gpu.py` (a card; the real-start
  checks with `WOOF_HEX_COMPILED_GRID` and `WOOF_HEX_COMPILED_INIT`): `--compiled-dycore-kernels`, its refusals, the
  shipped kernels and the primal-read table (above).
- `tools/ad/compiled_reverse_fd_check.py --grid G --init I --out DIR --minutes 15 [--dycore-kernels hoisted]`: the
  gradient of the sensitivity metric against centred finite differences of the forward, block by block, at three
  perturbation sizes (default `--eps 1e-2,1e-3,1e-4`), through the step-checkpointed reverse. A size whose
  perturbed forward the engine refuses (its validation flag), or whose J is not finite, is kept in `fd.json` as a
  refused row with the engine's words, and the other sizes still run: on a 120 km start of 2026-12-08 the forward
  refused eps 1e-2 on rho, and 1e-3 and 1e-4 ran. The tool is in the source package (sdist) and the repository, not
  in the wheel.
- `tools/ad/compiled_reverse_forward_bytes.py --grid G --init I --out DIR`: in one process a forward, then the
  compiled adjoint and tangent, then the forward again on a new dycore and on the first one restored to its start;
  each compared byte for byte with the same forward in a fresh `python -I` process. It prints `ALL 0 BYTES` and exits
  0 only when every comparison is 0 bytes and nothing of the engine is left.
