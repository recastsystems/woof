# The compiled reverse (EXPERIMENTAL, opt-in, off by default)

> **Experimental, opt-in, off by default: sm_120 only, one card, meshes up to the largest checked (60 km).** Scope:
> the dry dynamical-core step. Every other compute capability is refused by name before any card, sm_89 included:
> "--reverse compiled is checked on sm_120 only in this release; sm_XY is refused until a run on that architecture
> has checked it". 60 km runs in the card tape and needs a card with about 55 GiB free at 55 levels (its measured card peak plus 10 %);
> on a smaller card it is refused by name with the need. Every mesh larger than 60 km is refused by name: 30 km and
> the 210,178-cell variable mesh until their whole-step run, 15 km at every rank count. The checked sizes are one
> table, `SIZES_CHECKED`. The multi-rank halo adjoint and the physics-parameter gradients are Python calls with no
> door yet (below).

`--reverse compiled` runs the tangent and the adjoint of hex's **dry v8.4.1 dynamical core step** through compiled
derivative rules, one per CUDA kernel of the step, on one card. The default, `--reverse window`, is the route the
doors ran before this option existed, unchanged: a recorded window of the whole forecast.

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
  - sm_89.
- **Fixed (27 Nov 2026):** the taped double rule of `fct_vertical_low_order_v841` decided its branch on a
  recomputed residual; it now takes it from the forward's `vres` (a hand edit in
  `generated/mpas_transport_v841_ad.cu`, not yet in its generator).

## What it covers

> **In WOOF 1.2.1** recording a plan from a start of your own (`--init FILE`, `--init example`) is not supported: the derivative commands run on the example rows' own plans (`--row`).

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
- **Sizes on one card** (the door runs one rank on one card):

  | mesh | levels | what happens |
  | --- | --- | --- |
  | 120 km `x1.40962` | 45 or 55 | fits (whole-step runs on 32 GB and 96 GB cards) |
  | 60 km `x1.163842` | 55 | the card tape, a 51,532 MiB card peak for 1 step: a card with about 55 GiB free. Refused by name on a 32 GB card |
  | 30 km `x1.655362`, variable `x1.210178` | any | **refused**: no whole-step run at that size yet |
  | 15 km `x1.2621442` | 45 | **refused**: the compiled reverse ran out of card memory at 94.35 GiB (a separate run) |
  | 15 km `x1.2621442` | 55, dt 90 | **refused**: on a whole 97 GB card the forward alone peaked at 85.97 GiB, and the 1-step reverse (host offload) ran out in the backward with 100.26 GB allocated (the 2-step checkpointed one the same way); host memory held 759.8 GB (785.2 GB checkpointed) |
- **Not covered, refused by name before any card is taken:**
  - any physics: a row or a plan (`--row`, `--plan`, `--mesh`, `--init` without `--dycore-only`), `--cumulus`,
    `--hrrrv5-rules`, `--tempo-image`, `--boundary-layer`, `--radiation-seed`, `--physics-mode`;
  - more than one card or rank (`--cards A,B`, `--record-ranks`, `--rank-plans`): the door runs one rank on one
    card; the multi-rank halo adjoint is a Python call with no door yet (below);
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

## Python only, EXPERIMENTAL: the multi-rank halo adjoint and the physics-parameter gradients

No door reaches these yet; each is a Python call, off unless called.

- **`woof.hex.ad.compiled.halo_ad`:** the exact transpose of the v8.4.1 halo exchange, and the multi-rank tangent
  and reverse of the dry step over it (`build_partitioned_dry_dycores`, `run_multi_rank_dycore_tl`,
  `run_multi_rank_dycore_adjoint`, `run_multi_rank_halo_transpose_test`). Checked: the transpose alone at 1e-15 to
  1e-14 at 60 km and 30 km (2 and 4 ranks, one 32 GB card); the whole step at 120 km, 2 ranks, dot 1.8e-14, forward
  equal to the one-card forward to the bit. Limits: the scalar-transport gradient differs from the one-card gradient
  by a relative L2 of 6.4e-3 at 120 km (the dynamics fields by 1e-6 or less); there is no memory plan, and 60 km at
  2 or 4 ranks does not fit one 32 GB card (60 km at 2 and 4 ranks was measured on a 96 GB
  card: 1.47e-15 and 2.51e-14); the process and NCCL links have the reverse only.
- **`woof.hex.ad.compiled.param_ad`:** tangent and reverse with respect to scheme literals, over one scheme call's
  argument arrays given by the caller: `MynnSurfaceParamAD` (three surface-layer constants), `UgwpOroParamAD` (four
  orographic drag constants), `GfsSasParamAD` (`sas_c0_autoconv`, `sas_c1_downdraft`), `UgwpNgwParamAD`
  (`ngw_amp`), with `ParamTLContext` holding the values, tangents and gradients. Checked on all 163,842 columns of a
  real 60 km start: dots in double and single; the tangent against finite differences within 0.03 % on smooth
  columns for the MYNN, orographic and SAS knobs (columns where the scheme switches branch are counted apart), and
  within 0.3 % on the column totals for `ngw_amp`. Refused by name: a tangent on
  `sas_pgcon` (no output of the released SAS depends on it); MYNN and SAS under strict numerics; the orographic
  evaluator on any architecture but sm_120. `run_rrtmgp_chunked` is a forward only (no radiation gradient), chunked
  under the RRTMGP index overflow at 60 km.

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
- `tools/ad/compiled_reverse_forward_bytes.py --grid G --init I --out DIR`: in one process a forward, then the
  compiled adjoint and tangent, then the forward again on a new dycore and on the first one restored to its start;
  each compared byte for byte with the same forward in a fresh `python -I` process. It prints `ALL 0 BYTES` and exits
  0 only when every comparison is 0 bytes and nothing of the engine is left.
