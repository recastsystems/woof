# TEMPO options of the compiled reverse's regional moist model (EXPERIMENTAL, opt-in, off by default)

> **Experimental, opt-in, off by default.** Two words on `adjoint-test` and `sensitivity` with `--reverse compiled
> --compiled-model regional-moist`. With neither word given, nothing changes: the model runs the generated TEMPO
> twin and its reverse as before. Everywhere else (the window route, the dry `--dycore-only` step) each word is
> refused by name before anything is built. Module: `woof.hex.ad.compiled.tempo_fast`.

The regional moist model runs TEMPO v3.2.5 after each dynamics step, as GFS v17's phase two runs it (woof's
generated binary32 twin, `woof.ad.gfs_v17.analytical.tempo325_ad_fast`; **not** hrrrv5's own RRFS-fork TEMPO).
These words change how that TEMPO is differentiated:

## `--compiled-tempo zero-tape`: a faster reverse of the same forward

- **The semi-Lagrangian sedimentation reverse is written out by hand.** The generated reverse of one sedimentation
  sub-step (rain, rain number, graupel) records the step on a per-thread mini-tape and sweeps it back. The hand
  reverse runs the forward step itself first (the binary32 `semilagrangian_sedimentation`, into its work arrays),
  so every departure point, profile value, remapped amount and branch it reads is the forward's, bit for bit,
  and then reverses the step statement by statement, with no tape. It replaces `rev_sl_sedi_step` in the generated
  source. (A first version recomputed the forward with the same expressions instead; on the 3 km start
  below, one column's recomputation took another branch and its rain reverse parted from the generated one by
  2.5 %: dot test 8.0e-4 on qr, 3.9e-4 on nr. Reading the forward's own arrays brought both to the generated
  reverse's level.)
- **It is pinned.** The forward it mirrors (`semilagrangian_sedimentation` of the binary32 namespace), the generated
  reverse it replaces and the number of mini-tape statements it removes are pinned by SHA-256 and count
  (`tempo_fast.PINS`: gpuwm 3.0.13, TEMPO 9adf9ef). On any other generated text the word is
  refused by name ("not the text its hand reverse ... was checked against"), because a changed generator would
  leave the hand reverse differentiating another forward with no error. A test reads the installed engine's
  generated text against the pins.
- **One record a step.** The reverse reads the forward's own record; the generated route records each TEMPO call
  again inside its reverse.
- **Binary32 hand-over, scratch kept.** Exner, theta and the clamp of the hand-over run in binary32 in the reverse,
  and the twin's sedimentation scratch is kept between steps instead of being handed back to the memory pool after
  every step.
- **The forward does not move.** The zero-tape forward is the generated forward bit for bit (a binary64 product
  or quotient of two binary32 numbers rounds to the binary32 result).
- **The reverse moves by rounding only**, and it is about twice as fast: see the table below.

## `--compiled-tempo-smooth [Q]`: the derivative of a SMOOTHED forward, not of TEMPO

- Before TEMPO, each of qc, qr, qi, qs, qg is split into the part TEMPO sees, `q_eff = q r^3 / (1 + r^3)` with
  `r = q / Q`, and the rest, `q - q_eff`, which passes TEMPO untouched and is added back after it (mass is kept).
  `Q` defaults to 5e-6 kg/kg; qi uses `max(Q, 1e-5)`. qv is not split.
- The ice number ni is split in qi's shares (`ni r^3 / (1 + r^3)` with qi's `r` enters TEMPO, the rest is added
  back after it), so the crystals TEMPO sees keep their mean mass. Without it, 2 % of trace ice entered with all of
  its crystals, crystals 50 times too light, and TEMPO's smallest-crystal limit gave ni a step-to-step slope of -4
  to -5.
- The rain number TEMPO sees is at least `qr / m` drops per kg: `sqrt(nr^2 + (qr / m)^2)`, `m` ten times the mean
  drop mass of the largest rain spectrum TEMPO keeps (2.5 mm median volume diameter), below every number TEMPO
  itself leaves. Fall speed depends on rain per drop, so without it the reverse grows as `1 / nr`: in WOOF-RDA,
  at trace rain with 2.3e-6 drops per kg (a real analysis) one reverse step grew by 1.4e9, and by 970 with the
  floor. Both are WOOF-RDA 1.2.5's (tests/test_ad_compiled_tempo_fast.py, without a card).
- After TEMPO, the hard clamp of the theta change at `+/- mp_tend_lim * dt` becomes `lim * tanh(d / lim)`.
- This removes TEMPO's derivative cliffs at trace amounts and the clamp's kink. **It changes the inner model's
  forward**: the gradient is the gradient of this smoothed model. It is for an inner loop that wants a smooth model;
  it is not TEMPO's adjoint, and its numbers are not TEMPO's. Receipts say so (`compiled_tempo_gradient_of`).
- It runs over either reverse (`generated` or `zero-tape`).
- **Weak over 15 minutes, by name.** Through the door's finite-difference check on the 3 km case (8 Dec 2026, a
  theta_m measure, each block along its own gradient) its gradient fails over 45 steps of 20 s: rho 0.38-0.39,
  rho_theta 0.39, qv 0.12-0.22 on the model alone, rho 0.71, rho_theta 0.75, qv 0.78 with `--inner-physics
  simplified`, the three sizes agreeing (so the gradient is wrong there, not noisy); with Q = 1e-4 on the model
  alone rho 0.77, rho_theta 0.81, qv 0.84. Over 15 steps (5 minutes) with
  the simplified physics it holds (0.998 on rho, rho_theta and qv), and on a t2m measure over 45 steps with every
  option on it holds (whole state 0.994). The cause is not found. The door prints a line when the word is given on
  a window longer than 300 s. See "The options together" in [COMPILED-REVERSE.md](COMPILED-REVERSE.md).

## What was checked

All on every column of a real 3 km start: the 30,120-cell region q3.96.30120.n41.50w75.00 (RRFS 2026-12-07 00Z
init, 59 levels), TEMPO as the regional moist model calls it (dt 20 s), on an RTX 4090 (7 Dec 2026).

| check | generated (default) | `zero-tape` |
| --- | --- | --- |
| forward: values that differ from the generated forward (theta and 8 species) | - | 0 |
| reverse against the generated reverse, relative L2, worst field | - | 3.2e-6 (`z_interface`) |
| dot test against the generated tangent-linear, worst input field | 5.9e-6 (qi) | 5.9e-6 (qi) |
| phase two forward + reverse, one step | 100.9 ms | 46.3 ms |

`--compiled-tempo-smooth 5e-6` (zero-tape base), same columns:

- dot test of its reverse against the tangent of its own forward (gate tangent, generated TEMPO tangent, tanh-clamp
  tangent), worst input field: 2.2e-6 (nr);
- the gate kernels against centred differences (relative perturbations of 1e-3, 5e-3, 2e-2): 0.9997 to 1.0005 in
  14 of 15 rows; qs at 5e-3 read 0.9335 (1.00004 and 1.00015 at the other two sizes); the tanh clamp 0.9985,
  1.000006, 1.0001;
- how far the smoothed forward moves from TEMPO's after one call, where the amount is at least 2e-5 kg/kg: median
  relative change qr 1.3e-4, qi 1.7e-4, qs 8.9e-4, qg 1.8e-3, qc 0; largest 36 % (qr), 35 % (qs), 21 % (qi) in a
  few cells; theta at most 0.018 K.

**Against finite differences of one TEMPO call, column by column** (7 Dec 2026, RTX 4090, the same 30,120 columns,
dt 20 s). TEMPO acts on each column alone, so one pair of perturbed calls gives a centred difference for every column:
J_i = <y_i, F(x)_i> over theta and the eight species (y random), each input field perturbed by a random relative
amount e. At e = 1e-3 the median AD/FD over the columns is 1.0000 for every field (qr 0.997, nr 0.999), for the
generated, the zero-tape and the smoothed phase two alike; the zero-tape numbers equal the generated ones to the
digits printed. Share of columns within 1 % at e = 1e-3, generated and zero-tape: theta 0.19, pressure 0.42, qv 0.80,
qc 0.61, qr 0.32, qi 0.82, qs 0.80, qg 0.77, nr 0.43; smoothed: theta 0.17, pressure 0.38, qv 0.77, qc 0.62, qr 0.42,
qi 0.82, qs 0.81, qg 0.94, nr 0.43. The other columns take another branch of TEMPO (its thresholds, the clamp) in a
perturbed call. Summed over all columns, those switches swamp the derivative (whole-domain AD/FD at e = 1e-3: theta
1.31, qr 0.27, qs 9.2), with either reverse and with the smoothing, which gates trace amounts only and leaves TEMPO's
other switches in place. At e = 1e-2 on theta (about 3 K) the median is 0.02: outside the linear range.

**Coupled, 15 minutes, through the regional moist model** (7 Dec 2026, RTX 5090, 45 steps of 20 s from the RRFS
00Z start of the same region; the model of `--compiled-model regional-moist`, `woof.hex.ad.compiled.regional`, with
its boundary zone held between the start and the 00:15 state of a hrrrv5 forecast from the same start; the option
plugged in by `tempo_fast.apply`, the call the door makes). Three measures at the window end, each its own reverse:
Jth, the interior mean of rho_theta/rho; Jcnd, the interior mean of qc+qr+qi+qs+qg; Jrnd, a random weighting of
every interior value. Perturbations, interior only: "scale" multiplies a block by (1 +/- e); "rand" multiplies each
value by (1 +/- e r), r random. Centred differences; the forward repeats to the bit (a second run gives the same J).

- **zero-tape gives the generated gradient.** Relative L2 per block, Jth: rho 5.6e-7, rho_theta 5.7e-7, rho_u 1.1e-6,
  rho_w 6.8e-7, qv 1.5e-6, condensate 2.0e-5, numbers 3.9e-6; Jcnd up to 9.7e-5 (condensate). Every AD/FD ratio below
  is the same for both reverses to the digits printed.
- **Faster.** The 45-step reverse (dynamics and TEMPO) takes 10.1 to 10.4 s against 17.4 to 20.1 s for the
  generated reverse; the forward 12.6 s against 34.4 s (the generated figure includes its first compile).
- **AD/FD, "scale" perturbations, e = 1e-4 / 1e-3 / 1e-2, generated and zero-tape:**

  | block | Jth | Jcnd |
  | --- | --- | --- |
  | rho | 1.0000 / 1.0001 / 1.0021 | 1.0023 / 1.0025 / 1.0186 |
  | rho_theta | 1.0000 / 1.0000 / 1.0030 | 1.0030 / 1.0035 / 1.0609 |
  | rho_u | 0.9990 / 0.9994 / 0.9976 | 1.0227 / 0.9984 / 0.9989 |
  | rho_w | -0.066 / 0.848 / 0.657 | -0.008 / 0.094 / 0.790 |
  | qv | 0.9973 / 0.9957 / 0.9959 | 1.0013 / 0.9965 / 0.9973 |
  | condensate | 1.052 / 0.986 / 0.986 | 1.0060 / 1.0016 / 1.0016 |
  | numbers (ni, nr) | -0.61 / -0.12 / 0.20 | 2.00 / 0.972 / 0.985 |
  | all blocks | 1.0016 / 1.0012 / 1.0010 | 0.967 / 0.973 / 0.979 |

  The gradient holds for the mass, heat, momentum, vapour and condensate blocks and for all blocks together. It does
  NOT hold for rho_w (its derivative is small and the window answers a change of w through switches) or for the
  number concentrations on Jth.
- **It does not hold on random perturbations or on the random measure.** "rand" on condensate: Jth 0.24 / 0.08 /
  0.53, Jcnd 0.16 / -0.02 / -0.03; Jrnd on every block and size: between -69 and 28. A value-by-value random change
  moves many cells across TEMPO's thresholds, the transport limiter and the clamps at once; over 15 minutes those
  switches swamp the derivative, whichever reverse is used.
- **`--compiled-tempo-smooth 5e-6`** (over either reverse: the two give the same ratios). "scale", Jth / Jcnd: rho
  1.0000 / 1.0042 at 1e-4, rho_theta 1.0000 / 1.0036, rho_u 1.0063 / 1.0153, qv 0.9981 / 0.9953, condensate
  0.955 / 1.011 (0.960 / 1.004 at 1e-3), all 1.0015 / 0.970. rho_w (0.08 / 0.07) and numbers on Jth (-0.007, 0.15,
  0.09) still fail, and the "rand" rows still fail (condensate, Jth: -0.03 / -0.20 / 13.5). The smoothing removes the
  very large derivatives at trace amounts (the norm of the Jth gradient on the scalars falls from 772 to 8.8); it
  does not make the window's gradient hold where TEMPO's other switches act.

## Refused by name

- Either word without `--reverse compiled --compiled-model regional-moist` (the window route has its own TEMPO
  derivative images; the dry dynamical core step runs no TEMPO).
- `--compiled-tempo-smooth Q` with `Q` not a positive number.
- `zero-tape` on an engine whose generated TEMPO adjoint is not the pinned text.
- Either word while woof's AD stabilization damping is on in the process (its environment policy): these phase twos
  do not carry its weights.

## Where it comes from

The zero-tape reverse is derived from `semilagrangian_sedimentation` of NCAR TEMPO v3.2.5 (Juang and Hong 2010) as
woof composes it; TEMPO is Apache-2.0 (NOTICE section 9; THIRD-PARTY-NOTICES.txt). The smooth gate and tanh clamp
are project code.

## Tests

- `tests/test_ad_compiled_tempo_fast.py` (no card): the words, off by default, labelled experimental; each refused
  by name off the regional moist model; the pinned splice and its refusal on any other text; the pins against the
  installed engine's generated text; the gate's closed-form derivative; the default leaves the model untouched;
  the rain number floor and the ice number share on the smoothed phase two (its kernels built by the host compiler,
  NumPy for CuPy, around a stand-in scheme whose rain fall goes as one over the rain number): a bounded rain-number
  reverse at near-dropless trace rain, real rain keeps its number, the crystals TEMPO sees keep their mass, and
  the reverse against centred differences.
- `tests/test_ad_compiled_tempo_fast_gpu.py` (a card): the zero-tape forward bit for bit the generated one; its
  reverse within 1e-4 of the generated reverse, field by field; the smoothed reverse against centred differences.
  Every column of a real start with `WOOF_HEX_COMPILED_INIT` set, else 2,048 built columns. On a card of compute
  capability 8.9 all 24 pass (7 Dec 2026). On a card of compute capability 12.0 (8 Dec 2026, the same 3 km start,
  the test suite's strict numerics) the result depends on the CUDA compiler that builds woof's generated TEMPO
  reverse. Built by NVRTC 12 (CuPy for CUDA 12) for compute capability 12.x, 9 of 24 exceed the dot bar of 1e-4:
  the GENERATED reverse against the generated tangent (theta 4.0e-3, pressure 1.0e-3, z_interface 2.9e-3, qv
  2.9e-3, qc 1.7e-4) and the smoothed reverse against its own tangent (theta 4.0e-3, pressure 6.5e-4, qv 1.6e-4,
  qc 3.9e-3); in those five fields the test stops at the generated reverse, so the zero-tape one is not reached
  there. Built as compute_89 PTX on the same card, all 24 pass. NVRTC 13 (CuPy for CUDA 13, the `[ad]` extra)
  builds it wrong too, on a smaller scale: with its card build, one column of the start misses its own tangent by
  0.2 to 0.7 % in every field and one z_interface dot test misses by 1.13e-4 against its 1e-4 bar (23 of 24;
  NVRTC 13.2 and 13.5, cubin or compute_120 PTX alike). With gpuwm 3.0.14 the engine builds the twin as
  compute_89 PTX on every compute capability 12.x card under every NVRTC (worst field at most 6.3e-6 under NVRTC 13), and
  when the driver is older than the NVRTC (it cannot read that NVRTC's PTX) it links the PTX for the card with the
  NVRTC's nvJitLink, which the `[gpu-cu13]` extra installs; with neither it refuses by name. All 24 pass.
  woof hex builds its zero-tape module by the engine's compiler rule when the installed engine has one
  (`tempo325_ad_fast.twin_compile_target`); gpuwm 3.0.13 has none, so on it the NVRTC 12 result stands.
- **Known failures (22 December 2026, both options experimental and off by default).** The file has 27 tests: all pass on
  its built columns, 2 miss the 1e-4 bar on one real start of a forecast hour (`arwen_mpas_column`, 28 July 2026): cloud ice
  (`qi`) by 1.9e-4 with the generated reverse, and rain (`qr`) with `--compiled-tempo-smooth` by 1.1e-3, 2.5e-3 in another run.
