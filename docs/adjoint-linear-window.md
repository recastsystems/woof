# How far a linear model holds at 3 km

This page is shared by woof's adjoint pages (docs/adjoint.md, docs/ad.md). It answers one question: when
you perturb the start of a 3 km convection-permitting forecast, for how long does a linear model (a
tangent-linear, its adjoint, or any other model linear in the perturbation) describe what the forecast really
does?

The checks on the other pages (forward untouched, transpose, repeatability) say the adjoint is the derivative
of the code. They say nothing about this question. A correct adjoint and a short useful window are both true
at once.

**Scope of every number on this page.** Measured with woof's regional engine and full physics (Thompson
microphysics, YSU, Noah, RTE+RRTMGP, time step 15 s) on one day, two domains, one physics suite and one
perturbation shape per family. The forecasts were run with the released engine; except where a line says
"the released tangent", the linear models were built from central differences of those forecasts, not from a
command of this package.

## The cases and the score

- **Convective case:** a 3 km Lambert domain over Iowa, 400 x 400 x 49, started from the HRRR analysis of
  18Z 21 May 2024 with one hour of the engine's own spin-up, deep convection under way. **Quiet case:** the
  same day over Arizona, mostly clear.
- **Perturbation:** a smooth, large-scale perturbation of a realistic size for uncertainty in a start state
  ("amplitude 1"), and the same shape at one tenth of that size. A second family is storm-scale, placed
  inside the convection.
- **Score:** the error of the predicted change against the real change of the nonlinear forecast, in a
  moist-energy norm over the interior of the domain, relative to the size of the real change. 0 is perfect;
  1 is as bad as predicting no change at all. The cosine between the two changes is given beside it.

## The floor under every linear model

Run the real forecast with the perturbation added and with it subtracted. Split the two responses into the
part that changes sign with the perturbation and the part that does not. A model linear in the perturbation
can only produce the first part. The second part is therefore a floor: no tangent-linear, secant, fitted or
learned linear model can score below it, however it is built. It comes from the real forecast alone.

Convective case, smooth perturbation at amplitude 1, whole state:

| Lead | 5 min | 15 min | 30 min | 60 min | 120 min | 180 min |
|---|---|---|---|---|---|---|
| Floor for any linear model | 0.10 | 0.15 | 0.27 | 0.47 | 0.67 | 0.73 |
| The forecast's own derivative (central difference at one tenth amplitude), applied at amplitude 1 | 0.15 | 0.23 | 0.42 | 0.89 | 1.83 | 2.51 |

What the table says:

- **Past about 30 minutes no single linear model predicts the convective response well.** At 60 minutes the
  best possible linear model is already 0.47 from the truth.
- **After about 45 minutes the exact derivative is worse than the floor by a wide margin, and from 60 minutes
  it is close to predicting nothing** (0.89), then worse than nothing (1.83, 2.51). The response of
  convection to a full-size perturbation saturates; the small-perturbation slope does not know that.
- **The floor is switch-like, not gentle curvature.** At one tenth of the amplitude it is still 0.34 at
  60 minutes (0.47 at full size). Shrinking the perturbation does not buy linearity in proportion.
- **By field** at 60 minutes the floor is 0.87 for vertical velocity, 0.79 for cloud water, 0.78 for rain and
  0.82 for graupel, against 0.46 to 0.48 for the horizontal wind, 0.43 for temperature and 0.40 for vapour.
  Vertical motion and hydrometeors leave the linear range first.
- **By scale** the floor at 60 minutes is 0.20 for structures larger than 192 km and 0.84 to 0.91 for those
  between 6 and 24 km. Large scales stay linear longest.
- **Cause: moist convection.** With microphysics switched off from the start the floor falls to 0.24 at
  60 minutes and 0.40 at 180, and the exact derivative then scores 0.36 and 0.73. Freezing radiation, or
  switching off the positive-definite moisture limiter and the 6th-order filter's limiter, changes the floor
  by 0.01 or less.

In the quiet case the same floor is 0.15, 0.25 and 0.42 at 30, 60 and 180 minutes, and the exact derivative
scores 0.21, 0.37 and 0.82.

## Short windows with re-linearisation reach 0.15 at 60 minutes

The floor binds a single linear operator. It does not bind a sequence of linearisations, each taken about a
trajectory that already carries part of the change. Two things were combined:

1. **Short sub-windows.** Every 15 minutes the nonlinear forecast is restarted from the current predicted
   perturbed state.
2. **Re-linearisation inside each sub-window.** Four linearisations per sub-window, taken about trajectories
   placed at 1/8, 3/8, 5/8 and 7/8 of the way along the predicted change, and averaged.

Convective case, whole state, error / cosine:

| Scheme | Cost in forecasts | 30 min | 60 min | 120 min | 180 min |
|---|---|---|---|---|---|
| Floor for any single linear model | | 0.27 | 0.47 | 0.67 | 0.73 |
| Derivative about the unperturbed trajectory | 2 | 0.46 / 0.90 | 1.04 / 0.63 | 2.70 / 0.25 | 5.33 / 0.09 |
| 15-minute sub-windows, one linearisation each | 2 | 0.23 / 0.97 | 0.65 / 0.84 | stopped between 60 and 75 min | |
| Four re-linearisations, one 3-hour window | 8 | 0.07 / 1.00 | 0.23 / 0.97 | 0.98 / 0.71 | 2.10 / 0.42 |
| Eight re-linearisations, one 3-hour window | 16 | 0.04 / 1.00 | 0.11 / 0.99 | 0.51 / 0.89 | 1.35 / 0.60 |
| **15-minute sub-windows with four re-linearisations each** | **8** | **0.07 / 1.00** | **0.15 / 0.99** | **0.35 / 0.94** | **0.50 / 0.88** |

With the last scheme at 60 minutes: wind 0.15, temperature 0.17, vapour 0.11, rain 0.27, graupel 0.29,
cloud water 0.43, vertical velocity 0.33. For the storm-scale perturbation inside the convection the same
scheme scores 0.22, 0.31, 0.53 and 0.73 at 30, 60, 120 and 180 minutes; in the quiet case 0.04, 0.05, 0.07
and 0.10.

Neither ingredient works alone: sub-windows with one linearisation each score 0.65 at 60 minutes, and
re-linearisation over one 3-hour window falls apart after an hour. Too few re-linearisations per sub-window
also made the restarted forecast fail: with one or two, point spikes of the derivative were fed back through
the restart and the model stopped between 45 and 150 minutes; with four it did not.

The linearisations here were central differences of the real engine (two forecasts each, step 0.025 of the
perturbation), not a tangent-linear code: they are the ceiling an exact tangent-linear about the same
trajectories can reach. No adjoint of the scheme was run, and the score follows the true perturbation.

## What the released tangent does on the same domains

- **The per-step tangent with the released handlers,** smooth perturbation, moist-energy error against the
  engine's own response: quiet 200 x 200 x 49 domain 0.08, 0.11 and 0.16 at 5, 15 and 30 minutes (cosine
  0.997 to 0.987). Convective 200 x 200 x 49 domain 0.64 at 5 minutes, then 271 and 1.6e5 at 15 and
  30 minutes, at two perturbation sizes a decade apart. Growth that does not shrink with the perturbation is
  the linear model itself.
- **Growth over 75 to 150 steps: traces of ice.** On another real 3 km domain (150 x 150 x 49, 25 May 2024) the exact
  derivative held to 1 % for wind over 75 steps and read 6.1e10 for a change of 408 over 150, the tangent-linear run and the
  adjoint alike. For another measure it had the wrong sign at 75 steps already. It is Thompson's derivative to a trace of ice;
  `woof sensitivity` takes it at a finite amount (docs/adjoint.md, "Long moist windows").
- **Where the growth of the first minutes comes from.** Two point singularities of the exact derivative: the ratio in the
  positive-definite advection limiter and the height of the YSU boundary-layer top. Switching the limiter off
  in the real forecast leaves the floor unchanged to 0.01 (0.47 at 60 minutes with and without it), so the
  real response has no such singularity and bounding these derivatives costs the linear model no accuracy.
- **A floor below the floor: the microphysics entry rule.** Thompson microphysics gives cloud ice that arrives
  with no number a fixed small crystal size, and ice with any number at all the largest-size clamp. Advection
  leaves the ice number as a rounding residue, so a perturbation of any size, one flipped bit included,
  decides in a few cells which side they land on, and the rain frozen there jumps by a fixed amount. On the
  convective case the first-step rain response is the same 1.8e-3 kg/kg (domain norm) for perturbations of
  1e-4, 1e-6 and -1e-6 relative size. The rule is the upstream scheme's own and appears identically in the
  engine's strict mode. Finite differences of the default forecast are therefore noise below a relative size
  of about 1e-3 to 1e-2. An opt-in continuous form removes the first-step jump
  (docs/adjoint-exact-against-held.md).

## What this means for anyone using a gradient over a window

Stated as consequences of the measurements above, nothing more.

1. **Choose the window from the floor, not from the transpose test.** On a convective 3 km domain a single
   linearisation about the unperturbed forecast is good to roughly 15 to 30 minutes for wind, temperature
   and vapour (floor 0.15 to 0.27) and less for vertical velocity and hydrometeors. In the quiet case the
   derivative scored 0.21 at 30 minutes and 0.37 at 60 minutes.
2. **Past about 45 minutes, window length is bought with short sub-windows and re-linearisation, not with a
   better tangent-linear.** The exact derivative is already the wrong target there. The structure that
   measured 0.15 at 60 minutes is: sub-windows of 15 minutes joined by nonlinear restarts, with four
   linearisation trajectories inside each.
3. **Bound the two singular derivatives before running the tangent past 5 to 15 minutes in convection:**
   the positive-definite limiter's ratio and the YSU boundary-layer top. The real response shows no
   singularity there; unbounded, they destroy the linear model. `woof sensitivity --held pbl_top` holds the
   first; the held limiter is refused unless microphysics is held as well, because held alone it leaves a
   tangent in cells the forward empties that Thompson's exact derivative multiplies without bound (on
   `storm192` over 15 minutes `--held pbl_top,limiters` had no finite value in single precision, and the exact
   gradient held to 0.98; docs/adjoint.md, "Held switches"). Holding microphysics as well is no cure: over 60
   steps of `storm32` in double the exact gradient held to 0.98 and one with microphysics held read 0.02
   (21 Dec 2026). After each gradient the command runs the window again
   from the start moved along it, both ways, and prints how far the gradient predicted the forecast's change
   (docs/adjoint.md, "How far it holds").
4. **Hold or smooth the switches whose exact derivative does not predict finite changes:**
   docs/adjoint-exact-against-held.md.
5. **Do not check a gradient with finite differences smaller than the forecast's own noise.** With Thompson
   microphysics that is a relative size of about 1e-3 to 1e-2 in convection.
6. **Expect large scales, wind, temperature and vapour to be the predictable part.** Rain, graupel, cloud
   water and vertical velocity are past any single linear model within 15 to 30 minutes in convection.
   Low-passing the output does not help once the small scales are right: it raised the 60-minute error of the
   sub-window scheme from 0.15 to 0.51 or more.
7. **What the package gives you today.** The regional adjoint has per-kernel tangent-linears only; there is
   no whole-step tangent-linear (docs/adjoint.md).

## What was tried and did not extend the window

Measured on the same cases with the same score:

- A secant at half amplitude: 0.57 at 60 minutes. A noise-averaged secant (48 forecasts): 0.49. Both reach
  the floor and cannot pass it.
- Removing the microphysics response from the linear model: bounded to 3 hours (0.66 at 60 minutes, about
  1.0 at 180) but it predicts no change in cloud, rain or graupel.
- Low-passing the exact derivative to scales above 150 km: 0.61 at 60 minutes.
- A statistical linear model fitted to 40 forecasts: 0.85 at 60 minutes.
- Smoothing individual minimum and maximum switches: no effect.
