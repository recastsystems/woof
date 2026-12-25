# Exact against held

This page is shared by woof's adjoint pages (docs/adjoint.md, docs/ad.md).

An adjoint here is the derivative of the code along the branches the forecast took. At a switch (a level
index, a regime, a limiter, a table bin) that derivative is one-sided, and at some switches it is steep
enough that it predicts the forecast's response only for perturbations far smaller than a single-precision
forecast can resolve. For some of them you can choose:

- **Exact:** differentiate the quantity as the code computes it. It is the true derivative, it passes the
  transpose and Taylor tests, and it may not predict any finite change.
- **Held:** keep the quantity at the forecast's value in the derivative. It is an approximation, it is
  labelled one in every receipt, and it drops a named sensitivity. It never changes the forecast: with any
  option on, the recorded forward is the engine's own, byte for byte (0 bytes against the released wheel at
  1 and 6 steps, docs/adjoint.md).

For each switch this page gives, from measurement, the perturbation size below which the exact form agrees
with finite differences of the forecast, and what holding costs. "Ratio" always means the forecast's central
finite difference divided by the adjoint's directional derivative; 1 is agreement.

## Summary

| What | Option | Default | Size below which exact agrees with the forecast | Cost of holding |
|---|---|---|---|---|
| Cloud-top mixing (YSU's top-down radiative mixing) | none in this release: the affected windows are refused by name | exact | 0.1 of the test direction on one card; none down to 0.03 on another | not offered |
| Cloud fraction in radiation | `--cloud-fraction live\|held` | live | not measured past one step | The sensitivity of radiation to cloud fraction |
| The 6th-order filter's limiter | `--diff6-limiter-width W` | exact (W = 0) | Grid-scale directions over 6 steps: none found. Smooth directions: agree | Smoothing did not help on the case tried |
| Microphysics ice entry (Thompson) | the forecast option `thompson.ice_entry_blend` | off | Default forecast: none; the same jump fires at every size | It changes the forecast |
| Traces of ice (Thompson) | `--trace-ice Q` | exact (Q = 0); `woof sensitivity`: Q = 1e-6 | 1e-8 kg/kg of ice in the cells that amplify | The derivative is that of a change of about Q kg/kg of ice |

Always held, with no exact alternative: the random cloud-overlap draw, integer levels and flags (YSU's
boundary-layer top level, the surface layer's regime, Noah's frozen-soil branch), table bin indices, and the
discrete schedule of which steps call radiation.

## 1. Cloud-top mixing (YSU top-down radiative mixing)

YSU adds mixing driven by radiative cooling at cloud top, through the cube root of a radiative sum. Where
that sum is near zero the derivative is a cusp. In the built-in 32 x 32 x 35 case one column carried 97.9 %
of the norm of the gradient with respect to longwave heating.

**What the package does.** A window in which radiation is called and its heating is then held across later
steps is refused by name, because the geopotential part of its gradient was measured about 4.5 % too large
over 6 steps on `storm32-diff6off`: 0.957, 0.950, 0.957 and 0.950 at sizes 1 to 0.03 on a 24 GB card of compute capability 8.9. With
radiation every step the same part reads 0.991 and 0.997, and with the window starting one step after the
call 1.007, 0.994 and 0.999. About two thirds of the miss goes through this YSU path.

A second run of the same split on a 96 GB card of compute capability 12.0 read 0.955, 0.952, 0.996 and
1.002, and 0.984, 0.972, 1.034 and 1.014 with the one cusp column left out. The two cards agree at sizes 1 and
0.3 and part at 0.1 and 0.03, which is not resolved. Neither run is within 1 % at every size, which is why
the window stays refused. A held form of the cloud-top mixing is not in this release.

## 2. Cloud fraction in radiation

Radiation sees the in-cloud water path, which is the grid-box path divided by cloud fraction, while cloudy
sub-columns are drawn with probability cloud fraction. With the draws held (they are 0 or 1 and always
held), differentiating the division alone gives the exact derivative of the held-draw radiation. In thin
cloud near saturation that derivative can be far from what the forecast does over any finite change.

`--cloud-fraction held` (experimental, off by default; `Regularisation(cloud_fraction="held")`) gives
`rrtmgp.cal_cldfra1` no derivative and differentiates the in-cloud water paths with cloud fraction fixed at
the forecast's. On the built-in case with radiation every step it changes 46,794 bytes of the 6-step
gradient, in the thermodynamic and moisture fields; over one step the finite-difference outcome is the same
with it and without it. It did not extend the window over which a gradient agrees with the engine on that
case. Its transpose is not dot-tested: it acts in two Python seams that have an adjoint and no
tangent-linear.

## 3. The 6th-order filter's limiter

The exact adjoint keeps the pattern of dropped fluxes the limiter made at the base state. That is the
derivative its tangent-linear and its transpose test agree with. For a finite perturbation with grid-scale
content the engine's limiter decides differently, and over several steps that dominates (built-in case,
6 steps):

- Grid-scale directions, default filter: ratios -0.14, 0.06, 0.18. The adjoint predicted a linear term of
  9.3 where the forecast's finite difference was 0.58 at size 0.3 (32 GB card of compute capability 12.0). No size was found at which
  exact agrees; these directions are scoped out of the verdict by name.
- Smooth directions: first-order (1.000, 0.995, 0.982 at the three largest sizes).
- `--diff6-limiter-width W` gives a dropped face a smooth weight instead of zero, in the tangent-linear and
  the adjoint alike. With a width of 2 the same grid-scale ratios moved further from 1 (6.6, -3.0, -8.5). It
  did not help on the case tried.

The positive-definite advection limiter's ratio is a point singularity of the exact derivative and one of the
two causes of the tangent's growth on a convective domain; the forecast itself shows no such singularity
(docs/adjoint-linear-window.md). No held option for it is in the package.

## 4. Microphysics ice entry (Thompson)

This one is different in kind: it is an option of the **forecast**, not of the derivative, and it changes
the forecast (docs/PHYSICS-PARAMETERS.md).

Thompson microphysics gives ice that arrives with mass but no number a fixed small crystal size, and ice
with any number at all the largest-size clamp. Advection leaves the ice number as a rounding residue, so the
crystal count can jump by a large fixed factor between "no number" and "a rounding residue of number".

**When exact agrees: never, for the default forecast.** On a real 200 x 200 x 49 convective domain (the
21 May 2024 Iowa case) the step-1 rain response to a temperature perturbation is the same 1.8e-3 kg/kg
(domain norm) at relative sizes 1e-4, 1e-6 and -1e-6. The default forecast has no derivative at that
branch.

**The option.** `"thompson.ice_entry_blend" = 1.0` in the experiment's `[physics_params]` makes the entry
number continuous in the tracked number. Experimental, off by default, a departure from the upstream scheme;
with it off every kernel source is unchanged. With it on, on the same case, the step-1 rain response scales
with the perturbation (2.0e-4, 1.7e-6 and 3.0e-7 kg/kg at 1e-4, 1e-6 and -1e-6), and over a 6-hour
400 x 400 run domain-mean rain moved from 3.57 to 3.60 mm. Other, smaller rounding-decided thresholds remain
with it on.

**The derivative past the jump.** Where ice is there with its number, the exact derivative exists and is steep: a trace
of ice carries up to 1.8e14 crystals a kilogram, and the tendencies follow the number. In the cells that amplify most over a
150-step window the engine's own differences are 1.000 of the exact derivative for changes of 1e-16 to 1e-8 kg/kg of ice, 0.2
to 0.3 at 1e-7, 0.05 to 0.12 at 1e-6 and 0.02 to 0.08 at 1e-5. `--trace-ice 1e-6` (experimental; what `woof sensitivity`
takes by itself with Thompson) takes the derivative at 1e-6 kg/kg where a cell holds less. It changes the derivative only, never the forecast: docs/adjoint.md, "Long
moist windows".

## How to choose

- For a **sensitivity map** (where does the response depend on the start, and with what sign): exact, and
  read it as a map. Check its largest values against finite differences at a size the forecast can resolve.
- For a gradient over **a window of moist convection** with Thompson: `--trace-ice 1e-6`, which `woof sensitivity` takes by
  itself; in Python, `Regularisation(trace_ice=1e-6)`.
- For a gradient that must **predict finite changes**: keep windows short, choose them between radiation
  calls, and see docs/adjoint-linear-window.md for how far one linearisation reaches.
- Either way the transpose tests pass. They cannot tell you which to use.
