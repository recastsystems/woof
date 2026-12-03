# The five code-level tests, and how to run them

This page is shared by woof's adjoint pages (docs/ad.md for the shared tool, docs/adjoint.md for the
regional engine). The five tests judge the code: is the forecast untouched, is the tangent-linear the
derivative, is the adjoint its transpose, does it repeat, and does one whole step agree with the engine. They
do not judge how long a gradient stays useful (docs/adjoint-linear-window.md) or any forecast's skill.

## The tests

| Test | Question | How it is measured | Passes when |
|---|---|---|---|
| **T1** | Is the forecast untouched? | A forecast with the adjoint installed, imported, attached or just run, against the released engine in a separate process that never loads it | 0 bytes differ in every output array |
| **T2** | Is the tangent-linear the derivative? | A Taylor test: finite differences of the kernel's own source built in double precision against the tangent-linear, along directions that cross no branch | The remainder falls with slope 2 (at least 1.8 over two decades above the rounding floor) |
| **T3** | Is the adjoint the transpose? | The dot test: `<TL(dx), w>` against `<dx, AD(w)>`, both sides non-zero | Relative difference at most 1e-12 in double precision and 2e-5 in single |
| **T4** | Does it repeat? | Two adjoint runs; a zero seed; a checkpointed window against the same window with every state stored | 0 bytes differ; exactly zero out; 0 bytes differ |
| **T5** | Does one whole step agree with the engine? | Finite differences of the untouched engine's step against the adjoint's directional derivative, per field, at a ladder of sizes fixed in advance | A Taylor pass, or first-order agreement (within 2 % at three or more consecutive sizes spanning a decade) |

A kernel is called **correct** when T1 to T4 all pass. **Not tested** means a test could not decide; it is
not a fault. T5 has two more outcomes that are not passes and not faults of the derivative:

- **Not judgeable.** The engine's own finite difference moves by more than 5 % between neighbouring sizes:
  a switch flips at every size tried. The commands count the switches that flipped and name them.
- **Scoped out by name.** A direction the documentation says in advance the derivative cannot follow, with
  the reason (a limiter, a held option, a window the adjoint refuses).

A **fail** is a derivative off by a steady fraction: the ratio stays away from 1 by the same amount as the
size shrinks. That is what a missing or wrong term looks like, and switch noise does not produce it. One
case that looks like it and is not: a field the single-precision engine does not move at all (a trace of
graupel adds less than one unit in the last place to the total water the dynamics read) has a finite
difference of exactly zero while the derivative carries the coupling, so the whole measure's ratio is off by
that share. The regional gates list such fields beside the verdict (`fields_not_moved`).

## How the commands name them

The commands print four gates from one definition (`woof.ad.gates`), plus the checkpoint check:

| Printed | Is test | Notes |
|---|---|---|
| G1 | T1 | Per kernel, the derivative kernel's own primal is also compared with the engine's kernel: at most 1e-4 relative. The recorded forward is always the engine's own kernel |
| G2 | T3 | Per kernel, on inputs captured from a real step |
| G3 | T5 for a whole step; T2 where it is run on one kernel in double precision | Outcome printed as Taylor, first-order, not judgeable or fail |
| G4 | T4, first two parts | |
| Checkpoints | T4, third part | The schedule must also use the fewest forward steps for its slot count |

## Run them

Each command writes a receipt (`--json FILE`) that holds every number it printed. For T1 against a released
engine, make a second virtual environment that holds only the released wheel and pass its interpreter as
`--reference-python`.

**The shared tool.** Checks two of woof's own kernels, one nonlinear and one linear:

```
woof adjoint-test --kernels --json ad.json
woof adjoint-test --kernels --strict        # captures its states from a forecast run now
woof adjoint-test --kernels --reach         # one further kernel of each physics family
```

**WOOF-ArWen regional.**

```
woof adjoint-test storm32 --steps 1,6 --reference-python PY --json r.json
woof adjoint-test storm32-radstep --steps 6 --directions white-dyn,smooth-dyn --reference-python PY
woof adjoint-test storm32-diff6off --steps 6 --directions white-dyn,smooth-dyn --reference-python PY
woof adjoint-test storm32-msf --steps 1 --reference-python PY       # the map-factor kernels
woof adjoint-test --wrfinput DIR --spinup 241 --steps 1 --reference-python PY   # a real domain
```

## What each test reads today

| Engine | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|
| Shared tool | Nothing of it loads in a forecast | The four checks of `woof adjoint-test --kernels` (docs/ad.md) | On 3.0.7's header, 24 GB card of compute capability 8.9: `coriolis_curvature` 1.30e-6 single and 5.70e-16 double, `add_diff2` 8.9e-15 double | 0 bytes; zero out; checkpoints equal | Not applicable: the tool has no step of its own |
| WOOF-ArWen regional | 0 bytes over a 1-hour forecast of a real 400 x 400 x 49 domain | The three kernels only a real domain launches: slope 2 or exactly linear. Not run by the command for the other kernels | Per kernel: 89 hold, worst 1.6e-13 on a 32 GB card of compute capability 12.0 and 8.2e-13 on a 24 GB card of compute capability 8.9. No whole-step test: there is no whole-step tangent-linear | 0 bytes; zero out; checkpointed equals stored at 2 and 3 slots on two real 200 x 200 x 49 domains | Real 200 x 200 x 49 domains, columns that never switch, one step: u, v, w, theta and geopotential within 3 % at a perturbation of 0.1 of each field's scale, column mass within 4.2 % (docs/adjoint.md) |

docs/ad.md and docs/adjoint.md give the scope of each row: the card, the case, the versions.

## Reading a result

- **A pass covers the card architecture it ran on.** The same generated derivative file has been right on
  one architecture and wrong on another: before a generator fix, a kernel that reads an in-out word back
  after storing it gave wrong values on a 24 GB card of compute capability 8.9 and right ones on a card of compute capability 12.0. Each offered
  kernel lists its checked architectures. `woof adjoint-test --kernels` prints the installed card's
  architecture and names any kernel without a matching proof. The `--allow-unproven-arch` flag
  runs that kernel's checks on the installed card.
- **Which T5 directions land in "fail" or "not judgeable" can change with the card.** Single-precision
  forecasts flip switches at perturbations as small as 1e-4 of the test direction, and which side a column
  lands on depends on rounding. On the regional built-in case, white noise on every field is "not judgeable"
  on a 32 GB card of compute capability 12.0 and "fail" on a 24 GB card of compute capability 8.9, and the smooth dynamics direction is the other way round.
  T1, T3 and T4 passed on both cards in those runs.
- **T3 with random weights can show cancellation, not error.** Where the two sides are sums of a million
  terms of both signs, their relative difference is inflated by the cancellation.
- **A dot test with both sides zero proves nothing.** The commands require both sides non-zero and report a
  kernel with nothing to compare as such.
- **Passing T1 to T4 does not mean the gradient predicts the forecast.** That is T5 at one step and
  docs/adjoint-linear-window.md beyond it.

## Tests in the source tree

For those who work from source. Card tests need a CUDA card and are skipped without one.

| | Tests |
|---|---|
| CPU | `tests/test_ad_regional_suite.py`, `test_ad_regional_msf.py`, `test_ad_regional_wrfinput_door.py`, `test_ad_reach.py`, `test_ad_generated_pins.py` |
| Card | `tests/test_ad_regional_gpu.py`, `test_ad_regional_msf_gpu.py`, `test_ad_regional_realdomain_gpu.py`, `test_ad_regional_wrfinput_gpu.py` (set `WOOF_AD_WRFINPUT` to a real start folder), `test_ad_store_semantics_gpu.py`, `test_ad_restrict_gpu.py` |

The commands `python tools/ad/regen.py --check` and `python tools/ad/regional/regen.py --check` compare fresh generator output with the committed files. The regional check covers Noah, the surface layer, YSU, Thompson and the large-eddy kernels. [Regional kernel families and generators](adjoint.md#what-is-differentiated-and-how)
