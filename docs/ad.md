# woof.ad: tangent-linear and adjoint kernels

`woof.ad` builds tangent-linear and adjoint versions of CUDA kernels written in one floating type
with standard maths functions, by operator overloading, plus a step tape and a checkpoint schedule
for multi-step windows. It is a library, not by itself the adjoint of any engine. Kernels that cast
active values to another floating type, or use fast intrinsics, warp shuffles or atomics on active
values, are refused. Which of
woof's own kernels it differentiates today, kernel by kernel, is in "Reach" below (experimental,
opt-in).

The forecast doors (`woof run`, `woof go`, `woof render`) never import it. Commands that build
the full command parser, such as `woof check`, import its small command module and nothing else of
it. It is reached through one command and its Python modules.

The regional engine's adjoint built on it is docs/adjoint.md. The tests every woof adjoint is judged by,
and how to read their results, are docs/adjoint-five-tests.md; docs/adjoint-exact-against-held.md and
docs/adjoint-linear-window.md say where an exact derivative stops predicting the forecast.

It runs on woof's default arithmetic only. With `GPUWM_WRF_EXACT=1` set, the command exits 2 with
one line naming the mode, and `DerivativeKernels` and `selftest.run` raise `RefusedKernel`. In
that mode the engine compiles other branches of the forward kernels, the WRF-exact branch of
`coriolis_map.cu` among them. No derivative kernel was generated or checked for those branches.

## Try it

```
woof adjoint-test --kernels               # about 35 s and 1.1 GB of card memory on an otherwise idle 32 GB card of compute capability 12.0
woof adjoint-test --kernels --json ad.json
woof adjoint-test --kernels --strict      # the release-cut size: captures states from a forecast now
```

The self-test checks two of woof's own released kernels:

- `coriolis_map:coriolis_curvature`, WRF's Coriolis and curvature tendencies: a nonlinear stencil;
- `diffusion:add_diff2`, constant-K second-order diffusion: a linear stencil.

By default it uses states shipped with the package (`woof/ad/fixtures/selftest_states.npz`): the
arguments of a real `coriolis_curvature` launch, captured through the launch observer from a woof
forecast of 30 one-minute steps on a 24 x 24 x 40, 12 km domain (rotation and map factors on; WSM6,
YSU, revised MM5 surface layer, Noah, KSAS; no radiation), and the water-vapour field of the same
forecast for the diffusion kernel. No forecast launches `add_diff2` (it is reached from the
diffusion test and verification tools); the self-test sets its K, its spacings and its launch, and
only its input field comes from the forecast. `tools/ad/capture_selftest_states.py` remakes the file.
`--strict` runs that forecast on a 48 x 48 x 40 grid and captures from it instead.

A worked example in Python, on the same states:

```python
from woof.ad import selftest
receipt = selftest.run()                 # the shipped states
print("\n".join(selftest.summary_lines(receipt)))

from woof.ad.kernels import DerivativeKernels, forward_options
cor = DerivativeKernels("coriolis_map", options=forward_options("coriolis_map"))
case = selftest.coriolis_case(selftest.load_states())
outs, grads, info = cor.adjoint(case.kernel, case.grid, case.block, case.values,
                                {"ru_t": case.values["ru_t"] * 0 + 1}, case.scalars)
# grads["u"] is d(sum of ru_t)/du at the captured state
```

## The checks (woof.ad.gates)

One definition, used by every woof package that ships an adjoint.

| Gate | What it compares | Holds when |
|---|---|---|
| G1 | the derivative kernels' primal against the engine's own kernel, built with the engine's compiler options, word for word | max relative difference <= 1e-4 per kernel (whole runs are compared byte for byte by the caller) |
| G2 | <TL(dx), w> against <dx, AD(w)> on captured states, both non-zero | <= 2e-5 relative in float32, <= 1e-12 in float64 |
| G3 | finite differences of the engine's own kernel against the adjoint's directional derivative along one random direction over all active inputs (the self-test's choice; `gates` takes any direction), 15 sizes from 1e-1 to 1e-8, all reported | a Taylor pass (remainder slope >= 1.8 over >= 2 decades above the noise floor) or a first-order pass (central difference within 2 % at >= 3 consecutive sizes spanning a decade, steady to 2 %), recorded as which |
| G4 | two adjoint runs in deterministic scatter mode; a zero seed | 0 bytes differ; exactly zero out |

G3 details. The derivative is taken along the step each float32 input really received after
rounding. A remainder of exactly zero is no information, never slope 2. A remainder falling at slope
near 1 with a steady difference is a fail (a derivative wrong by a steady fraction), even if the
central ratio is within 2 %. Where the central difference varies by more than 5 % in every window
the result is "not judgeable": the forward is not smooth at those sizes, and the switch that jumps
is named. That is never a pass. The noise floor is eight times the output type's rounding added as
a random walk over the weighted outputs; a floor set lower only lets noisy points break slope
windows.

The window check uses a test harness, `state <- state + dt * output` with the other inputs held,
not a model step.

Checkpoints. A window gradient through the checkpoint schedule with fewer slots than steps must
equal the stored-everything gradient byte for byte, with the schedule's forward-step count equal to
the optimum.

## What is differentiated, and how far it holds

- Every operation of a generated kernel is differentiated: nothing is frozen, smoothed or replaced.
  At a branch (`if`, `fmax`, comparisons) the derivative is that of the branch taken at the base
  state, so it holds for perturbations that change no branch. A kernel with switches (regimes,
  levels, table bins) gives a one-sided derivative across them, and G3 will say "not judgeable" at
  sizes that cross one.
- Precision. The float32 derivative kernels compute their primal in float32 with the kernel's own
  functions; the compiler may contract operations differently from the plain kernel, which G1
  measures (measured on 3.0.7's header, on a 24 GB card of compute capability 8.9 with CuPy 14.2.0 and NVRTC 13.5: up to 2.3e-7
  relative for `coriolis_curvature` and up to 7.7e-7 for `add_diff2`, within G1's 1e-4). The adjoint
  weights are kept in the derivative kernel's type. `-DAD_TAPE_FP32` (float32 tape weights in a
  float64 adjoint) is a named reduced-precision option, never the default.
- Released float32 physics kernels are often differentiable only over perturbations far smaller
  than float32 can resolve; the self-test's two kernels are smooth, which is why they were chosen.

## Scatter modes and memory

The adjoint of a stencil adds into the same input word from several threads.

- `deterministic` (default in the self-test): each thread sweeps its own tape, then one thread per
  input array adds the leaf adjoints in ascending thread order. Bit-repeatable; serial per array, so
  a test-size tool.
- `atomic`: atomics as each thread finishes. Fast; not bit-repeatable.
- `direct`: plain `+=`. It races on any stencil: forced on `add_diff2` (float32, the shipped
  24 x 24 x 40 states, 32 GB card of compute capability 12.0) it gave dot-test errors of 0.50 and 0.86 in two runs, with different
  gradient bytes each time. `DerivativeKernels.adjoint` refuses it unless the kernel is declared
  column-local.

Reverse mode keeps one tape per launched thread: `threads x max_nodes x (16 + 4)` bytes in float32,
`x (24 + 8)` in float64. A tape that would pass `max_nodes` raises `TapeOverflow` with the peak, and
no gradient is formed. Large launches must be tiled by the caller.

Each output or in-out word a thread stores also takes one tape slot, counted in `max_nodes`. Through
it the derivative kernels follow the forward's stores: an in-out word read after the thread wrote it
gives the written value (in both directions), and a word stored more than once passes its output
adjoint only to the last value stored. In-out words the kernel does not write keep their value, and
their tangent and their seed pass through unchanged.

## What the generator accepts

`tools/ad/cuda-ad-gen` (Rust, no external crates, built in CI, never shipped) rewrites each kernel's
own active floating type (`float`, `double`, or the type its scalar typedef names) to the overloaded
types and binds pointer arguments to dual or tape views. An output the kernel writes through a macro
is found as an output, and a workspace written through one as a workspace.
It refuses, naming the line: casts of active values to another floating type; `__expf`, `__fdividef`
and the other fast intrinsics, `ilogb` and `nextafter`; warp shuffles and votes; atomics on an
active value (a passive integer flag or counter is accepted); an active `__shared__` array that
threads share across `__syncthreads`; a floating-point pointer cast from an integer (a pointer
table). `fmod`, `remainder`, `sincos`, `ldexp`, `scalbn`, `frexp`, `modf` and the round-to-nearest
intrinsics have derivative rules in the header. The header also deletes the cross-type conversions,
so a cast the lexical check misses fails to compile. In float32, `DerivativeKernels` refuses a
kernel with an active `double` array by name (it would be rounded to float); run it in float64.

`__restrict__`. A derivative view is restrict-qualified only where the forward declared that
parameter restrict (its own promise that no other argument reaches its words), and the views of an
in-out array never are: they name one array twice, the word as it came in and the word as it is
now, and the in-out read goes through either. The first generator made `_ad_vin_` const and
restrict; NVRTC compiled the in-out read as a non-coherent load (`ld.global.nc`), and on a 24 GB card of compute capability 8.9
(sm_89) a word read back after the thread stored to it came back as it was on input, while the same
files were right on sm_120. The generator's golden kernel `inout_rw`
(`a[i] = a[i] * b[i]; a[i] = a[i] + 1`) is that case: every primal word was wrong on the 24 GB card
before, none after (`tests/test_ad_restrict_gpu.py` runs it on the card).

The header (`woof/ad/headers/ad_dual_rev.cuh`) also defines tape layout switches (`AD_TAPE_SOA`,
`AD_TAPE_WARP_STRIDE`, `AD_INLINE_PUSH`, `AD_NOINLINE_PUSH`) and says it builds with nvcc. Only the
default layout, compiled by NVRTC, is tested; the switches and nvcc are not.

Of the 342 kernel modules of 3.0.7 (this release has 354), the generator of that tree (25 Nov 2026),
run with `--all` over the source the engine compiles for each, generated 225 and refused 117, counted
by the first refusal in each module: 103 for casting an active value to double (widening it to
binary64), 2 for casting an active binary64 value to float, 8 for a `__shared__` array shared across
threads, 4 for a warp shuffle on an active value. Of the 225, 146 compiled as float32 tangent-linear
and adjoint with the module's own NVRTC options (NVRTC 13.4, PTX for compute_120) and 79 did not. Compiling is not a check:
a generated kernel is differentiated only as far as its own G1 to G4 show. The self-test's two kernels have them, and so
do the 95 further kernels `woof.ad.reach` offers (see Reach); every other kernel is refused by name
with its reason. The largest groups left are binary64 microphysics and land code that works in
double on purpose, block reductions and warp shuffles (they need a hand-written adjoint or a
block-level tape), and kernels whose first NVRTC error is a construct the overloading does not
follow (a struct holding active pointers, inline assembly, bit-level reinterpretation of an active
value).

Generated kernels live in `woof/ad/kernels/generated/` with `MANIFEST.json`; each names its forward
source, that text's sha256 and its notice. `python tools/ad/regen.py` regenerates them;
`python tools/ad/regen.py --check` fails on any byte that differs, and
`tests/test_ad_generated_pins.py` fails when a forward kernel changes under them.

## Reach: woof's own kernels through one tool (experimental, opt-in)

`woof.ad.reach` lists every kernel of woof's released kernel modules with what one tool,
`tools/ad/cuda-ad-gen`, made of it. Off by default: nothing in a forecast imports it, and the
default forecast is the same byte for byte with it installed, imported or unused.

```
woof adjoint-test --kernels --reach       # one offered kernel of each physics family, on a card
```

```python
from woof.ad import reach
reach.offered()                            # [(module, kernel), ...] whose checks passed
reach.refusal("sfclay", "sfclay_column")   # why a kernel is not offered (None when it is)
dk = reach.load(module, kernel)            # its DerivativeKernels (tangent and adjoint), float32
receipt = reach.check(module, kernel)      # the checks again (synthetic inputs, or yours)
```

A kernel is **offered** when, run in its own process, every check passed on BOTH card
architectures it names: G1 (the float32 tangent-linear kernel's primal against the engine's own
kernel, <= 1e-4 relative), the dot test in float64 (<= 1e-12) and in float32 (<= 2e-5), both sides
non-zero, the same-source double-precision Taylor test (the forward source evaluated in double
through the float64 tangent-linear kernel's primal, 15 sizes, the `woof.ad.gates` rules: a Taylor
or a first-order pass), two adjoint runs giving the same bytes, and a zero direction and a zero
seed giving exactly zero, at two seeds (7 and 13). Every other kernel is **refused**, and
`kernels/reach/REACH.json` says why: the construct and line the generator refused, the first
NVRTC error, the check that failed and on which architecture, or that the inputs reached no active
path (a derivative of exactly zero is no evidence either way). The inputs are synthetic (seeded
uniform values, small integer sizes; `reach.synthetic_inputs`).

Card architectures. The same generated file has been right on one architecture and wrong on
another (above, `__restrict__`), so a check holds for the architectures it ran on. Every offered
kernel in `REACH.json`, and each self-test kernel in `kernels/generated/MANIFEST.json`, names them in
`proven_on` (today `sm_89`, a 24 GB card of compute capability 8.9, and `sm_120`, a 16 GB card of compute capability 12.0). `woof adjoint-test
--kernels` (and `--reach`) prints this card's architecture and runs every kernel; a kernel not
measured on it gets one log line naming the measured architectures, and a pass is then that card's
own proof, not a recorded one (since 3.0.11; `--allow-unproven-arch` is still accepted and changes nothing).

Scope. Each check is of one kernel alone, at one point, on the inputs named. A derivative holds
where the forward does not switch branch; nothing here says how a gradient through many calls of
a whole model behaves. Window length, forecast skill and comparisons with other models are outside
it. The derivative kernels of the other engines' kernels (woof hex, gpuwm-global, woof-nam) belong
to those packages; the same tool reaches them and the record lists them, but woof does not ship them.

What the generator does to reach these kernels (all in the tool and the header; no kernel was
edited). The reach work was merged onto the 3.0.7 header and generator on 25 Nov 2026: where the two
did the same thing differently the 3.0.7 form was kept, and the 96 kernels were regenerated and
checked again on both architectures: 95 passed every check on both and are offered, and
`global_physics_prepare` missed the float32 dot test on both and is refused by name.

- woof's correctly rounded float helpers (`gfk_exp`, `gfk_log`, `gfk_log10`, `gfk_pow`,
  `gfk_tgamma`, `gfk_cbrt`, `gfk_expm1`, `gfk_tanh`, `gfk_exp_fma`, and the `glibc_*f`
  trigonometric ones) are intrinsics with known derivatives: their bodies are neither scanned nor
  rewritten, and after each the generator emits an overload for the active type whose derivative
  is the rule (exp: itself; pow: y x^(y-1) and x^y ln x; tgamma: tgamma times digamma; and so on).
- Each kernel's active type is its own (a kernel written in plain `float` in a unit whose other
  kernels use `real` is differentiated in float); a float32 derivative kernel refuses an active
  `double` array by name.
- Atomics on an integer flag, a counter or a passive array pass untouched; any atomic on an
  active value is refused. A declaration that switches type after a comma (`real dt, unsigned int*
  out`) no longer makes the next type name look active (openbc's counters were refused for it).
- The IEEE-rounded intrinsics (`__fadd_rn` and siblings, and their inline-PTX forms) take active
  values.
- In-out arrays follow the forward's stores: a word read after the thread stored to it gives the
  stored value in both directions, a word stored more than once passes its output adjoint only to
  the last value stored, and a word the kernel does not write keeps its value while its tangent and
  its seed pass through. A reference alias (`float& x = a[i]; x = ...`) writes `a`.
- Workspace and macro-written arrays are classified by their uses.
- New since 3.0.7: `#if`/`#ifdef`/`#else` are
  evaluated where the parser matches parentheses and reads parameter lists; forwarding references,
  chained local pointer aliases, `#undef`, `typedef struct`, `&p[expr]` on an active pointer,
  `volatile` and `static constexpr` are followed; the `*_log10` helpers have their rule; and an
  opt-in `--allow-widening` generator switch differentiates kernels that widen an active value to
  binary64 (`Dual<double>` in the tangent, `RevWide<T>` in the adjoint). The default still refuses
  such casts, and none of the offered kernels was generated with the switch.

Not carried from the reach work, because the 3.0.7 tool does the same job another way or no
offered kernel needs it: atomic accumulations (`accum`) and active twins of passive helpers. Kernels
that needed them stay refused.

`python tools/ad/regen.py` regenerates `kernels/reach/` from `REACH.json` (one pair of files per
module, only its offered kernels; each names its forward module, that text's sha256 and its
notice); `tests/test_ad_reach.py` fails when a forward kernel changes under them, or when an
offered kernel does not name both architectures. `tools/ad/reach_table.py` wrote `REACH.json` from
the reach work's sweep; its refusal reasons are from that sweep's generator, and only the offered
kernels were checked again on the merged one.

## The opt-in physics options (experimental)

`woof adjoint-test --kernels --physics-options` runs the gates on the kernels of
`pbl3d_opt`, `cloud_shadow_3d` and `p3_wet_ice_refl`, and the dot test of the
whole shadow operator, on a storm built by `woof.ad.physics_options`
([Physics options](physics-options.md)). Their generated kernels stand beside the
self-test's in `kernels/generated/`.

## The launch observer

`woof.core.launch_observer` holds one slot, empty by default. The kernel loaders pass each handle
through it: empty, the handle itself comes back (a forecast is unchanged byte for byte).
`woof.ad.observer.attach(callback)` fills it and empties the loaders' handle caches, so kernels
fetched from then on are watched; `Capture` copies a chosen kernel's arguments before and after
chosen launches. Not seen: handles an engine module kept from before the attach, kernels a module
builds with `cupy.RawModule` itself, and CuPy elementwise kernels.

## Other pieces

- `woof.ad.revolve`: the checkpoint schedule with the fewest forward steps for a slot count
  (binomial bound of Griewank 1992 and Griewank and Walther 2000, written from those results).
- `woof.ad.tape.StepTape`: snapshots of named arrays, last in first out, under a byte budget;
  overflow and unknown snapshots raise.
- `woof.ad.compact`: ascending active-column index lists, gather, and the scatter-add adjoint, on
  CuPy built-ins.

## Scope

`woof.ad` builds tangent-linear and adjoint versions of CUDA kernels written in one floating type
with standard maths functions, plus a step tape and a checkpoint schedule. It is a library, not by
itself the adjoint of any engine. It was checked on two of woof's own released kernels, in float32
and float64, on a 32 GB card of compute capability 12.0 (see the release receipts for the numbers): `coriolis_curvature` on the
arguments of real launches captured from a 24 x 24 x 40 and a 48 x 48 x 40 forecast, and `add_diff2`,
which no forecast launches, on those forecasts' water vapour with K and spacings set by the test.
Only woof's default arithmetic is covered; `GPUWM_WRF_EXACT=1` is refused. Kernels that cast
active values to another floating type, or use fast intrinsics, warp shuffles or atomics on active
values, are refused.
`woof.ad.reach` (experimental, off by default) offers the derivative kernels of a further
95 of woof's own kernels, each checked alone at one point on the inputs its record names, and refuses
the rest by name; it says nothing about gradients through many calls of a whole model.
