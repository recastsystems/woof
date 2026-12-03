# The live-tape back end (experimental, off by default)

`--ad-backend livetape` is a second derivative back end beside the recorded-plan route (`plan`, the default, which
every adjoint door has run since 0.5 and which this does not change). It carries the tangent-linear and adjoint of
the boundary layer of the experimental `tempo_edmf` physics suite, the scale-aware TKE moist EDMF (SA-TKE-EDMF), and
checks them on the arguments a real forecast passed.

It never changes a forecast. Nothing imports it unless it is asked for by name, and it sees the forecast through the
engine's launch observer (`woof.core.launch_observer`, gpuwm 3.0.7 or later): with nothing attached that slot is
empty and every kernel launch is the plain one. Nothing in woof or CuPy is patched.

## What it differentiates

| Engine kernel | What it is | Tangent-linear | Adjoint |
|---|---|---|---|
| `satmedmf:satmedmf_exner` | Exner functions of layer and surface pressure the column is bound with | yes | yes |
| `satmedmf:satmedmf_column` | the whole SA-TKE-EDMF column: woof's transcription of CCPP `satmedmfvdifq`, packed inputs (winds, temperature, every tracer including TKE, radiative heating, pressures, geopotentials, the surface-layer terms) to packed outputs (wind, temperature and tracer tendencies, PBL height, diffusivities, surface fluxes) | yes | yes |

Both run in float64, as the engine runs them. The kernels are made by operator overloading from the engine's own
column source: `python -m woof.hex.ad.livetape.generate` replaces each `double` of woof's `satmedmf_column.cuh` with
the dual type (tangent) or the tape type (adjoint) of `woof.ad`'s header and adds the arithmetic vocabulary and the
kernel entries from `woof/hex/ad/livetape/templates/`. Nothing is frozen, smoothed or replaced: at a branch the
derivative is that of the branch taken at the base state, so it holds for perturbations that move no branch. Each
generated file opens with the engine sources it was made from and their sha256; the door refuses to run when the
installed engine's sources differ from those (a derivative of one column applied to another's forward would be wrong
and would still pass its own dot test). The kernels compile through NVRTC on first use; no compiler is needed.

The surface-layer terms the column reads (`fm`, `fh`, `rbsoil`, `stress`, `heat`, `evap`, ...) are the engine's own:
in `tempo_edmf` they come from the revised MM5 surface layer, which publishes the similarity denominators the closure
divides by. They are inputs of the column; their own derivative through the surface layer is not on this back end.

## Try it

```
# 1. a tempo_edmf run's mesh, static and start (the global door writes run/global-plan.json)
for stage in mesh static init; do
  woof hex global --row global-120km --cycle 2026-11-25T12 --hours 1 --work-dir run \
      --forecast-arg=--physics-suite=tempo_edmf --stage $stage
done

# 2. the checks: the forecast is run in this process up to the first boundary-layer launch, its arguments are
#    captured there through the launch observer, and the four checks run on them
woof hex adjoint-test --ad-backend livetape --livetape-plan run/global-plan.json --out lt
```

`--livetape-capture FILE` reuses a capture (`python -m woof.hex.ad.livetape.capture --plan ... --out FILE`);
`--livetape-fields u,t,q0` and `--livetape-max-columns N` narrow the run. The receipt is `lt/livetape-adjoint-test.json`.

## The checks

| Check | What it compares | Holds when |
|---|---|---|
| G1 | the tangent kernel's primal against the engine's own kernel on the captured inputs | 0 words differ |
| G2 | <TL(dx), w> against <dx, AD(w)>, per input field, both sums exact (`math.fsum`) | the difference <= 1e-12 of the summed terms' magnitude (the sum of abs(TL_i w_i)), float64; the plain relative difference is recorded too |
| G3 | finite differences of the engine's own kernel (same source, float64) against the tangent, per input field, each word stepped by N(0,1) times its own value (a zero word stays zero, so no non-negativity clamp is crossed), relative sizes 1e-2 .. 1e-10 | a Taylor pass (remainder slope >= 1.8 over two decades above the rounding floor) or a first-order pass (the difference within 2 % of the tangent at three consecutive sizes, steady to 2 %), recorded as which, as `woof.ad.gates` defines them (one-sided differences here). Columns whose boundary-layer top level moves are counted and left out of the per-output error; a step that would overflow the engine's column workspace (which the engine refuses by name) is dropped and counted |
| G4 | the adjoint twice; a zero weight; a zero tangent | 0 bytes differ; exactly zero; exactly zero |

The adjoint is column-local (each thread reads and writes only its own column), so it needs no scatter and gives the
same bytes every run. A column whose tape would pass its node budget is retried with a larger budget and fails by name
past 2,000,000 nodes, never with a truncated gradient.

## What it does not do

- **No whole model step.** The launch observer sees the physics column kernels, not hex's dynamics kernels (hex's own
  modules) nor the CuPy array code that binds the columns and recovers the rates. This back end ships derivatives for
  the SA-TKE-EDMF kernels only: not for the revised MM5 surface layer, GFS SAS, NSCV, Noah-MP, the GSL drag,
  RTE+RRTMGP or TEMPO 3.2.5 on this route. A tape missing those would return a gradient that is silently wrong, so
  `tangent` and `sensitivity` refuse `--ad-backend livetape` in one line, and the step adjoint stays on the plan back
  end's `hrrrv5` rows.
- **No checkpointed window.** With no whole-step tape there is nothing to checkpoint. (The source this back end comes
  from checkpointed a whole-step tape whose checkpointed gradient differed from the stored one by 1.25e-5 against its
  own 1e-10 bar; that path is not carried.)
- Window length, forecast skill and comparison with any other model are out of its scope.
