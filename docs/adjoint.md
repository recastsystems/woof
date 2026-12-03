# Tangent-linear models and adjoints

A tangent-linear model propagates a small change in the starting state forward.
An adjoint starts with a quantity at the end of the forecast and computes how
it responds to changes in the starting state. For example, a regional adjoint
can map which initial temperatures affect the final temperature over a box.

The forecast grid and physics suite determine which derivative applies. The
regional commands attach to the WRF-style engine. The MPAS commands live in
woof hex. The regional reference below includes the WRF start-folder
requirements, measured memory use, held switches and large-eddy window tests.

Three pages are shared by the adjoints: docs/adjoint-five-tests.md (the tests, and how to read a result),
docs/adjoint-exact-against-held.md (switches whose exact derivative does not predict finite changes, and the
options that hold them) and docs/adjoint-linear-window.md (how long a linear model holds at 3 km).

## Choose a suite

| Model and suite | Derivative coverage |
|---|---|
| Regional WRF-style | Thompson microphysics, YSU, revised MM5 surface layer, Noah and RTE+RRTMGP, without cumulus or sea ice. The supported dynamics use third-order Runge–Kutta, positive-definite moist advection, 2-D Smagorinsky, specified boundaries and the monotonic sixth-order filter or no filter. |
| Regional large-eddy | Experimental periodic large-eddy cases with Smagorinsky or prognostic TKE and Kessler or Thompson microphysics. Built-in cases include `les-smag-kessler`, `les-tke-kessler`, `les-smag-thompson` and `les-tke-thompson`. |
| MPAS `hrrrv5` | woof hex's plan-based tangent and adjoint cover its named dynamics and physics configurations. Its sensitivity command differentiates an end measure, and its parameter command differentiates selected multipliers. RRTMGP on this route is forward only. |
| MPAS `tempo_edmf` | The experimental live-tape check in woof hex tests SA-TKE-EDMF kernels captured during the forecast. Its result applies to those kernels. |
| MPAS `gfs_v17` | The engine checks the physics slots on recorded columns. The woof hex integration also exposes experimental forecast-window derivatives. See [GFS column and forecast checks](#gfs-v17-column-and-forecast-checks). |

## Which rules are generated?

| Forward operation | Source of the tangent and adjoint |
|---|---|
| Regional Thompson microphysics | Generated from the forecast kernels by forward and reverse operator overloading. |
| Regional YSU, Noah, revised MM5, large-eddy closures, surface fluxes and Kessler | Generated CUDA derivatives. Each generated family records its forward-source digest. |
| Regional dynamical core, acoustics, advection, sixth-order filter, boundaries and 2-D diffusion | Hand-written tangent and transpose rules, checked per kernel. |
| Regional radiation, solar geometry, elementwise operations and Python array updates | Hand-written rules for the kernels and the operations between launches. Tests exercise the individual operations and their composition. |
| GFS physics | Generated bookkeeping, state exchanges and the after-microphysics hand-over follow the bound forwards. The gravity-wave drag and photochemistry kernels have generated tangent and reverse kernels. Source digests check that the forward and its registered derivative still correspond. |
| GFS radiation integration | The longwave and shortwave transport solvers record the forward kernel operations for reverse replay. The surrounding radiation step also differentiates the cloud, gas and surface inputs. |

## Check a regional forecast

The regional checks use the engine GPU extra matching the CUDA driver (`gpu-cu12` or `gpu-cu13`). [Install the engine](../README.md#install)
For a check against the released forward, the command takes the Python executable from a
separate environment containing the reference wheel. The kernel check needs
only the current installation and a GPU with a recorded architecture.

```sh
woof adjoint-test --kernels --json kernels.json
woof adjoint-test storm32 --steps 1 --reference-python reference-env/bin/python --json regional.json
```

The first command checks the differentiation machinery on saved kernel inputs.
The second uses a small artificial domain to check the installation. A
working domain requires a single regional WRF start containing `wrfinput_d01`,
`wrfbdy_d01` and `namelist.input`. This example reads the three files from `start`.

```sh
woof adjoint-test --wrfinput start --spinup 241 --steps 1 --directions smooth-dyn --reference-python reference-env/bin/python --json domain.json
woof sensitivity --wrfinput start --spinup 241 --steps 1 --slots 2 --measure thp:0-9,80-119,80-119 --out sensitivity.npz
```

The measure selects perturbation potential temperature in a layer and a horizontal box.
The index ranges must lie inside the domain. Spin-up steps precede the recorded window.
The output arrays give sensitivities at the start of that window. Checkpoint
slots trade device memory for recomputation during reverse replay.

The report gives a result for each gate. G1 compares the recorded and ordinary forward,
G2 checks the transpose, G3 compares against perturbed forwards, and G4 checks
repeatability and a zero seed. Checkpoints must reconstruct the recorded state.
Switching hydrometeor or limiter branches can spoil a centred-difference test.
The report gives the count of clean columns and the resolved perturbation sizes. A row
labelled *not judgeable* leaves its derivative unverified.

### Regional reference result

The following result was recorded with the regional adjoint and the 3.0.6
reference forward. The installation case is `storm32` (32 × 32 × 35, 3 km, 15 s, binary32 forward and binary64 derivatives). [Regional gate records](adjoint-five-tests.md) · [Results and perturbation directions](#what-the-checks-show)

- **G1, G2, G4 and the checkpoints hold.** On a 32 GB card of compute capability 12.0 and a 24 GB card of compute capability 8.9: the recorded forward differs from
  the engine with nothing attached by 0 bytes in all 18 prognostic fields; 89 kernels' tangent-linear and
  adjoint agree (worst 1.6e-13 on the 32 GB card, 8.2e-13 on the 24 GB card; the rule is 1e-12); two runs give the same
  bytes and a zero seed gives exactly zero.

With exact radiation, a regional window can run between calls, end on a call or call radiation every step. A window that reuses a heating rate from an earlier call within the window is refused by default. The regional command also refuses WRF-exact numerics, sea ice and unsupported physics. A large-eddy run stops on a card architecture the `les` family was not proven on (`PROVEN.json`: sm_89, sm_90 and sm_120). The proof record also names any required CUDA major. [Gate definitions and regional records](adjoint-five-tests.md) · [Switches and derivative options](adjoint-exact-against-held.md) · [Linear windows at 3 km](adjoint-linear-window.md)

For a WRF start, the [regional reference](#regional-reference) gives the
namelist and spin-up settings. The [memory table](#memory-and-time) separates
card and host memory. [Held switches](#held-switches) lists the five optional
approximations. For a periodic 100 m case, the
[large-eddy configuration](#the-large-eddy-configuration-100-m-experimental)
lists the supported closures and fields. The [window table](#window-table)
compares the gradient with perturbed forecasts over one, 20 and 60 steps.

## GFS v17 column and forecast checks

The first command lists the physics pieces registered in the engine, including the mesh-model pieces when woof hex is installed alongside it. The second checks columns from the CCPP reference harness. It requires a pre-step NetCDF pool with CCPP standard field names, level and column dimensions, and the radiation and aerosol tables for the case. [GFS suite and data](gfs-v17.md)

```sh
woof adjoint-test --suite gfs_v17
woof adjoint-test --suite gfs_v17 --columns 00_pool_before_get_prs_fv3.nc --json gfs-columns.json
```

The first command prints coverage and exits 2 because it has no columns to check. With columns, the engine records the forward before each slot, including both passes through the surface loop. It tests the tangent of each active input/output pair against centred differences of the real forward at several perturbation sizes. It names columns where a switch changes branch and tests discrepancies on smooth columns.

For a tangent map `M` and its adjoint `A`, the transpose checks use two different output seeds.

| Form | Identity checked |
|---|---|
| Sum of squares | For input direction `x`, compare `〈Mx, Mx〉` with `〈x, A(Mx)〉`. |
| Independent pair | For a separate output direction `y`, compare `〈Mx, y〉` with `〈x, Ay〉`. This can expose errors that cancel in the first form. |

The column gate reads the expected schedule from the installed step. It checks every registered slot and iteration, accounts for fused followers, compares replayed fields, and requires both transpose records for the composed step. A missing row, non-finite derivative or stale source pin prevents a pass. The gate uses a relative transpose threshold of `1e-12` and a tangent-to-difference tolerance of `1e-6` on resolved smooth pairs. These are acceptance thresholds. The report lists per-slot failures and pieces outside the column check. Radiation, the hand-overs into and out of the GFS state, and dynamics remain outside that pool. Even if every tested slot passes, this configuration returns 5.

| Column command exit | Meaning |
|---:|---|
| 0 | All required gates passed and coverage is complete. |
| 1 | A numerical check or required gate record failed. |
| 2 | The command refused the request or printed coverage only. |
| 5 | The tested gates passed, with missing or ungated pieces named in the report. |

The experimental **woof hex forecast-window integration** adds a tangent forecast, a whole-state adjoint test, a gradient of a selected final measure, and gradients with respect to tendency multipliers. These use the strict GFS physics, the MPAS dynamics and a prepared atmospheric start. Forward-speed mode and the coupled ocean are outside this derivative. A forecast-window verdict belongs to its mesh, fields, objective, directions and step count. The report gives each field its own verdict of *agrees to first order*, *not judgeable* or *fail*. A successful column check alone does not establish a forecast-window derivative. [Forecast sensitivity guide](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/docs/gfs-v17-sensitivity.md)

Two experimental switches change how the GFS v17 step derivative runs. Both are off by default, and neither changes the forecast. `WOOF_GFS_V17_ANALYTICAL_AD=1` replays the recorded forward step through faster binary32 tangent-linear kernels. Its reverse (adjoint) pass does not yet pass the transpose check on a whole 120 km state, so woof hex's sensitivity commands refuse it by name while the switch is on. `WOOF_AD_STABILIZE=1` is for long windows. It holds some moist-physics terms fixed along the forecast, such as the convective mass flux, and damps the moist-physics increments with weights taken from the forecast alone. The damped operator stays linear and its adjoint is its exact transpose, but it is an approximation of the true derivative. A stabilised run records gradient sizes and any non-finite values. A long window is judged by its own checks; none is claimed as proven.

The precipitation hand-over after microphysics was checked on a single GPU using fields from two 720 s steps on the 120 km x1.40962 mesh (40,962 cells, 55 levels, binary32 dynamics and strict binary64 GFS physics). At both steps the matched pairs agreed within the replay’s rounding floor. The independent pair exceeded its floor at each step, so this hand-over remains unverified at that precision. The receipt gives the dot products from `focus-units.jsonl` for engine `af58fd3b2e` and hex `1f3fb8c00`. [Hand-over replay receipt](receipts/gfs-v17-precipitation-transpose.json)

## Regional reference

The regional forward runs in binary32 and the derivatives in binary64 at the
recorded forward inputs. The tables preserve the regional run records from
the 3.0.8 reference. Each section identifies its cases and reference build.
A release-wheel comparison uses a separate interpreter. Historical measurements
from different recorder implementations appear in separate rows.

| Regional measurement | Record in `docs/adjoint.md` (revision recording the result) |
|---|---|
| `storm32` transpose, repeatability and finite differences against gpuwm 3.0.6 | `cbf598df6a`, `9d170ff593`; one-step clean-column check `ec2e854cd6` |
| WRF start-folder memory and per-field comparisons | `846c58a9f2`, `d0f65b8a6f`; graupel response `4ea1d3242c`; host-spilled recording `2b4e0d0447` |
| Smoothed filter and held cloud fraction | `f7c8dc9c59` |
| Held switches, checkpoints and reverse-sweep timings | `58071e47ec`, `b6ef46e2c9`, `52fe200738` |
| Real-domain one-step direction checks | `d5c2fcd583` and `4113e0a49c`, with the filter-flip count |
| Large-eddy fields, kernel checks and window table | `330f50b363`, `82fb6764a6`, `fa820e83e0`; per-family sources and checked CUDA majors in `woof/ad/regional/PROVEN.json` |

### A real domain: `--wrfinput DIR` (experimental, opt-in)

`woof sensitivity` and `woof adjoint-test` take a real domain from a WRF-style real-data start folder, the
folder `woof run --wrfinput DIR` takes (`wrfinput_d01`, `wrfbdy_d01`, `namelist.input`). Without the flag
both commands run the built-in cases exactly as before.

```
woof sensitivity --wrfinput DIR --spinup 241 --steps 6 --slots 2 \
    --measure thp:0-9,80-119,80-119 --out sens.npz
woof adjoint-test --wrfinput DIR --spinup 241 --steps 1 --directions smooth-dyn \
    --reference-python reference-env/bin/python --json r.json
```

- **The folder.** One domain, a cold start (`wrfinput_d01`, not a restart), and the namelist on the suite
  below: `mp_physics = 8`, `bl_pbl_physics = 1`, `sf_sfclay_physics = 1`, `sf_surface_physics = 2`,
  `ra_lw_physics = ra_sw_physics = 4`, `cu_physics = 0`, `km_opt = 4`, `diff_opt = 2`, `diff_6th_opt = 0` or
  `2`, `moist_adv_opt = 1`, specified boundaries, no sea ice. It is read as
  `woof run --wrfinput DIR --rrtmg-variant rte-rrtmgp` reads it, because RTE+RRTMGP is the radiation the
  adjoint differentiates. A folder outside this, a nest or a warm start is refused by name, on the CPU,
  before the card is used (exit 2); sea ice is refused once the state is restored.
- **The window.** `--spinup S` runs S engine steps from the folder's start before the window; nothing is
  recorded over them. With a 15 s step and radiation every 5 minutes, radiation is called every 20 steps
  from the first, so `--spinup 241` (one hour, and one step) puts a 6-step window between two calls, and
  `--spinup 255 --steps 6` gives one that ends on a call. A window in which radiation is called and its
  heating then held across later steps is refused (below).
- **The output.** `woof sensitivity` writes, for J = the mean of the measured field over the box (levels
  k0-k1, rows j0-j1, columns i0-i1, inclusive) after N steps, dJ/dx at the window start for every prognostic
  field (`g_u`, `g_thp`, `g_qv`, ..., `g_tsk`), the start fields (`x_<field>`), and a JSON header with J, the
  case (the folder and its spin-up), the steps, which steps called radiation and the versions. `--slots S`
  runs the checkpoint schedule with S stored model states: less memory, more forward steps, the same bytes.
  `woof adjoint-test` runs every gate on the domain; each finite-difference run restores the folder again in
  its own process.

**Memory for a WRF start.** The two 3 km Lambert cases used 15 s steps,
49 levels and a radiation call every five minutes, with a binary32 forward
and binary64 derivatives. After an hour of spin-up from the 21 May 2024 18 UTC
HRRR analysis, the six-step window ended on a radiation call. With two
checkpoint slots on one 96 GB card of compute capability 12.0, the convective
400 × 400 case peaked at 58.4 GB in the CuPy pool, 66.9 GB total on the card
and 97 GB of host memory. The mostly clear case of the same size used 58.6 GB
in the pool and 96 GB of host memory. These are measured cases, with the
recording and checkpoint settings in the [memory table](#memory-and-time).
The earlier recorder kept the full tape on the card. Its single radiation
step exhausted memory on the mostly clear 400 × 400 case. [3.0.8 memory record](https://github.com/recastsystems/arwen/blob/v3.0.8/docs/adjoint.md#real-map-projected-domains)

**What the gradient is good for.** Over one step on the 200 x 200 x 49 domains, on the columns where no
switch flips, it agrees with finite differences of the released engine within 3 % in u, v, w, theta and
geopotential at a perturbation of 0.1 of each field's scale (column mass within 4.2 %). [Per-field comparisons](#real-map-projected-domains) Unmasked, every field of the convective domain switches in 18 to 9,650
columns and finite differences cannot judge it. A convective-domain gradient describes the first minutes:
docs/adjoint-linear-window.md has the measurements.

**From Python.**

```python
import cupy as cp
from woof.ad import regional
from woof.ad.regional.cases import build_case, real_case

regional.attach()                                  # first, before any model step in this process
state, cfg = build_case(real_case("DIR", spinup=241))   # or build_case("storm32-radstep")
adj = regional.Adjoint(state, cfg)                 # held_radiation="refuse" is the default
# J is the mean final perturbation potential temperature over the whole field.
w = {"thp": cp.full(state.thp.shape, 1.0 / state.thp.size, dtype=cp.float64)}
grads = adj.gradient(steps=6, seeds=w)             # dict field -> dJ/dfield at the start (CuPy, float64)
adj.info["radiation_called"]                       # which window steps called radiation
grads_ck = regional.Adjoint(*build_case(real_case("DIR", spinup=241))).gradient(6, w, slots=3)
```

`woof.ad.regional.door.check_wrfinput(DIR)` runs the command's CPU refusals. `attach()` must come before the
first model step of the process: kernel handles an engine module fetched and kept before it would not be
watched, and their launches would have no derivative. A process that has already loaded kernels is refused.

### Scope

One suite: Thompson microphysics (`mp_physics=8`), YSU (`bl_pbl_physics=1`), the revised MM5 surface layer
(`sf_sfclay_physics=1`), Noah (`sf_surface_physics=2`), RTE+RRTMGP (`ra_lw_physics=ra_sw_physics=4`, or
`ra_physics=4` as the WRF-input door writes it), no cumulus, 2-D Smagorinsky (`km_opt=4`, `diff_opt=2`), the
monotonic 6th-order filter (`diff_6th_opt=2`) or none, specified lateral boundaries, positive-definite moist
advection, third-order Runge-Kutta, no sea ice; on real map-projected domains (Lambert conformal, map factors
other than 1) and on unprojected boxes.

On HRRR-started 3 km Lambert domains of 200 x 200 x 49 and 400 x 400 x 49, a radiation step and a plain step
launch 105 distinct kernels and every one has a derivative, and the forecast with the adjoint not imported is
unchanged byte for byte (1 h of the convective 400 x 400 domain). At 400 x 400 x 49 the three kernels only a
real domain launches were checked, and one plain step repeats to the byte and gives zero for a zero seed;
the per-field comparison with finite differences was run on the 200 x 200 x 49 domains only.

The forward that is recorded is the engine's own single-precision kernels. Every derivative kernel runs in
double precision at the single-precision inputs the engine used. What is held at the forecast's value, and
what each family's derivative is, is in "What is differentiated, and how" below.

### Refused, by name

The commands print the refusal and exit 2; in Python the adjoint raises before the reverse sweep.

| Refused | Why |
|---|---|
| A window in which radiation is called and its heating is then held across later steps | The geopotential part of its gradient was measured a few per cent off in the six-step test under "What the checks show". A window runs when it lies between radiation calls (it may end on one) or when radiation is called every step. `held_radiation="allow"` runs it anyway |
| Any physics option outside the suite above | No derivative |
| A real-data folder with more than one domain, or a warm start | The adjoint records the root domain from the real.exe start only |
| Sea ice | `ice_step` and `ice_precipitation` have no adjoint |
| WRF-exact mode (`GPUWM_WRF_EXACT=1`) | No derivative kernel was generated or checked for those branches |
| Any launched kernel with no handler | The adjoint stops at the launch and names the kernel and the domain feature that brought it in. Nothing runs forward without its derivative |
| A process that already ran a model step before `attach()` | Kernel handles fetched earlier would not be watched |
| Large-eddy Kessler rain water (`qr`) as seed or response | On the measured one-step cases the rain-water directional derivative disagreed with the forward even on clean columns. The default is `rain_water="refuse"`. The Python override `rain_water="allow"` includes it. TKE and Thompson cloud water are allowed by default. |
| Large-eddy configuration on a card architecture the `les` family was not proven on (`PROVEN.json`: sm_89, sm_90 and sm_120) | Its checks have not passed on that architecture; `--allow-unproven-arch` runs it anyway |

Not yet right, and documented: grid-scale perturbations over several steps with the default filter (its
limiter is linearised as it acts at the base state; docs/adjoint-exact-against-held.md); there is no
whole-step tangent-linear, so the transpose test runs per kernel; there is no single-precision derivative.

### Per-kernel results

`woof adjoint-test CASE --json r.json` (or `--wrfinput DIR`) writes each launched kernel's transpose test
(G2: both sides, their relative difference, the constants held) under `kernels` in the receipt, and names a
kernel with nothing to compare. The kernels `woof.ad.reach` offers carry their checks and the card
architectures they ran on in `woof/ad/kernels/reach/REACH.json` (docs/ad.md, "Reach"). The family table below lists the corresponding derivative implementations.

For G3, `--directions white-dyn,smooth-dyn` tests grid-scale noise and a
smooth pattern on the dynamics fields. `white-all` perturbs and measures all
fields. `white-qv`, `white-hyd` and `white-land` perturb vapour, hydrometeors
or land fields and measure dynamics. A single-field direction has the form
`field:<name>[:smooth]`. For example, `field:v` perturbs only v with white
noise, and `field:v:smooth` uses a smooth perturbation instead. `per-field`
and `per-field-smooth` expand those tests across fields. `fields` requests
both sets for the one-step check.

### Built-in cases

| Case | What |
|---|---|
| `storm32` | 32 x 32 x 35 at 3 km, 15 s; WK82 sounding and hodograph, flat ground, a warm bubble, initial cloud, rain, ice, snow and graupel, rotation at 35 N, a land and a water strip; radiation every 5 min. The window starts after 40 engine steps (10 min), so the state is one the model made, with partial cloud. Idealised: no observed data. |
| `storm32-radstep` | `storm32` with radiation every step |
| `storm32-diff6off` | `storm32` with the 6th-order filter off (`diff_6th_opt=0`) |
| `storm64` | 64 x 64 x 35, otherwise `storm32` |
| `storm32-msf` | `storm32` on a map projection (map factors 1.01 to 1.05), so the map-factor acoustic kernels run |

Cases are rows of `woof/ad/regional/cases.py`. A real domain is not a row: `--wrfinput DIR` takes one
(above), and `cases.real_case(DIR, spinup)` names it in Python.

### From PyTorch

`woof.ad.torch` (experimental, opt-in, PyTorch as the `recast-woof[gpu-cu13,regional-torch]` or `recast-woof[gpu-cu12,regional-torch-cu12]` extra) wraps this adjoint as a
`torch.autograd` function: the forward is the engine's steps, the backward this adjoint, the tensors handed
over on the card. See docs/ad-torch.md.

### How it works

- **The forward that is recorded is the engine's own.** Each kernel runs as the engine launches it;
  the recorder reads its arguments before and after through the launch-observer slot
  (`woof.core.launch_observer`), copies the float inputs it will need, and records a closure that
  runs the kernel's adjoint. The engine's Python code that moves numbers between arrays outside
  kernels (copies, sums, map-factor scalings, the Exner power, radiation packing, cloud fraction,
  hydrometeor paths, the flux-to-heating step) is marked at 52 named seams in its own source files
  (`woof.core.ad_seams`); while recording, each seam's handler runs the engine's function and
  records its transpose. The reverse sweep runs the closures last in, first out, into one float64
  gradient buffer per array.
- **Every kernel's outputs are written down** (`recorder.DEFAULT_OUT_INDICES`, and three kernels
  whose outputs follow their arguments). Finding outputs by comparing bytes before and after a
  launch instead would take a pooled buffer that already held the bytes a kernel writes for an
  input, and carry its old cotangent on.
- **Refusals.** A kernel with no adjoint, an option outside the suite (`woof.ad.regional.suite`),
  a case with sea ice (`ice_step`, `ice_precipitation` have no adjoint) and `GPUWM_WRF_EXACT=1` are
  refused by name: the command-line doors print the refusal and exit 2, and in Python WRF-exact mode
  is refused when the recorder attaches, before any model step. Nothing runs forward without its
  derivative: a launched kernel with no handler stops the adjoint and names the kernel and the
  domain feature that brought it in.

#### Held radiation

A window in which radiation is called (a step that launches the RTE+RRTMGP
  kernels) and whose later steps reuse that heating is refused by name before the reverse sweep,
  recorded or checkpointed (`Adjoint(state, cfg, held_radiation="refuse")`, the default). The
  window's `info["radiation_called"]` lists which steps called radiation. `held_radiation="allow"`
  permits the window for diagnosis. The six-step `storm32` check measured a geopotential derivative a few per cent away from the perturbed forward. [Six-step gate results](#what-the-checks-show)

#### Held switches

`Adjoint(state, cfg, <switch>="held")`, and
  `woof sensitivity ... --held SWITCH[,SWITCH]`, hold one part of the scheme at its value along the
  recorded forward. Each is `"exact"` by default; with every switch `"exact"` the recorder, handlers
  and kernel sources are the ones without them. A held switch makes the result the exact adjoint of
  an approximate tangent-linear, not the derivative of the engine: use it where the exact derivative
  is dominated by a switch (a window past the first minutes on a convective domain), and read its
  error against finite differences in the [convective-domain held-switch measurements](#held-switches-on-the-convective-domain).

  - `pbl_top`: the YSU boundary-layer top and what is diagnosed from it (its height, the diffusivity
    profiles, the entrainment and countergradient terms, the convective drag factor). The implicit
    vertical diffusion and the surface fluxes stay exact.
  - `cloud_top_mixing`: the YSU top-down (cloud-top radiative) mixing terms.
  - `limiters`: the positive-definite advection limiter's renormalisation factor
    (`pd_renorm_apply`). The 6th-order filter stays exact.
  - `microphysics`: Thompson. Its change to the model fields over each call is held (its tangent is
    the identity on those fields), and every other output it writes is held at its value. No
    latent-heating or hydrometeor response is in the derivative.
  - `radiation`: RTE+RRTMGP. Every output of a radiation call (heating, fluxes) is held at its
    value. No derivative of radiation is taken, so a window that calls radiation and then holds its
    heating is not refused with this held, and a radiation step needs no recording of the solver.

The YSU and limiter holds are edits made when the kernel is loaded (the generated files on disk are
  unchanged); an edit that no longer finds its place in the source stops by name. The window's
  `info["held"]` says what was held and `info["held_launches"]` counts the held kernel launches.

#### Checkpoints

`slots=S` runs the `woof.ad.revolve` schedule (the fewest forward steps for S
  stored states). `checkpoints="host"` (`--checkpoints host`) keeps the stored states in page-locked
  host memory the card reads directly instead of on the card; the gradient is the same byte for byte. A stored state is a copy of the whole model state: every device buffer once, views
  rebuilt with the original offsets, and the engine's caches keyed by object identity moved to the
  copies. Each step's adjoint is carried to the previous one through every array the state holds,
  so the checkpointed gradient is the recorded window's gradient byte for byte. A stored copy keeps
  each view's owner, so arrays that share one buffer in the engine (the held radiation tendencies
  `ru`, `rv`, `rqv`, `rqc`) share one in the copy too, and are carried across a step the same way
  in a state that has just called radiation and in one restored from a copy.

### What is differentiated, and how

| Family | Kernels | Derivative |
|---|---|---|
| Dycore (`dycore.cu`, `diagnostics.cu`, `coriolis_map.cu`, `tendency_coupling.py`, ...) | 25 | hand-written adjoint and tangent-linear kernels, float64 |
| Acoustic and advection (`acoustic.cu`, `advection.cu`, `pd_advection.cu`, `acoustic_fusion.py`) | 15 | hand-written, float64 |
| 6th-order filter, Smagorinsky, boundaries (`diff6*.cu`, `smag2d.cu`, `lbc_*.cu`) | 15 | hand-written, float64 |
| Map-factor acoustic kernels (`acoustic.cu`: `advance_mu_th_msf`, `advance_w_phi_msf`) | 2 | hand-written adjoint and tangent-linear, float64; sized by the domain's level count |
| Thompson microphysics (`thompson.cu`) | 18 | generated by `tools/ad/regional/gen_thompson.py` from the engine's kernels (forward-mode and reverse-mode operator overloading with the `woof.ad` header), float64 |
| Surface layer, YSU, Noah (`sfclay.cu`, `ysu_480.cu`, `noah.cu`) | 4 (+4 passive) | generated by `cuda-ad-gen` (`tools/ad/regional/gen_pbl.py`), float64 |
| RTE+RRTMGP and solar geometry (`rrtmgp_*.cu`), with the float64 shortwave input entry a real-date call uses | 17 | hand-written, float64 |
| Elementwise kernels (`physics.py`, `moist.py`, `dycore.py`) | 9 | hand-written, float64 |
| Large-eddy closures, vertical mixing, surface fluxes, Kessler (`smag2d.cu`, `kessler.cu`; experimental, opt-in) | 13 (+ `advance_uv`) | generated by `cuda-ad-gen` (`tools/ad/regional/gen_les.py`), float64, colour-pass scatter; "The large-eddy configuration" below |
| Seams (`woof.core.ad_seams`) | 52 | hand-written transposes of the engine's Python formulas |

The generated kernels are committed (`families/*/generated/`), and each carries the sha256 of the
forward source it was generated from. The command `python tools/ad/regional/regen.py --check` regenerates the files and compares their bytes with the committed copies. The surface layer, YSU, Noah and large-eddy families use `cuda-ad-gen` from `tools/ad/cuda-ad-gen`. Thompson uses `tools/ad/regional/gen_thompson.py`. No view of an in-out
array in them is `__restrict__`, the form that read a word back stale on a card of compute capability 8.9
(sm_89) in other generated kernels (`tests/test_ad_regional_generated.py` checks every kernel's
signature). Their gradients agree with those of the files they replace to rounding: on `storm32`,
windows of 1 and 2 steps, two white-noise seeds, every reported field, the largest difference is
3.6e-15 of the field's largest value (relative L2 at most 1.4e-15; 24 GB card of compute capability 8.9).

**Card architectures.** Each family of derivative kernels names the card architectures its card
gates passed on (`woof/ad/regional/PROVEN.json`, written by `tools/ad/regional/record_proven.py`,
with the sha256 of every file of the family and of the AD header as they were proven). On a card
whose architecture a family the adjoint loads was not proven on, `woof adjoint-test CASE`,
`woof sensitivity` and `woof.ad.regional.attach()` stop by name, naming the family and the card;
`--allow-unproven-arch` (`allow_unproven_arch=True`) runs it anyway, and its checks are then that
card's own proof. A family's record may also name, per architecture, the CUDA majors (the NVRTC that
compiles the kernels) its gates passed under; a major not listed is refused the same way.
In this release (`storm32` gates: G1 against the released wheel, G2 per kernel, G4, checkpoints, the
held-radiation refusal and the held switches' card tests, finite differences from the released 3.0.6
wheel of the same CUDA major; 16 GB card of compute capability 12.0 and 24 GB card of compute capability 8.9):

| Family | sm_120 | sm_89 | sm_90 |
|---|---|---|---|
| dycore, acoustic and advection, filter and boundaries, elementwise glue, Thompson, surface layer / YSU / Noah, RTE+RRTMGP radiation | CUDA 12 and 13 | CUDA 12 and 13 | CUDA 13 |

On sm_89 and sm_120 under both majors every one of the 101 kernels of a recorded step holds or has
nothing to compare (89 hold; worst relative 7.3e-14 on sm_120, 2.7e-14 on sm_89 apart from gas optics).
On sm_89 the gas-optics kernel's two sides differ by 1.26e-12 of their size, which is 0.17 roundings of
its summed terms (S = 2.9e12): it holds by the rounding test below, the same words under CUDA 12 and 13.

**The kernel dot test.** A regional kernel's G2 holds when its two inner products agree to 1e-12 of
their size, or to within 4 roundings of the terms they sum (|tl - adj| <= 4 eps S, S the sum of the
terms' absolute values on both sides). The second test is set from measurement: across the 89 kernels of
a recorded `storm32` step, the tangent and adjoint sides differ by at most 0.56 roundings of S on an
24 GB card of compute capability 8.9 (gas optics 0.17), the same words under CUDA 12 and 13, and by at most 0.3 on sm_120 for the
radiation kernels at four seeds, each side repeating bit for bit. The gas-optics sums cancel by a factor
of about 1.7e3, so the relative rule alone refuses it for rounding. A wrong adjoint is many orders past
the bar: the miscompiled CUDA 12 shortwave adjoint below was about 7e12 roundings off. Each kernel's row
in the receipt gives the relative difference, S, the difference in roundings of S and which test held.

**A compiler fault, avoided.** NVRTC 12.9 (the `recast-woof[gpu-cu12]` install) compiled the shortwave
solver's adjoint (`rrtmgp_sw_2stream_pair_bwd_gpt`) for sm_120 with a local frame one 129-double array
short (25,664 bytes where NVRTC 12.9 for sm_89 and NVRTC 13.4 for both give 26,704): its kernel dot test
read 0.76 to 1.6 on `storm32` on a 96 GB card of compute capability 12.0, against 1e-14 under CUDA 13 on the same card, while
its tangent-linear and a host build of the same source agreed to 9e-16. The helper whose two inlined
copies held the arrays (`sw_adding_bwd`) is now a call of its own; replayed on the same capture under
NVRTC 12.9 on a 16 GB card of compute capability 12.0, every adjoint array then agrees with the host build to 2e-10 of its largest
value, and the dot test to 7e-16.

**Precision.** The forward is the engine's float32. Every adjoint and tangent-linear kernel runs in
float64 at the float32 inputs the engine used: it linearises a float64 evaluation of each float32
kernel. In the generated derivative copies (never in the engine) the bit-exact float32 maths
routines carry the derivative of the standard function: the generator pairs atan, the log ratio
and log10 with analytical overloads of its own, and the recipe writes expm1, tanh and the integer
power as the standard functions. The expressions the engine evaluates in binary64 (the f2d
widenings, YSU's non-finite fallback of the velocity-scale product, Noah's energy-balance residual)
are the forward's own differentiation hooks (`AD_WIDE`, `AD_WIDEN`, `AD_NARROW`), so their
derivative is carried.

**Held at the forward's value (zero derivative):**
- the McICA cloud-overlap draw;
- Thompson's table lookups (piecewise constant: the derivative across a bin edge is zero);
- YSU's boundary-layer top level `kpbl`, the surface layer's regime, Noah's frozen-soil branch;
- the cloud-fraction regime switches (fraction under 0.01, relative humidity at or above 1), the
  radius bounds of the radiation optics, ozone outside its table;
- the 6th-order filter's limiter: the adjoint keeps the drop pattern the limiter makes at the base
  state, which is the derivative the tangent-linear and the dot test agree with. For perturbations
  of finite size with grid-scale content the engine's limiter decides differently, and over several
  steps that dominates (below);
- Noah's parameter tables, the hail diagnostics (no prognostic output) and the validation kernels.

Gradients across those switches are one-sided. A finite-difference check cannot confirm them there.

**No whole-step tangent-linear.** Tangent-linear handlers exist per kernel (G2 uses them); the 52
seams have adjoints only, so there is no whole-step tangent-linear and no whole-model dot test in
this release.

**No single-precision derivative.** Every handler runs in float64. On the real domains the
map-factor handlers' float64 evaluation of the float32 kernel differs from the released kernel's
output by up to 3.6e-4 (relative) on `mu_pp` and `mudf`, which are small differences of large
divergences that float32 keeps to 3 or 4 digits, and by at most 8e-6 elsewhere.

### What the checks show

Scope of every number in this section: the `storm32` case (32 x 32 x 35, 3 km, 15 s, the window starting
after 40 engine steps); the engine's float32 forward and the float64 adjoint; gpuwm 3.0.6 from PyPI as the
reference (its installed files checked against the wheel's RECORD: 3,710 files, 0 changed); CuPy 14.2.0;
one 32 GB card of compute capability 12.0 unless a row names another card. Each line was read in the receipt `woof adjoint-test` writes. Finite differences
come from a separate process running the released wheel, which never imports `woof.ad`.

| Check | 1 step | 6 steps |
|---|---|---|
| G1: recorded forward against the released engine with nothing attached | 0 bytes differing (18 fields) | 0 bytes |
| G4: two adjoint runs; a zero seed | 0 bytes; 0 non-zero words | 0 bytes; 0 non-zero words |
| Checkpoints: gradient through the schedule against the whole recording | - | 0 bytes at 3 slots (7 forward steps) and 6 slots (5); the same with radiation every step and with the filter off |
| G2: tangent-linear against adjoint per kernel, on the inputs of a recorded step | 89 kernels hold, worst relative difference 1.6e-13 (float64); 0 fail. 12 have nothing to compare: 7 wrote no output at that launch (checks, hail diagnostics, McICA draw, sea ice), 5 have outputs that do not depend on their float inputs (masks, zeroing) | not run (no whole-step tangent-linear) |

**G3 over several steps**, central difference of the released engine against the adjoint's directional
derivative on the whole domain, at 9 sizes from 1 to 1e-4 (half decades), by the Taylor / first-order /
not-judgeable / fail rule. Ratios are listed from the largest size down. One step is judged on the
columns that do not switch ("One step, switching columns set aside", below).

| Direction (perturbed; measured) | Steps | Outcome | Ratios |
|---|---|---|---|
| smooth, dynamics; dynamics | 6 | first-order | 1.000, 0.995, 0.982, 0.970, 1.106, ... |
| smooth, dynamics, radiation every step | 6 | first-order | 0.986, 0.987, 1.002, 1.019, 1.158, ... |
| smooth, dynamics, filter off (`storm32-diff6off`) | 6 | first-order | 0.999, 0.995, 1.008, 1.031, 0.990, ... |
| white noise, dynamics, filter off | 6 | **fail** | -1.11, 1.095, 1.136, 1.013, 0.686, 7.4, ... |
| white noise, any set, default filter | 6 | scoped out (the limiter, above) | -0.14, 0.06, 0.18, -0.35, ... |

On a 96 GB card of compute capability 12.0 (shared), `woof adjoint-test storm32 --steps 1,6`
with the release-size directions, finite differences from the released 3.0.6 wheel (G1 against it:
0 bytes at 1 and 6 steps; G4 0 bytes and 0 words; checkpoints 0 bytes at 3 and 6 slots; G2 89 kernels
hold, worst 3.6e-14, 0 fail). The 6-step window holds radiation, so its G3 is scoped out by name.

| Direction | Steps | Outcome | Ratios |
|---|---|---|---|
| smooth, dynamics; dynamics | 6 | first-order (scoped out: held radiation) | 0.993, 0.984, 0.989, 0.932, 1.177, ... |

#### One step, switching columns set aside (the release rule)

Over one step the check is judged per direction, and per field (each prognostic field perturbed alone,
white and smooth), on the columns where the engine does not switch branch:

1. Every direction runs on the whole domain at the 9 sizes. A column **switches** in a run when a
   hydrometeor's presence or any integer array of the state (boundary-layer top, surface regime, ...)
   differs between the base run and the perturbed run (`reference.column_switches`, the census the
   real-domain check used). The row's switch counts are the most columns switching at each size.
2. For a size cap (0.1, then 10^-1.5; then 1 and 10^-0.5, only for a direction neither of the first two
   judged and that kept clean perturbed columns), the columns that switched in that direction's runs at
   any size up to the cap, with a 3-column halo, are **set aside**: zeroed in the perturbation and in the
   measure.
3. The runs are repeated on the columns left, with the adjoint of the masked measure. A size is
   **resolved** when no column within 3 columns of a measured column switches, both differences are
   above 10 times the float32 floor of J, and the two one-sided differences agree to 10 % of the
   central one (below the float32 noise floor they part: 0.00 to 0.05 where resolved, 0.2 to 300 below).
   The floor is 8 float32 epsilons of the L2 norm of the measure's terms over the elements either signed
   run moved at that size (an element both runs leave bit for bit equal adds exactly zero to J+ - J-);
   the receipt lists the elements moved per field and size (`moved_elements`). Before 3.0.8 the floor
   counted every element of all 18 fields, which left one-field directions that move few elements (qr,
   nr) not judged while they agreed to 0.4 %.
4. **pass**: within 2 % at three consecutive resolved sizes spanning a decade. **fail**: a steady
   offset (the ratios within 1 % of each other, their mean more than 2 % from 1) at three resolved
   sizes over a decade with nothing switching: a wrong term. **not judged**: fewer than 25 clean
   perturbed columns (or 2 % of the columns), or no three resolved sizes over a decade. Not judged is
   not a pass. The first cap that judges a direction gives its outcome; both caps are in the receipt.
5. **The 6th-order filter's limiter** (`diff_6th_opt=2`: every built-in case but the `-diff6off` rows,
   and the real boxes below): the faces where its limiter decides otherwise than in the base run are
   counted per run (`diff6_limiter` in the switches), and a direction that would fail while the limiter
   flips beside a measured column at every resolved size reads **not judged**, with the counts: a kink
   of the forward at the window start, not a wrong term. A pass keeps its verdict. Until 30 Nov 2026 only
   the large-eddy cases counted these flips; on `storm48calm-real` that let the white v direction fail
   (below).

`storm32`, one step (window starting on a radiation call), 96 GB card of compute capability 12.0, finite differences from the
released 3.0.6 wheel; the same on two cards of two machines, to the digit:

| Direction | Switching columns, sizes 1 to 1e-4 | Cap | Columns set aside / clean, perturbed | Ratios on the clean columns, from the cap down | Outcome |
|---|---|---|---|---|---|
| white noise, all fields | 781, 431, 157, 60, 34, 23, 14, 10, 13 | 10^-1.5 | 745 / 66 | 1.010, 1.002, 0.986 | pass |
| white noise, dynamics | 776, 405, 142, 54, 28, 17, 18, 13, 15 | 10^-1.5 | 586 / 153 | 0.999, 0.998, 1.001, 1.021 | pass |
| smooth, dynamics | 147, 67, 37, 21, 16, 13, 14, 14, 12 | 0.1 | 720 / 304 | 1.001, 0.998, 1.019 | pass |
| u, v, thp, php (white) | 143 / 133 / 710 / 301 at size 1 | 0.1 | 665 / 308 to 977 / 47 | u 0.989, 1.004, 1.006; v 0.997, 1.003, 1.008; thp 1.010, 1.000, 1.006; php 1.000, 1.000, 1.002, 1.014, 0.991, 1.014 | pass |
| qi, qg, ni (white); qg, ni (smooth) | 0 to 3 | 0.1 | 0 / 50 to 85 | 0.996 to 1.019 | pass |
| the other 25 directions | | | | | not judged |

On the whole domain the same step gave `white noise, all fields` 1.151, 1.177, 1.231 at sizes 1 to 0.1
and `smooth, dynamics` 1.015, 1.004, 0.975, 0.956 at sizes 1 to 0.0316 (96 GB card of compute capability 12.0), which the gate
written before the release rule judged `fail`: at those sizes 157 to 781 and 21 to 147 of the 1,024
columns switch. On the columns that never switch the same directions are within 1.4 % and 1.9 %.

How to read the multi-step fails.

- **Six steps, white noise, filter off: a real error.** Take white noise on u, v, w, thp, mup and php,
  measured by random weights on u, v, w and thp at the end (`storm32-diff6off`, 24 GB card of compute capability 8.9): the ratios
  are 1.061, 1.054, 1.031 at sizes 1, 0.3 and 0.1. Split by field, with the same measure and the same
  gradient, the geopotential part (`php`) gives 0.957, 0.950, 0.957, 0.950 at sizes 1 to 0.03: the
  gradient with respect to `php` is about 4.5 % too large, the same fraction at every size, which is
  not finite-difference noise. A second run of the same split, on a 96 GB card of compute capability 12.0, read 0.955, 0.952, 0.996, 1.002: the two cards agree at sizes 1 and 0.3 and
  part at 0.1 and 0.03, and which is right at the small sizes is not resolved. The other parts' misses shrink with the size (the engine's
  nonlinearity) or are too small to judge. The error depends on the radiation call. With radiation every step
  the same part gives 0.991, 0.997; with the window starting one step after the radiation call,
  1.007, 0.994, 0.999; with the call at the window's first step it is about +3 % over 2 steps, +1 to
  2 % over 3 and -4.5 % over 6. So it lies in what a radiation call contributes to later steps that reuse its
  heating. About two thirds of it goes through YSU's derivative with respect to the radiative
  heating it reads for its cloud-top (top-down) mixing; the rest is not traced, and the cause is not
  yet removed. Such windows are therefore refused by name (above). The two alternative windows give the directional ratios above.
- **One step.** Hydrometeor and boundary-layer switches flip even at a perturbation of 1e-4 (10 to 20
  columns of `storm32` at every size), so on the whole domain the engine's own difference of J moves
  where the linear term is near zero. That is why one step is judged on the columns that do not
  switch (above).
- **Default filter, six steps, white noise.** The adjoint predicts a response several times the
  engine's (linear term 9.3 against a finite difference of 0.58 at size 0.3, 32 GB card of compute capability 12.0): this is the
  limiter, above, and it is scoped out by name.

The gates measure windows the adjoint refuses (held radiation) and report their finite-difference
results scoped out by name; G1, G2, G4 and the checkpoints are judged on every window.

Rerun: `woof adjoint-test storm32 --steps 1 --directions white-all,white-dyn,smooth-dyn,white-qv,white-hyd,white-land,fields --reference-python PY --json r.json`,
then `--steps 6`, `storm32-radstep --steps 6` and `storm32-diff6off --steps 6` with `--directions white-dyn,smooth-dyn`,
where PY is the interpreter of a virtual environment holding the released wheel. About 4 minutes and
14 GB of card memory for 1 step with every direction; 22 GB at 6 steps with radiation every step.

### Experimental derivative-only options (all off by default)

Two options change the derivative the adjoint computes. Neither changes the forecast: the engine's own
kernels run every recorded step, byte for byte as with nothing attached, whatever is set. Both are off
unless asked for, and with both off the adjoint is the one described above, byte for byte (checked below).
They are experimental: neither makes a gradient hold over a longer window on the cases tried, and neither is
the derivative of the released engine when it is on.

| Option | Python (`Regularisation(...)`) | Command line | What it changes in the derivative |
|---|---|---|---|
| Smoothed 6th-order limiter | `diff6_limiter_width=W` (0.0, off) | `--diff6-limiter-width W` | The monotonic filter (`diff_6th_opt=2`) drops a face's flux when it runs up the local gradient; the exact derivative gives a dropped face weight 0. With W > 0 a dropped face gets weight exp((df g)/(g² W)) (df the flux, g the gradient across the face): 1 at the switch, falling to 0 far up the gradient; as W grows the derivative tends to that of the unlimited filter. The engine's own limiter decision, taken in single precision as the forward takes it, is unchanged; the tangent-linear and the adjoint use the same weights. |
| Cloud fraction held | `cloud_fraction="held"` ("live", off) | `--cloud-fraction held` | **An approximation: the sensitivity of radiation to cloud fraction is omitted.** `rrtmgp.cal_cldfra1` gets no derivative, and the in-cloud water paths are differentiated with cloud fraction fixed at the forecast's. |

```python
import cupy as cp
from woof.ad import regional
regional.attach()
state, cfg = regional.build_case("storm32")
seed = cp.full(state.thp.shape, 1.0 / state.thp.size, dtype=cp.float64)
reg = regional.Regularisation(diff6_limiter_width=2.0, cloud_fraction="held")
grads = regional.Adjoint(state, cfg, regularisation=reg).gradient(1, {"thp": seed})
```

`woof adjoint-test CASE` with an option on runs every gate with it. G1, G2, G4 and the checkpoint check are
judged as without it; G3 (finite differences of the engine) is printed but not judged, because the derivative
of a smoothed step, or of one with cloud fraction held, is not the engine's.

What was checked, on `storm32` (32 x 32 x 35, 3 km, 15 s; radiation every step for `cloud_fraction="held"`,
`storm32-radstep`), from installed wheels of the experimental build beside the released gpuwm 3.0.6 wheel, CuPy 14.2.0,
NVRTC 13.4, one 96 GB card of compute capability 12.0 (a third of the card):

| Check | `diff6_limiter_width` 2 | `diff6_limiter_width` 50 | `cloud_fraction` held | both |
|---|---|---|---|---|
| G1: recorded forward against the engine with nothing attached, this install and the released wheel, 1 and 6 steps | 0 B | 0 B | 0 B | 0 B |
| Recorded end states against the same run with no option, 1 and 6 steps and 6 through 3 checkpoint slots | 0 B | not run | 0 B | 0 B |
| G2: the three filter kernels' tangent-linear against adjoint with the option on (`diff6`, `diff6_seam_u`, `diff6_seam_v`), float64 | 2e-16, 4e-16, 4e-16 | 2e-16, 2e-16, 3e-16 | 4e-16, 4e-16, 2e-16 | 4e-16, equal, 4e-16 |
| G2: all 89 kernels with a tangent-linear, worst | 1.6e-13 | 1.6e-13 | 2.4e-13 | 2.4e-13 |
| G4: repeat; zero in | 0 B; 0 words | 0 B; 0 words | 0 B; 0 words | 0 B; 0 words |
| Checkpoints, 3 and 6 slots, 6 steps | 0 B | 0 B | 0 B | 0 B |
| Does the option act? 6-step gradient against the exact one | 6,216,852 bytes differ, every field | not compared | 46,794 bytes differ (thermodynamic and moisture fields) | 6,216,800 bytes differ |

The cloud-fraction option acts in two of the Python seams (`rrtmgp.cal_cldfra1`, `rrtmgp.hydrometeor_paths`),
which have an adjoint but no tangent-linear in this package; its transpose is not dot-tested (it removes one
input of a seam's adjoint and changes nothing else). With every option off, the gradients and end states of
1 and 6 steps and of 6 steps through 3 slots equal the branch without the options, byte for byte (108 arrays).

The finite-difference results with an option on (printed, not judged): over one step the white-noise dynamics
direction agrees to first order with either width or with cloud fraction held, as without them; over six steps
the white-noise direction is not judgeable with or without them, and with a width of 2 the ratios move further
from 1 than on the exact path (6.6, -3.0, -8.5 at the three largest sizes, against -0.14, 0.06, 0.18). On this
case neither option extends the window over which a gradient agrees with the engine.

Rerun: `woof adjoint-test storm32 --steps 1,6 --directions white-dyn,smooth-dyn --diff6-limiter-width 2
--reference-python PY`, and `storm32-radstep` with `--cloud-fraction held`.

### Real map-projected domains

Scope of every number in this section: two real 3 km Lambert conformal domains started from the HRRR
analysis of 18Z 21 May 2024 through the WRF-input door, with HRRR forecasts as boundaries and one hour
of the released engine's own spin-up before the window: `storm` (centred 41.3 N 94.5 W, Iowa: deep
convection, 3.5 % of columns with more than 1 g/kg of rain, snow and graupel) and `quiet` (33.5 N
111.5 W, Arizona: mostly clear), each at 400 x 400 x 49 and at 200 x 200 x 49 (`storm200`,
`quiet200`), dt 15 s, radiation every 5 min, map factors 0.985 to 1.005. The suite above, with the
monotonic 6th-order filter. Engine float32 forward, float64 adjoint; one 96 GB card
of compute capability 12.0; CuPy 14.2.0. Reference: the released gpuwm 3.0.6 wheel (every
installed file checked against its RECORD) in its own process, which never imports `woof.ad`.
These domains are not built-in cases; `--wrfinput DIR` (above) takes a folder like theirs.

| Check | Result |
|---|---|
| Forecast untouched: 1 h of `storm` 400 x 400, this wheel against the released one, `woof.ad` not imported | 0 bytes differing in all 18 prognostic fields and every physics field |
| Every kernel a radiation step and a plain step launch has a derivative (all four domains) | 105 distinct kernels, 0 without one: 99 by a handler, 4 recorded as pointer tables, 2 inside a seam that owns their transpose |
| The three kernels only a real domain launches (`advance_mu_th_msf`, `advance_w_phi_msf`, `rrtmgp_prepare_sw_inputs_fp64`), on the engine's own launches: tangent-linear against a float64 build of the same kernel source | every input slope 2 or exactly linear (central agreement within 1e-12; the nonlinear inputs of `advance_w_phi_msf` within 8.4e-10) |
| The same kernels: dot test, tangent-linear against adjoint (float64) | 1.8e-16 to 4.7e-14 |
| Whole step: two adjoint runs; a zero seed (1 step from a radiation step and 6 plain steps on `storm200` and `quiet200`; one plain step of `quiet` 400 x 400) | 0 bytes; 0 non-zero words |
| 6 plain steps, checkpointed (2 and 3 slots) against the whole recording | 0 bytes differing at 2 slots (8 forward steps) and 3 slots (7), on `storm200` and `quiet200`; card memory 31.8 / 41.8 GB (`storm200`) and 28.8 / 39.8 GB (`quiet200`) at 2 / 3 slots |
| 6 steps ending on a radiation call (window step 6 calls it), checkpointed (2 and 3 slots) against the whole recording | 0 bytes differing, on `storm200` and `quiet200`; the window's `info["radiation_called"]` reads the call at step 6 |
| A handler removed | the adjoint stops and names the kernel and why the domain launched it |

**One step against finite differences of the released engine,** per field (ratio of the central
difference to the adjoint's directional derivative at perturbation sizes 0.1 and 10^-1.5 of the
field's scale; smaller sizes reach float32 noise). Directions: "smooth" (filtered over 24 km and two
levels) and "grid" (white noise), zero in the outer 10 columns. A column "switches" when a
hydrometeor's presence or any integer array of the state differs between the base and the perturbed
run; the masked columns are those that switched in any unmasked run, with a 3-column halo
(`storm200` keeps 7,644 of 40,000 columns, `quiet200` 19,420).

| Field | `storm200`, all columns | `storm200` masked, smooth | `storm200` masked, grid | `quiet200` masked, smooth | `quiet200` masked, grid |
|---|---|---|---|---|---|
| u | not judgeable (1,239 / 3,094 columns switch) | 1.001, 1.027 | 0.983, 0.978 | 1.004, 1.020 | 0.993, 1.022 |
| v | not judgeable | 0.988, 0.988 | 1.025, 1.010 | 1.014, 1.022 | 0.981, 0.998 |
| w | not judgeable | 1.013, 1.082 | 0.991, 0.996 | 1.006, 1.010 | 0.990, 1.020 |
| thp | not judgeable | 1.010, 1.005 | 0.948, 0.950 (columns still switch) | 1.000, 0.997 | 1.005, 1.001 |
| mup | not judgeable | float32 noise | 1.02, then noise | 1.002, 0.996 | 1.042, 0.958 |
| php | not judgeable | 0.999, 1.004 | 0.999, 0.966 | 1.001, 0.999 | 0.985, 0.996 |
| qv | not judgeable | 0.996, 1.033 | 1.005, 1.005 | float32 noise | 0.975, 0.974 |
| qg | not judgeable | 1.039 at four sizes, both one-sided: the graupel field's own share 1.0000, 0.9996; every other field unmoved by the float32 engine (below) | 1.022 at four sizes: own share 1.0000, 1.0000; every other field unmoved | no graupel | no graupel |
| ni, nr | not judgeable | 1.000, 0.999; 0.985, 1.020 | 1.000; 1.006, 0.995 | none | none |
| tslb, smois | not judgeable | 0.998 to 1.000; 0.990, 0.991 | 1.002, 1.007; 1.002, 0.999 | float32 noise | float32 noise |
| qc, qr, qi, qs, tsk | not judgeable, or under float32 noise when masked | | | | |

The per-field study used the earlier recorder. Its 400 x 400 x 49 radiation step exceeded the available memory. The later checkpointed radiation-window measurements appear under [Memory and time](#memory-and-time).

- On the columns that never switch, u, v, w, thp and php agree within 3 % at size 0.1 (mup within 4.2 %; thp
  0.948 on `storm200` grid, where columns still switch; at 10^-1.5 w reads 1.082 and php 0.966 on `storm200`),
  and on `quiet200` u, v, w, thp,
  mup and php are first-order in both directions with no column switching.
- **The graupel direction's steady 3.9 % (smooth) and 2.2 % (grid) is the float32 engine, not the
  derivative.** Split by the field it is measured in, the graupel field's own response agrees
  (1.0000 and 0.9996 smooth, 1.0000 and 1.0000 grid), and the finite difference of every other field
  (u, v, w, thp, mup, php, qv, the other hydrometeors, land) is exactly zero at every size up to a
  20 % change of the graupel: on the columns that never switch graupel is a trace, and no cell's
  float32 total water qv + qc + qr + qi + qs + qg (what the dynamics and the physics read) moves by
  one unit in the last place, so the engine's other fields do not move at all. The derivative carries
  that coupling (it is what a double-precision engine would do; the share is -1.4e-11 and +4.9e-11
  against the graupel field's 3.6e-10 and -2.3e-9), and the whole-measure ratio is exactly that
  share. Where a species is large enough to move the total water the same coupling is resolved and
  agrees: for cloud water, 233 cells move and the other fields' share reads 0.987 and 0.998 of the
  derivative (grid). The first launch where tangent and engine part is the physics' total-water
  launch (`gpuwm_phy_prep_mass_*`) of the radiation step, the engine's sum unmoved. Graupel is
  therefore seeded and reported like every other field, and the G3 receipt lists the measured
  fields the float32 engine did not move at any size (`fields_not_moved`), so such a ratio is not
  read as a term again.
- Unmasked, every field of the convective domain switches in 18 to 9,650 columns at the sizes a
  float32 forward resolves, so one-step finite differences cannot judge it there.

**The release gate on two real 48 x 48 x 49 boxes** (`storm48-real`, `storm48calm-real`; not built-in:
`tools/ad/regional/make_real_case.py` makes their WRF-input folders through `woof go --prepare-only`
from the same HRRR files, and `WOOF_AD_REAL_CASES` points `woof adjoint-test` at them). `storm48-real`
is the most convective 48 x 48 window of `storm` with clear columns in it (centre 42.19 N 94.96 W: 60 %
of its columns hold condensate, updrafts to 28 m/s at 19Z); `storm48calm-real` is the calmest window
(39.48 N 92.17 W: thin cloud, |w| under 0.5 m/s). One step from 19Z (a radiation step), 96 GB card of compute capability 12.0,
finite differences from the released 3.0.6 wheel, the one-step rule above:

| Check | `storm48-real` | `storm48calm-real` |
|---|---|---|
| G1 (same wheel, released wheel); G4 | 0 B, 0 B; 0 B, 0 words | 0 B, 0 B; 0 B, 0 words |
| G2 per kernel | 90 hold (worst 3.0e-13), 0 fail | 86 hold (worst 6.6e-14), 0 fail |
| Columns switching at size 1e-4, white noise per field | 10 to 81 of 2,304 | 0 to 10 of 2,304 |
| G3 one step: pass / fail / not judged | 1 / 0 / 36 | 4 / 0 / 33; with the 3.0.8 rule (moved floor, wide caps; 16 GB card of compute capability 12.0): **14 / 0 / 23** (below) |
| Passing directions, ratios on the clean columns | v (white) 0.990, 0.991, 0.995, 0.998 | all fields (white) 1.014, 1.001, 0.996, 1.010; dynamics (white) 1.004, 0.999, 1.000, 1.003; php (white) 1.001, 0.996, 1.008, 1.002; qr (white) 1.001, 0.996, 0.986 |
| Closest to a miss | | u (white): 0.990, 0.989, 0.975, 0.975 at 10^-1.5 to 10^-3 with 1,886 clean columns, and 0.994, 0.995 at 10^-1.5 and 10^-2 at cap 0.1; drifting with the size, not steady: not judged. At quarter-decade sizes, cap 0.1: 0.994, 0.998, 0.995, 1.000 from 10^-1.5 to 10^-2.25, then 0.971, 1.005, 0.999 |

On the convective box most directions are not judged: at every size 20 to 80 columns switch somewhere,
and on the columns left the masked difference is at the float32 floor below size 0.1. No direction on
either box shows a steady wrong fraction.

**Interpreting the 33 of 37 directions marked "not judged" on the earlier `storm48calm-real` run.** The "cause" column is read from the merged run's receipt
(code `2d0d7c838c`, 96 GB card of compute capability 12.0; numbers at cap 0.1 unless a line says otherwise; "x floor" is
|J+ - J-| over the float32 floor of the whole 18-field measure; "parting" is the one-sided
disagreement, resolved at 0.1 or less). Four causes:

- **Zero at the window start (8):** the box holds no ice, snow, graupel or ice number, so the
  perturbation (2 % of the field) is zero everywhere and nothing is measured.
- **A column still switches next to measured columns at the large sizes, float32 noise below (6).**
- **The response is under the float32 resolution of J (15):** fewer than three consecutive sizes
  have both differences above 10 x floor with the one-sided differences agreeing.
- **Resolved at three or more sizes, but drifting (4):** neither within 2 % nor a steady offset.

The engine moved J at every size of every direction that had an increment (J+ differs from J- in all
of them but one size of tslb smooth). Whole-domain ratios include the switching columns and are a
hint, not a check.

The "3.0.8 gate" column is `woof adjoint-test storm48calm-real --steps 1` with the one-step rule as
written above (the floor over the elements the engine moved; caps 1 and 10^-0.5 for a direction the
first two caps leave not judged), revision `263168bd99`, one 16 GB card of compute capability 12.0,
finite differences of the same tree with `woof.ad` never imported, 1,001 s: **14 pass, 0 fail, 23
not judged**; G1 0 B, G4 0 B / 0 words, G2 86 hold (worst 6.6e-14). The four directions judged before
read the same ratios to the digit (all fields 1.014, 1.001, 0.996, 1.010; dynamics 1.004, 0.999,
1.000, 1.003; php 1.001, 0.996, 1.008, 1.002; qr 1.001, 0.996, 0.986, now also 0.990, 0.996, 1.001
down to 0.000316). Ratios are on the clean columns at the cap named, largest size first.

| Direction | Cause before 3.0.8, with the receipt's numbers | 3.0.8 gate | Could a user be misled? |
|---|---|---|---|
| smooth, dynamics | still switching at 0.1 and 0.0316 (3, 1 columns); below, parting 0.30, 0.46 at 240 and 120 x floor; one resolved size (0.001: 1.110) | **pass**, cap 1: 0.998, 1.001, 1.006 at 0.316 to 0.0316 (423 clean columns) | No |
| u (white) | drifting: 0.994, 0.995, 0.971, 0.999, 1.099 from 0.0316 down (1,653 clean columns); the 0.971 at 0.00316 breaks every window | **pass**, cap 1: 0.998, 0.998, 0.996, 0.996 at 0.316 to 0.01 (1,394) | No |
| v (white) | a column still switches at 0.1; below, J at 1 to 11 x floor: none resolved (cap 0.0316: 1.013, 1.073, 1.127, rising as the signal falls) | **pass**, cap 1: 0.981, 0.994, 1.006 at 0.1 to 0.01 (1,446); 0.969, 0.976 at sizes 1 and 0.316 | No; the largest sizes read 3 % low: the filter's limiter, not a term (below) |
| w (white) | drifting: 1.000, 0.983, 0.961, 1.068 at 0.1 to 0.00316 | **pass**, cap 1: 0.997, 0.999, 0.996, 0.985 at 1 to 0.0316 (1,642) | No |
| thp (white) | two resolved sizes, 0.995, 0.985; at 0.01 (132 x floor) parting 0.19 | not judged (the same) | No: 0.995, 0.985 where resolved; passes on `storm32` and `quiet200` |
| mup (white) | two resolved sizes, 1.016, 1.050; at 0.01 (36 x floor) parting 0.13 | not judged (the same) | Watch: mup is judged only on `quiet200` (1.002, 0.996 smooth; 1.042, 0.958 grid) |
| qv (white) | 1.055, 1.082 at 0.1, 0.0316, then 1.26 (parting 0.15) and 1.51; 467 columns switch at size 1 | **pass**, cap 0.316: 1.011, 1.016, 1.017 at 0.316 to 0.0316 (468) | No: the 5 to 8 % read was the cap-0.1 clean set at the float32 floor |
| qc (white) | 0.940, 0.983 at 0.1, 0.0316; 8 x floor at 0.01 | not judged (the same) | Watch: 6 % low at the largest size |
| qi, qs, qg, ni (white and smooth: 8 rows) | zero at the window start: no increment | not judged (no increment) | **Yes for qs**: snow is judged in one step on no calm box (`storm32` judges qi, qg, ni; on `storm200` the qs grid direction did not converge); see `storm48-real` below |
| nr (white) | 14 x floor at 0.1 with parting 0.68; under 8 x floor below (1.035, 0.990, 0.976, 0.974) | **pass**, cap 1: 1.005, 1.019, 0.995, 0.997, 0.993 at 0.1 to 0.001 (196); 0.947, 0.911 at sizes 1, 0.316. The float32 engine moved none of u, v, w, mup, php in one step | No |
| tslb (white and smooth) | under 3.5 (white) and 4.6 (smooth) x floor at every size, the derivative too | not judged (the same) | **Yes**: a one-step soil-temperature sensitivity on a calm box is not checked; `storm200` masked passes (0.998 to 1.007) |
| smois (white) | drifting: 0.965, 0.999, 1.210 at 0.1 to 0.01 | not judged (the same) | No: whole domain 1.000, 0.996 at sizes 1, 0.316; `storm200` 0.990 to 1.002 |
| tsk (white and smooth) | J at 0.04 to 12 x floor, parting 0.17 to 54 at every size | not judged (the same) | **Yes**: skin temperature is judged on no case |
| u (smooth) | still switching at 0.1, 0.0316 (6, 3); 1.020 at 0.01, parting below | not judged (the same) | No: u white passes; whole domain 0.996, 1.000, 0.986 |
| v (smooth) | still switching at 0.1, 0.0316 (3, 1); 1.199, 1.025 at 0.01, 0.00316 | not judged (the same) | Watch: whole domain 0.994, 1.002, 1.018, then 1.145, 1.316 |
| w (smooth) | a column still switches at 0.1; parting 0.10 to 6.8 below | not judged (the same) | No: w white passes; whole domain 1.004, 1.003, 0.999, 1.001, 1.002 at sizes 1 to 0.01 |
| thp (smooth) | drifting: 0.988, 0.960, 0.958 at 0.1 to 0.01 | not judged (the same) | **Yes**: 4 % low at two resolved sizes on 1,197 clean columns (not within 1 % of each other with the 0.988, so not a fail); `storm200` 1.010, 1.005 and `quiet200` 1.000, 0.997 |
| mup (smooth) | 1.143 at 0.1 (72 x floor); under 20 x floor and parting below | not judged (the same) | Watch (mup, above) |
| php (smooth) | a column still switches at 0.1; 1.008, 1.018 at 0.0316, 0.01; parting below | **pass**, cap 1: 1.002, 0.997, 1.008, 1.004 at 1 to 0.0316 (2,127) | No |
| qv (smooth) | 0.993, 1.005 at 0.1, 0.0316; parting 0.12 at 0.01 | **pass**, cap 1: 0.995, 0.992, 0.997 at 0.316 to 0.0316 (628) | No |
| qc (smooth) | under 4 x floor at every size | not judged (the same) | Watch: cloud water's smooth direction is checked on no real box |
| qr (smooth) | 0.988, 0.995 at 0.1, 0.0316; 1.030 at 0.01 under 8 x floor | **pass**, cap 1: 0.987, 0.982, 1.004 at 0.316 to 0.0316 (262) | No |
| nr (smooth) | 0.9994 at 0.1 (10.3 x floor); under the floor below: 0.998, 1.012, 0.991 | **pass**, cap 0.1 (the moved floor, 0.05 of the whole): 0.999, 0.998, 1.012 at 0.1 to 0.01 (413) | No |
| smois (smooth) | 0.966, 1.049 at 0.1, 0.0316; under 7 x floor below | not judged (the same) | No |

**The white v direction on `storm48calm-real` and the filter's limiter (30 Nov 2026).** The 3.0.8 packet
(`ec4a88e6c3`) on the 96 GB card of compute capability 12.0 failed this direction: 0.973, 0.964, 0.971 at sizes 0.316 to 0.0316
on the clean columns at cap 0.316 (1,601 columns), one-sided parting 0.020, 0.018, 0.050, within 1 % of each
other and so "steady". The whole release gate on the same start folders (sha256 as made on 26 Nov) on a 32 GB card of compute capability 12.0 reads the same digits (cap 1, 1,414 columns: 0.943, 0.953, 0.961, 0.972, 1.004 at sizes 1 to 0.01); a run
of only the v and u directions there kept 1,446 columns and read 0.969, 0.976, 0.981, 0.994, 1.006 (a pass),
the 16 GB card of compute capability 12.0 row above. The ratios generally approach 1 as the size falls. The filter-off run isolates the effect of the limiter:

| Check (32 GB card of compute capability 12.0 unless named; 3.0.8 packet) | Result |
|---|---|
| The filter's tangent-linear (`diff6`, `diff6_seam_v`) against the engine's own float32 kernel, central differences on the box's launch at 19Z, points with no flipped face beside them (16 GB card of compute capability 12.0) | v: 1.0000000 (relative L2 1.5e-6, 1,123 points) at 1e-3 of v's spread; the seam kernel 0.998 (120 points); the mass tangent 1.000 on both; u's main kernel 0.9999999 (49 points) |
| Faces whose limiter decides otherwise than at the window start, that launch, a white v step of 1e-3 and 1e-2 of v's spread (16 GB card of compute capability 12.0) | 98,768 and 153,780; with them the kernel's own central difference reads 0.913 and 1.052 of the tangent |
| The gate's white v direction, flips counted | 67,609 faces at size 1 to 1,562 at 1e-4 in each run, beside 1,636 to 1,172 measured columns at every size |
| The same direction with the filter off in the window (`storm48calm-real-diff6off`, same spin-up) | **pass**, cap 1: 0.997, 1.001, 0.999, 1.006, 1.011 at sizes 1 to 0.01, parting 0.001 to 0.009 |
| The release gate with flips counted (`test_regional_gates_real_domain_one_step`, the filter-flip check) | `storm48calm-real`: v (white) at cap 0.316 reads 0.973, 0.964, 0.971 as on the 96 GB card, with flips beside 1,934 to 1,364 measured columns at every size: **not judged**; 13 pass, 0 fail, 24 not judged, PASS. `storm48-real`: 4 pass, 0 fail, 33 not judged, PASS |

A white step's 6th-order flux outweighs the smooth state's at most faces even at small sizes, so the limiter's
decision follows the step's sign there and the central difference takes part of a flux the adjoint, which keeps
the limiter as it acts at the window start, does not. The one-step rule now counts those flips on every case
with the monotonic filter (rule 5 above), so such a run reads "not judged" with the counts, as the large-eddy
cases did. A white direction on a filtered real box is checked through the filter-off window and through the
smooth directions, not through itself. Rerun: `woof adjoint-test storm48calm-real-diff6off --steps 1
--directions field:v,field:u` with `WOOF_AD_REAL_CASES` set; the kernel rows: `python
tools/ad/regional/diff6_kernel_check.py storm48calm-real OUT.json`.

**How long the linearisation holds** (a scope note, not a check of the adjoint): the per-step
tangent-linear with these handlers, seeded with a smooth perturbation and run beside the released
engine, has a moist-energy relative error of 0.08, 0.11 and 0.16 against the engine's own response
at 5, 15 and 30 min on `quiet200` (cosine 0.997 to 0.987). On `storm200` it is 0.64 at 5 min and
grows by orders of magnitude by 15 min, at two perturbation sizes a decade apart: on that convective case the measured linear window lasted only the first minutes.

#### Held switches on the convective domain

The `storm` run (400 x 400 x 49, 26 Nov 2026) used a shared 96 GB card of compute capability 12.0. All five switches were held unless specified. Each finite difference used the released 3.0.6 engine.

| Check | Result |
|---|---|
| Forward with every switch held, recorded (2 steps from t0 + 1) | every prognostic field at the window's end equals the released engine's after the same steps, byte for byte |
| `checkpoints="host"` against `"card"`, all held, 2 steps, 1 slot | 0 bytes differing; 23.8 s against 12.9 s (the stored state is read over the bus) |
| G2, the held kernels' adjoint against their held tangent-linear, float64, one real step | `pd_renorm_apply` 22459.824488460890 / 22459.824488460887 (1.6e-16); `ysu_column` -1168.569302874817 / -1168.569302874823 (5.4e-15) |
| One step (t0 + 1), finite differences / adjoint, smooth directions, columns that switch masked (113,709 of 160,000 masked; 63 to 383 columns still switch at the two larger sizes), sizes 0.1 and 10^-1.5 | held: u 1.020, 1.020; v 0.979, 0.970; w 1.001, 0.998; php 0.963, 0.959; mup 0.995, 0.810. Exact, same run: u 1.002, 1.002; v 0.989, 0.980; w 0.990, 0.987; php 0.992, 0.988; mup 1.054, 0.859. Below that size both sit under the float32 floor of the released engine; the hydrometeor and land fields switch in every row and are not judged |
| One step of the adjoint, card memory (CuPy pool, fresh) and seconds | held 50.5 GB, 238 s with first compiles; exact 74.5 GB, 87 s |
| A 19-step window (4.75 min) from t0 + 1, a smooth full-size increment (wind 1.5 m/s, temperature 0.6 K, vapour 8 %), a smooth interior measure on u, v, thp, qv: central differences of the engine / the adjoint's directional derivative | held: 0.922 at the increment's size, 0.901 at a tenth of it; 125 s with 4 host slots, 80.1 GB (CuPy pool) |
| The same over 59 steps (14.75 min, two radiation calls) and 119 steps (29.75 min, five) | held: 0.807, 0.787 (385 s, 6 host slots, 74.7 GB); 0.746, 0.742 (805 s, 8 host slots, 74.8 GB) |

The one-step table measures all five holds together. The discrepancy depends on the field, perturbation size and window.
At 400 x 400 x 49 one held step needs about 50 GB of card memory, so this case does not fit a 24 or
32 GB card; with host checkpoints the card memory stays about 75 GB from 19 to 119 steps. The
exact switches over such windows are not in this table (one exact step needs 74.5 GB). Before
`1c1ed1d8d2` every restore of the checkpoint schedule kept one more copy of the state on the card,
4.4 GB each at this size. That ended a 29-step window with 4 slots at 95 GB. Each restore now
collects the state it replaces: over the same window the card memory in use stays at 31.9 GB
through ten restores (27.4 to 67.4 GB before), and the gradient is unchanged.

**Reverse sweep speed** (27 Nov 2026, 3.0.8, comparison recorded at `52fe200738`; the built-in storm case at 128 x 128 x 49, 3 km, 15 s,
map factors to 1.04, one step after a 10-step spin-up; 16 GB card of compute capability 12.0, NVRTC 13.4; the same
card and case with the tree before and after; seconds per window step, warm, CuPy pool):

| Setting | Before | After | Gradient against before |
|---|---|---|---|
| All five held, host checkpoints, 4 steps, 16 slots | 1.59 s, 8.6 GB | 0.43 s, 4.4 GB | 3.6e-14 relative (worst field php); 0 bytes on repeat; zero seed gives 0 words |
| All five held, radiation every step, 4 steps, 2 slots (restores and replays cross radiation calls) | 1.60 s, 9.4 GB | 0.57 s, 5.3 GB | 3.5e-14 |
| Exact switches, card checkpoints, 2 steps, 2 slots | 3.49 s, 8.8 GB | 2.93 s, 8.5 GB | 1.9e-14 |
| A sparse measure (a low-level thp box: most cotangents start at zero) | | | 6.8e-13 relative, 8.6e-17 absolute (held); 1.9e-13, 2.2e-16 (exact) |

The same table under CUDA 12 (NVRTC 12.9, the same card): 1.43 to 0.41 s, 1.57 to 0.55 s and 3.41
to 2.91 s a window step, gradients 3.6e-14, 3.6e-14 and 1.9e-14 relative against before. On a 24 GB card of compute capability 8.9 (a card shared with other work, so its times move more) the first row reads 1.85 to
0.81 s under NVRTC 13.4 and 1.47 to 0.49 s under 12.9, the second 2.54 to 0.59 s (13.4) and the third
3.03 to 2.55 s (13.4) and 3.05 to 2.64 s (12.9), gradients within 3.6e-14 (held) and 1.9e-14 (exact)
of before under both majors.

The forward is untouched: the tree before and the tree after give the same bytes in all 18 fields
after each of 5 steps, on this case and on `storm32`, without `woof.ad` imported (the 16 GB card of compute capability 12.0
and the 24 GB card of compute capability 8.9, each under CUDA 12 and 13). Stored, card-checkpointed and host-checkpointed gradients are 0 bytes apart (all held,
4 steps, 2 slots). With `pbl_top` and `cloud_top_mixing` both held, `ysu_column`'s reverse is an
analytical float64 kernel (six transposed tridiagonal solves, no tape); its G2 on this case with
radiation every step is -121.80847095482126 / -121.80847095482117, and 61 of the step's 74 kernels
hold with none failing (the rest launch nothing to test).

#### Memory and time

The earlier recorder kept inputs and temporaries on the card. On the 96 GB card of compute capability 12.0, its pool and elapsed times were:

| What | Domain | Adjoint seconds (record + reverse) | Card memory |
|---|---|---|---|
| one plain step | `quiet` 400 x 400 x 49 | 32.7 s | 74.4 GB (CuPy pool) |
| one radiation step | `quiet` 400 x 400 x 49 | does not fit | out of memory at 99.0 GB, in the shortwave solver's recording |
| one radiation step with finite-difference directions | `storm200` | 289 s for the first gradient including compilation, then 15 to 19 s | 66 to 72 GB |
| 6 plain steps, stored | `storm200` / `quiet200` | 71.6 s / 47.0 s | 58.3 / 51.3 GB |
| 6 plain steps, 2 / 3 slots | `storm200` / `quiet200` | | 31.8 / 41.8 GB and 28.8 / 39.8 GB |
| 6 steps ending on a radiation call, stored | `storm200` / `quiet200` | | 90.5 / 84.6 GB |

The recorder with spill and sweeping. What the recording holds on the card, and what goes elsewhere (each changes
no byte of the gradient; the switch named restores the earlier path, for comparison):

- Each launch's recorded inputs go to host memory once no later launch can share them (a newer
  copy of the same buffer was taken, or the card's 2 GB budget for shareable copies is full;
  `WOOF_AD_REGIONAL_TAPE_CARD_GB`), and come back one launch at a time in the reverse sweep
  (`WOOF_AD_REGIONAL_SPILL=0`). Outputs whose old bytes no handler reads are not copied.
- Recorded launches refer to buffers by id; a temporary the engine has let go of is dropped from
  the recorder's table, so the card reuses it, and a temporary's gradient is released once it has
  been taken or holds only +0.0 (`WOOF_AD_REGIONAL_SWEEP=0`).
- Checkpoint slots live in page-locked host memory the card reads in place
  (`WOOF_AD_REGIONAL_SLOTS_ON_HOST=0`).
- `WOOF_AD_REGIONAL_TAPE_CHUNK_GB` sets the boundary layer's chunk tape (4.3 GB by default) for a
  smaller card. `WOOF_AD_REGIONAL_RTE_LAYERS_EXACT=1` sizes the RTE adjoint's per-thread arrays by
  the launch's layers (less local memory), but that build changes the last digits, so it is an
  option and not the default.

The comparison recorded at `2b4e0d0447` used 96 GB cards of compute capability 12.0. Shared-card times describe only those runs; "pool" is CuPy's pool at its peak. The window is 6 steps from t0 + 15
steps, ending on a radiation call, at 2 slots:

| Domain | Before (the tape that kept every copy and temporary on the card) | With spill and sweeping |
|---|---|---|
| `storm200` | pool 68.7 GB, 373.6 s | pool 21.3 GB, 112.6 s, 0 bytes differing |
| `quiet200` | pool 62.3 GB, 540.5 s | pool 20.6 GB, 166.3 s, 0 bytes differing |
| `quiet` 400 x 400 x 49 | a radiation step alone: out of memory at 99.0 GB | pool 58.6 GB, 387.4 s; 96 GB of host memory |
| `storm` 400 x 400 x 49 | the same | whole card: pool 58.4 GB, 66.9 GB of the card in use at the peak, 326.4 s; 97 GB of host memory |

The forward of the 400 x 400 domain takes 0.10 s a step on that card. Host memory holds the
recorded inputs of the step being reversed (about 65 GB for a 400 x 400 radiation step) and the
slots (4.4 GB each at 400 x 400).

### The large-eddy configuration (100 m, experimental)

The regional adjoint also covers woof's 100 m large-eddy configuration, opt-in and labelled
experimental, through the same recorder, handler table, gates and doors. A configuration with
`km_opt=2` (the 1.5-order TKE closure) or `km_opt=3` (3-D Smagorinsky) is judged against its own
suite (`woof.ad.regional.les.LES_SUITE`) instead of the regional one: Kessler (`mp_physics=1`) or
Thompson (`mp_physics=8`), `diff_opt=2`, no boundary-layer, surface-layer, land, radiation or
cumulus scheme, constant surface fluxes (`isfflx=0`: `tke_heat_flux`, `tke_drag_coefficient`), the
monotonic 6th-order filter or none, periodic lateral boundaries, positive-definite moist advection,
third-order Runge-Kutta. Anything else is refused by name, `diff_opt=1` among it (no whole step
through its kernels has been checked). **With Kessler, rain water is refused by name as seed and response** (`Adjoint(rain_water="refuse")`, the default;
`woof sensitivity les-*-kessler --measure qr...` stops before the case is built; the rest of the Kessler
configuration runs): over one step its rain-water gradient reads a steady 2 to 5 % off finite differences of the
engine on columns where nothing switches and the 6th-order filter's limiter does not flip (sm_120, CUDA 13:
`les48-tke-kessler` +5.0 %, `les48-tke-kessler-diff6off` -2.2 %, `les48-smag-kessler-diff6off` -3.6 %; CUDA 12:
`les48-tke-kessler-diff6off` -2.2 %), while every large-eddy kernel, `kessler_column` among them, is right by itself
and the measured one-step Thompson rows pass. A perturbation written into the state's own rain buffer gives the gate's J to the bit,
so the finite differences see the step the adjoint records. The term is not traced. Over a window of more than one
step rain water reaches the other fields through its weight in the buoyancy, so their gradients with Kessler carry
part of that error. `rain_water="allow"` reports it, and the gates measure it (the one-step gate names the row refused
by name). Thompson's rain water is not refused. The TKE carrier (`tke`) and cloud water (`qc`) are seeds and responses
like any other field (`Adjoint(tke="allow", cloud_water="allow")`, the defaults; `"refuse"` leaves either out). Two
kinks of the forward decide how far a finite-difference check of them reaches, and neither is a missing derivative:

- **The TKE closure's `sqrt(tke)`.** Where TKE sits at or near zero (tens of thousands of upper-level cells after a
  few minutes) its derivative is unbounded, so the gradient with respect to `tke` there is very large: the exact
  derivative of the forward, not a smooth sensitivity. A perturbation added in TKE units crosses zero in those cells at
  every size (30,776 to 213,601 cells on `les-tke-kessler` from size 1e-3 to 1) and finite differences see none of it;
  a perturbation in proportion to TKE (`0.02 tke r`) never crosses zero.
- **The monotonic 6th-order filter's limiter** (`diff_6th_opt=2`): a face whose flux would run up the gradient is
  shut. Faces where the field is flat (TKE plateaus, cloud edges) sit exactly on that switch, so grid-scale noise
  opens or shuts them at any size: on `les-tke-kessler` about 440,000 to 600,000 of the TKE row's faces at every size
  from 1e-3 to 1, on `les-smag-thompson` 1,650 of the cloud-water row's faces at size 1 and 50 at 1e-3. The adjoint
  takes the filter as it acts at the window start.

  With those faces' stencils set aside, or the filter off, one step agrees with finite differences of the released
  engine (central difference / <gradient, dx>, sizes 1, 0.32, 0.1, 0.03, 0.01): cloud water on `les-smag-thompson`,
  0 faces switching, 0.991, 1.015, 1.000, 0.998, 1.004 (filter off: 1.000, 0.999, 0.999, 1.001, 1.008); TKE on
  `les-tke-kessler`, 400 to 513 faces still switching, 0.980, 0.978, 0.981, 0.981, 0.981 (that 2 % is the limiter too: on another direction the 939 faces still flipping all sit at a limiter product
  under 5e-13 in size, and 874 of them open for one sign of the step and shut for the other, so the central difference
  takes half their flux; each face's own central difference over its linear flux reads 0.5001 at size 1. With every
  face's decision pinned to the unperturbed run's, the same direction reads 0.997, 0.995, 1.000, 1.000, 0.999; as the
  engine runs it, 0.976, 0.974, 0.979, 0.979, 0.979, which is the mean of those faces forced shut and forced open to
  within 0.001); with the filter off, TKE on
  `les-tke-thompson` 1.010, 1.010, 0.995, 0.985 and a TKE-unit perturbation on the turbulent cells (TKE above 0.2) of
  `les-tke-kessler` 1.000, 0.998, 1.019. The gates perturb TKE in proportion to it and count the limiter's flips
  (`diff6_limiter` in each size's switches); a direction that fails with flips at every size is reported not-judgeable.
  The one-step rule does the same on the columns it measures: a direction that fails there while the limiter flips
  beside a measured column at every resolved size is reported not judged, with the counts. On `les48-smag-kessler` the
  thp direction reads a steady -5.5 % with 1,960 such columns at every size, and with the filter off in the same window
  it passes (1.000, 1.000, 1.011, 1.003 at sizes 0.1 to 0.00316). Setting those columns aside instead leaves none: the
  flat faces are in every column. The `les48-*-diff6off` rows (the filter off, spin-up included) give the gates a
  one-step window free of the kink.

  They also weight the `thp`, `php` and `mup` responses by the spread of the field as the step holds it (base state
  plus perturbation): the step adds `thp` back onto `thb` (about 300 K) in float32, so one rounding of the total is a
  full 3e-5 K step in `thp`, and weighted by `thp`'s own spread (0.083 K) it set the finite-difference floor. Over the
  whole field of `les-tke-kessler`, with every limiter decision pinned, the TKE direction read 1.012, 0.946, 1.069 at
  sizes 1, 0.32, 0.1 with the old weights and reads 1.004, 0.995, 1.004 with these (TKE as the only response: 0.99985
  to 0.99995).

**Card architectures.** The same generated source has been right on one card architecture and wrong on another, so
`woof/ad/regional/PROVEN.json` records the architectures, and per architecture the CUDA majors, the `les` family's
checks passed on, with the sha256 of each of its kernel files. It is proven on its own (`proven.SEPARATELY_PROVEN`),
so the regional suite's `attach()` does not need it; an LES configuration does, and is refused by name, by
`Adjoint(...)`, `woof adjoint-test les-*` and `woof sensitivity les-*`, before the case is built, on an
architecture the record does not list or under a CUDA major it does not list for that architecture
(`woof.ad.kernels.UnprovenArchitecture`). The record's `checks` names what ran. It may also leave one kernel out on
one architecture (`kernels_not_proven`); a configuration that launches that kernel is then refused by name there,
and the others run (`les.kernels_for`: `wrf_tke_km` and `wrf_tke_rhs` with `km_opt=2`, `wrf_smag3d_km` with
`km_opt=3`). The derivative modules compile without multiply-add contraction (`--fmad=false` with the
`GPUWM_AD_NO_CONTRACTION` marker, kept in fast mode by `woof.numerics`). Contracted, `wrf_tke_km`'s tangent-linear
and adjoint were 28 to 55 float64 roundings of the summed terms apart on a 24 GB card of compute capability 8.9 under CUDA 12.9 and 13.4
alike; the model top's log-pressure extrapolation amplifies the rounding. Without contraction they are 0.9 to 1.4
roundings apart there, and on sm_120 at most 1.1. Today the record lists sm_89 and sm_120, each under CUDA 12 and 13,
and sm_90 under CUDA 13 (no kernel is left out); on any other card the configuration is refused. `--allow-unproven-arch` (or
`allow_unproven_arch=True`) runs it anyway: its checks on that card are then that card's own proof, not a recorded one.

**With the other options.** The stabilisers, the held switches (`pbl_top` ... `radiation`; most act on schemes this
configuration does not run, `microphysics="held"` acts on Thompson) and `Regularisation` compose: the handler table a
window records with is the recorder's, the held switches' handlers over it, and the kernel stabilisers wrapping that.
`checkpoints="host"` works as on the regional suite. With every option off nothing changes: the regional suite's
gradients are the same bytes as without the large-eddy family.

    woof adjoint-test les-smag-kessler --steps 1 --directions per-field
    woof sensitivity les-tke-kessler --steps 20 --measure w:10-30,50-78,50-78 --slots 4

**What is differentiated.** Family `les` (`families/les/`): the twelve `smag2d.cu` kernels of the
two closures, their vertical mixing and their constant surface fluxes (`wrf_calc_n2`,
`wrf_smag3d_km`, `wrf_tke_km`, `wrf_tke_rhs`, `wrf_smag_vd_u`, `_v`, `_w`, `_s`,
`wrf_smag_surface_u_cd0`, `_v_cd0`, `_heat_const`, `_scalars`) and Kessler (`kessler_column`) are
generated by `cuda-ad-gen` from the engine's own sources (`tools/ad/regional/gen_les.py`; no view of
an in-out array is `__restrict__`) and compiled in float64 over the float32 forward. Their adjoints
add into the gradients with plain `+=` in colour passes: the threads of one pass are farther apart
than the kernel's stencil, so no two of them write the same word, there is no floating-point atomic,
and the gradient repeats to the byte. `advance_uv` uses a two-stage race-free gather-transpose adjoint
(`families/les/fast_ad.cu`, zero floating-point atomics; refuses non-zero `spec_zone` and `GPUWM_WRF_EXACT` by name), `kessler_column` runs in 2,048-column passes (640 MB tape instead of 5.0 GB at 128 x 128 x 50, byte-identical to one pass), `wrf_tke_rhs` computes the 2-D `mut`
cotangent via one tangent-linear launch plus deterministic column summation while colouring its 3-D
stencil across all levels at stride `(5, 4, 4)` (80 passes instead of 3,200), the vertical-mixing
kernels use minimal stencil strides (`(5, 1, 1)` for `wrf_smag_vd_s`, `(5, 1, 3)` / `(5, 3, 1)` for
`vd_u` / `vd_v`, `(5, 4, 4)` for `wrf_smag3d_km`). The grid constants and the base state (map factors, the vertical
coordinate and its weights, the base-state geopotential and potential temperature) carry no
tangent. Six more named seams (52 in all) carry the TKE carrier's update and bound
(`moist.advance_tke_stage`, `moist.bound_tke`), the closure's self-diffusion sums
(`tke_budget.term`), Kessler's preparation and finish (`microphysics.launch_kessler`,
`microphysics._apply_kessler`) and the periodic alias faces (`dycore.close_periodic_alias`). The TKE bound (`[0, tke_upper_bound]`) and the microphysics heating
limit are held as they act at the forward state (zero derivative where they clip). Where TKE sits at
its zero bound the closure's `sqrt(tke)` has an unbounded derivative, so the gradient with respect
to `tke` there is very large: it is the exact derivative of the forward, not a smooth sensitivity.

#### Large-eddy cases

| Case | What |
|---|---|
| `les-smag-kessler`, `les-smag-thompson`, `les-tke-kessler`, `les-tke-thompson` | 128 x 128 x 50 at 100 m, 0.5 s, top 15 km, periodic; the WK82 supercell sounding and quarter-circle hodograph (the engine's `woof.verify.cases.wk82` profiles) in the frame moving with the 0-6 km mean wind; a 3 K warm bubble 3 km wide and 1.5 km deep with small seeded noise below 1.5 km; surface heat flux 0.2 K m/s and drag coefficient 0.0013. `smag` is `km_opt=3`, `tke` is `km_opt=2`. The window starts after 400 engine steps (200 s), in the storm's turbulent updraft (peak w about 8.4 m/s). Idealised: no observed data. |
| `les256-*` | the same at 256 x 256 x 50 |
| `les48-*` | the same at 48 x 48 x 50 |
| `les48-*-diff6off` | the `les48-*` rows with the 6th-order filter off (`diff_6th_opt=0`), spin-up included: one step free of the filter limiter's kink |

These cases use an idealised supercell sounding. A
100 m nest of a real day (the engine's `les_tornado_*` cases) needs a parent chain and boundary
forcing that the adjoint does not yet cover.

#### The stabilisers (approximate; all off by default)

Past the window over which the exact adjoint holds (below), the exact gradient of a turbulent 100 m
storm is dominated by its fastest-growing small-scale directions. `Adjoint(state, cfg, ...)` and
`woof sensitivity` take five stabilisers. Each changes the linear model the adjoint is the
transpose of, so with any of them on the gradient is **approximate**: it is not the derivative of
the forward, and `info["approximate"]` (and the `sensitivity` header) names what was on. Each acts
the same way on the tangent-linear and on the adjoint, so the two stay exact transposes of each
other.

| Option (default) | With a value |
|---|---|
| `sgs_k="exact"` | `"held"`: the diffusion operators hold the eddy viscosity at its forward value (the derivative through the subgrid coefficient is left out) |
| `eddy_viscosity="exact"` | a scale >= 1: the diffusion operators' eddy viscosity multiplied by it |
| `filter6="exact"` | a scale >= 1: the 6th-order filter's coefficient multiplied by it |
| `lowpass="exact"` | gamma > 0: after each step, the self-adjoint spectral low-pass exp(-gamma (k/k_Nyquist)^4) on every prognostic field's cotangent (periodic domains only; refused with lateral boundaries) |
| `damping="exact"` | tau in seconds: after each step, every cotangent multiplied by exp(-dt/tau) |

What the stabilisers buy for a particular use is not claimed here; they are offered so that a
gradient over a window longer than the exact window can be formed, labelled as approximate.

#### What the checks show (large-eddy)

Scope of every number below: the four `les-*` cases at 128 x 128 x 50 (100 m, 0.5 s), the window starting 200 s
into the storm, on a 96 GB card of compute capability 12.0 unless it says otherwise, against the released gpuwm 3.0.6 wheel
in its own process.

- **The forward is untouched.** Each configuration run 400 + 20 steps in two clean processes, the released wheel
  (RECORD: 3,710 files, none changed) and this tree with `woof.ad` never imported: 0 bytes differ in every reported
  field, on sm_120 and on a 24 GB card of compute capability 8.9. The regional suite's own gradient (`storm32`, 2 steps) is the same to the
  byte with and without this change.
- **Every kernel the configurations launch has a derivative** (53 to 72 kernels a step); none is refused.
- **Proof at 3.0.8** (results recorded at `82fb6764a6`, the derivative modules without contraction; `regen.py --check` green; the
  `les48-*` and `les48-*-diff6off` rows, 48 x 48 x 50; a 16 GB card of compute capability 12.0 and a 24 GB card of compute capability 8.9, each under
  CUDA 13.4 and 12.9). Per kernel, two seeds on each of the four `les48-*` rows: the 14 kernels of the `les` family passed the listed kernel checks on both cards under both majors. The engine's float32 rerun gives the recorded bytes. The double dot
  test holds (worst 3.4e-13 relative; `wrf_tke_km` at most 1.36 roundings of the summed terms). The same-source
  double Taylor test holds. Repeats give 0 bytes, and a zero cotangent gives zero. The single build's dot test is
  within 1.25 float32 roundings of the summed terms. One step, the gates (`woof adjoint-test CASE --steps 1
  --directions per-field,smooth-dyn,white-dyn`) pass under both majors on all eight rows on sm_120 and on the four
  Thompson rows on sm_89. Across them G1 differs by 0 bytes and G4 repeats to 0 bytes, gives zero for a zero seed,
  and G2 holds on 47 to 62 kernels. No direction fails except Kessler rain water, which is refused by name. The LES
  GPU test (`tests/test_ad_regional_les_gpu.py`) passes on both cards under both majors. 128 x 128 x 50 was not
  rerun on sm_89 for this comparison.
- **Per kernel** (the first launch of each kernel in one recorded step): the 14 kernels of the `les` family passed the listed checks on each tested configuration that launched them. The rerun of the engine's float32 kernel on the recorded inputs gives the
  recorded bytes; the dot test holds in double (worst 7.2e-13) and in single where a single build exists (worst
  8.8e-6), both sides non-zero; a same-source double-precision Taylor test holds on the cells where no branch switches
  (second-order slope, or exactly linear); two adjoint runs give the same bytes and a zero cotangent gives zero. Of the
  71 distinct kernels the four configurations launch, 54 pass every check, 15 cannot be judged by one of them
  (masks and zeroing kernels, whose dot test is exactly zero on both sides; the 6th-order filter's limiter and Thompson
  thresholds, which switch in more than 1 % of the cells under the Taylor directions; elementwise kernels, which have no
  CUDA source to build in double; one Thompson kernel whose rerun cannot be repeated from the recorded inputs because it
  updates integer arrays in place), 2 write no output at the launch (hail diagnostics), and none failed a resolved check.
- **One step against finite differences of the released engine**, per field, white noise at the gates' scales, nine
  sizes from 1 to 1e-4 (central difference / <gradient, dx>; the float32 floor scatters the smallest sizes):
  on `les-smag-kessler`, u 1.008, 1.005, 1.010 at sizes 1, 0.32, 0.1; v 1.016, 1.010, 0.996, 1.005; w 0.995, 1.002,
  0.990; thp 1.007 to 1.019; mup 1.000, 0.996, 1.002; php 0.990 to 0.999; qr 0.98 to 1.00; qc 1.00 to 1.01 from 0.03
  down; white noise on all dynamics fields together 0.997 to 1.008. `les-tke-kessler` reads the same to within 1 to 4 %.
  The recorded forward ends in the engine's bytes (0 bytes differ, against this tree and the released wheel). Not judged:
  qv (0.68 to 0.89: Kessler's saturation switches in every run) and the smooth pattern on the dynamics fields (1.001, 0.994,
  0.973, 0.983 on `les-smag-kessler`, 1.026, 1.040, 0.996, 1.110 on `les-tke-kessler`: first-order to 1 to 4 %, short of the
  gate's 2 % at three consecutive sizes). TKE and cloud water: above ("The large-eddy configuration").
  The architecture record identifies the Thompson one-step cases and the gates run for each CUDA major.
- **Repeat and checkpoints.** Two identical gradients give the same bytes (one step on every case; two steps on `les-smag-kessler`
  and `les-tke-thompson`, every reverse op the same); a zero seed gives exactly zero. The whole recording against the
  checkpoint schedule is measured over 3 steps (0 bytes, with the stabilisers on); this comparison covered three steps.
- **Stabilisers.** Each wrapped kernel's tangent-linear and adjoint are transposes (the dot test of every diffusion and
  6th-order filter kernel with `sgs_k="held"`, `eddy_viscosity=4`, `filter6=4` and all three, on `les-smag-kessler` and
  `les-tke-kessler`: 72 of 72 hold, worst 1.2e-13); the low-pass is its own transpose (to 4e-15 on mass and staggered
  fields); damping is a scalar. With every option at its default, or spelled `"exact"`, the gradient is the plain
  adjoint's byte for byte. With the stabilisers on, the whole recording and the checkpoint schedule (2 slots, 3 steps)
  give the same bytes, and two runs repeat.
- **Speed and memory** (128 x 128 x 50 on a 16 GB card of compute capability 12.0, shared with other work): a forward step takes
  13.6 ms (`les-smag-kessler`) and 18.2 ms (`les-tke-thompson`); an adjoint step, after a warm-up gradient, 0.93 s and
  0.92 s recorded whole (pool 8.2 and 7.7 GB) and 0.93 s and 1.16 s through the checkpoint schedule at 2 slots over 3
  steps (9.0 and 8.9 GB). `advance_uv` takes its adjoint from a gather (each thread sums the faces around its own
  column: no two threads write one word), `wrf_tke_rhs` takes the column-mass term from one tangent-linear launch and a
  column sum, and the colour passes are as narrow as each kernel's stencil allows. Against the earlier all-generated
  passes on the same card (1.85 s and 3.57 s a step) the gradient is the same to rounding (at most 5e-14 of a field's
  largest value) and repeats to the byte. Card memory is more than the pool: the process also holds about 45 to 51 MiB for each of the
  card's multiprocessors (the compiled kernels' per-thread stack) and about half a gigabyte of context. One recorded
  step of `les-tke-kessler` on the 16 GB card of compute capability 12.0 (70 multiprocessors) held 10.0 to 10.5 GiB against a pool of 6.6 GiB.
  Plan for the pool plus 51 MiB per multiprocessor plus 0.5 GB.
  A checkpointed large-eddy window (`slots=N`) is refused before it runs when it cannot fit, naming the slots that do
  (`les.checkpoint_memory`): one recorded step's pool (1.46 GB plus 6,866 bytes a cell, fitted to the measured
  2,149 MiB at 48 x 48 x 50 and 6,760 MiB at 128 x 128 x 50), 51 MiB a multiprocessor and 0.5 GB on the card, and each
  slot, a copy of the state, in page-locked host memory (the default) or on the card with
  `WOOF_AD_REGIONAL_SLOTS_ON_HOST=0`. With the slots on the host the card's share does not grow with them: over 48
  steps of `les48-tke-thompson` the process held 4,994 MiB with 2, 8 and 24 slots alike.

#### Window table

The exact adjoint's gradient over a window against finite differences of the released engine
(`les-smag-kessler`, 128 x 128 x 50, central difference / <gradient, dx> at sizes 1, 0.32, 0.1, 0.03, 0.01):

| Window | White noise on the dynamics fields | Smooth pattern on the dynamics fields |
|---|---|---|
| 1 step (0.5 s) | 0.997, 1.001, 1.006, 1.008, 1.006 | 1.001, 0.994, 0.973, 0.983, 1.163 |
| 20 steps (10 s) | 0.701, 0.737, 0.804, 0.960, 0.983 | 0.240, 0.212, 0.107, -0.092, 0.357 |
| 60 steps (30 s) | 0.783, 0.673, 0.607, 0.592, 0.834 | 0.973, 0.973, 0.964, 0.946, 0.990 |

In this 128 × 128 × 50 Kessler case the one-step dynamics white-noise ratios
were within 1 % of one across the five sizes. The smooth direction reached
1.163 at the smallest size. At 20 steps its directional derivative was much
smaller than at 60 steps, and the central difference even changed sign.
Window length, perturbation pattern and size all affect agreement with the
forecast. Stabilisers change the linear model at every window length.

### Larger domains

The real-domain memory measurements cover 200 × 200 and 400 × 400 columns
with 49 levels. The difference between the two measured cases describes the
same six-step window, slot count and radiation schedule. A different number
of levels, a change in radiation cadence or a different checkpoint schedule
changes the allocation. The regional adjoint records one domain on one GPU.
