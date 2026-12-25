# WRF 4.7.1 dynamics options

The default dynamics path keeps its existing arithmetic. New transport selectors choose separate kernel specializations. WENO momentum runs only on the final Runge–Kutta stage, as in WRF 4.7.1. Its strict mode keeps native precision and assignment order; normal forecasts use FP32 weights normalized before reciprocal evaluation.

| Option | Native words checked | Inside-forecast cost / default | Evidence folder |
|---|---:|---:|---|
| momentum_adv_opt=3 | 3,344,700 | 1.107856× momentum_adv_opt=1 | weno-fastdiv |
| rk_ord=2 | 4,410,000 scalar updates plus actual acoustic schedule | 0.928308× rk_ord=3 full step | rk2 |
| h_mom_adv_order=0 | 2,219,700 u/v | 0.702770× h_mom_adv_order=5 | hmom0-node4 |
| h_mom_adv_order=4 | 2,219,700 u/v | 0.929126× h_mom_adv_order=5 | hmom4-node4 |
| h_mom_adv_order=2 | 2,219,700 u/v | 1.000745× h_mom_adv_order=5 | hmom2 |
| h_mom_adv_order=3 | 2,219,700 u/v | 0.957341× h_mom_adv_order=5 | hmom3 |
| v_mom_adv_order=2 | 2,219,700 u/v | 0.954613× v_mom_adv_order=3 | vmom2-node4 |
| v_mom_adv_order=4 | 2,219,700 u/v | 0.998997× v_mom_adv_order=3 | vmom4-node4 |
| v_mom_adv_order=6 | 2,219,700 u/v | 0.983325× v_mom_adv_order=3 | vmom6-node4 |
| v_sca_adv_order=2 | 3,330,000 scalar/W/PD | 0.866304× v_sca_adv_order=3 | vsca2-node4 |
| h_mom_adv_order=6 | 2,219,700 u/v | 0.997757× h_mom_adv_order=5 | hmom6-node4 |
| v_sca_adv_order=4 | 3,330,000 scalar/W/PD | 1.020343× v_sca_adv_order=3 | vsca4-node4 |
| v_sca_adv_order=6 | 3,330,000 scalar/W/PD | 1.029014× v_sca_adv_order=3 | vsca6-node4 |
| m_opt=1 | 28,420,000 raw; 56,448 production geometry/stress | 1.119862× m_opt=0 mixing stage | mopt1-fixed-node4 |
| h_sca_adv_order=2 | 3,321,496 defined scalar/W/PD/geopotential | 0.802553× h_sca_adv_order=5 | hsca2 |
| h_sca_adv_order=3 | 3,336,000 scalar/W/PD/geopotential | 1.125270× h_sca_adv_order=5 | hsca3 |
| h_sca_adv_order=4 | 3,336,000 scalar/W/PD/geopotential | 0.999290× h_sca_adv_order=5 | hsca4 |
| h_sca_adv_order=6 | 3,336,000 scalar/W/PD/geopotential | 1.046713× h_sca_adv_order=5 | hsca6 |

Only horizontal scalar order 2 excludes native undefined words, as described below. These are real-input operator replays, not a claim that the complete GPU forecast equals a complete native WRF forecast. Fast forecast timing alternates option and default launches on identical inputs on the same card and commit, inside a two-hour `woof go` forecast. The first three calls of each stage are excluded. New scalar rows use warm stage medians weighted by observed call counts, including geopotential transport; full elapsed sample sums remain in their receipts. Pressure, 10 m wind and reflectivity maps were rendered with `rw_wrfbatch` through `woof.rustwx` and opened at hours 0, 1 and 2. The case is largely clear, so convective checking is limited.

## Fifth-order WENO everywhere

`momentum_adv_opt = 3` moves u, v and w with WRF's fifth-order WENO, and 3 or 4 in an array's own setting moves that array with it: 3 is WRF's `advect_scalar_weno`, 4 its `advect_scalar_wenopd`, the same fluxes through the positive-definite limiter. Off by default and marked experimental; a run that names none of them is unchanged.

**What it is for.** Fields with sharp edges: storms and their cloud and rain, a cold pool's front, a smoke plume. WRF's ordinary fifth-order transport overshoots and undershoots beside such an edge; its positive-definite form (1, the default) only removes what falls below zero. WENO weighs three stencils by how smooth the field is on each and so leans on the side without the edge. A block of 1 g/kg of cloud water with sharp edges, carried 600 steps by a supercell's wind at 1 km, reached at most 1.03 g/kg with 4 and 1.24 g/kg with 1. Over 2 h of a real 3 km case it changed vapour by 0.08 g/kg rms. Whether it makes a forecast better against observations was not measured.

**Which one.** Take 4 for moisture and scalars: it never goes below zero and keeps the total water (5 parts in 10 million over those 600 steps). 3 has WRF's floor at zero instead of the limiter, and that floor adds water where rain is scattered (1.7 % in the same test).

| Setting | What it moves | Values here |
|---|---|---|
| `momentum_adv_opt` | u, v, w | 1, 3 |
| `moist_adv_opt` | water vapour and condensate mass; theta too when it is 3 or 4 | 0, 1, 2, 3, 4 |
| `scalar_adv_opt` | number concentrations, hail and graupel volume, aerosol; theta too when it is 3 or 4 | 0, 1, 2, 3, 4 |
| `tke_adv_opt` | prognostic subgrid TKE (`km_opt` 2 and 5) | 1, 3, 4 |
| `tracer_adv_opt` | passive tracers (`tracer_opt = 2`) | 0, 1, 3, 4 |
| `chem_adv_opt` | chemistry and smoke fields (`chem_sets`) | 1, 2, 3, 4 |

The settings for WENO everywhere, positive definite for moisture and scalars, are `momentum_adv_opt = 3, moist_adv_opt = 4, scalar_adv_opt = 4` with the four orders 5. From Python:

```python
from woof.config import RunConfig

cfg = RunConfig(
    ...,  # the grid, the clock and the physics of the run
    momentum_adv_opt=3, moist_adv_opt=4, scalar_adv_opt=4,
    h_mom_adv_order=5, v_mom_adv_order=5, h_sca_adv_order=5, v_sca_adv_order=5,
)
```

In an experiment TOML, for every domain (a `[[domain]]` table may state its own):

```toml
[shared]
momentum_adv_opt = 3
moist_adv_opt = 4
scalar_adv_opt = 4
h_mom_adv_order = 5
v_mom_adv_order = 5
h_sca_adv_order = 5
v_sca_adv_order = 5
```

A file that `woof domain` wrote already has `moist_adv_opt` and `h_sca_adv_order` in `[shared]`: change those lines, since a key may stand only once in a table.

In a WRF namelist, one value per domain; `woof import-namelist` takes them as they are:

```
&dynamics
 momentum_adv_opt = 3, 3,
 moist_adv_opt    = 4, 4,
 scalar_adv_opt   = 4, 4,
 h_mom_adv_order  = 5, 5,
 v_mom_adv_order  = 5, 5,
 h_sca_adv_order  = 5, 5,
 v_sca_adv_order  = 5, 5,
/
```

A namelist does not name where the weather comes from, so say it at the import; `woof go` then runs the file:

```bash
woof import-namelist namelist.wps namelist.input --source hrrr --output storm.toml
woof go storm.toml
```

As in WRF, WENO runs on the last Runge-Kutta stage only. The orders choose the fluxes of the stages before it and of the geopotential, and no order is refused beside 3 or 4. A run with prognostic TKE, tracers or chemistry adds that array's own setting. WOOF-ArWen+ carries moisture, scalars and tracers with 1, 3 and 4 in its packed launches ([arwen-plus.md](arwen-plus.md)); 3 together with `zadvect_implicit = 1` takes the ordinary launches, because WRF adds that option's sources after the implicit column solve. **What it costs.** Next to nothing. On an RTX 5090 (24 December 2026), 300 x 300 x 49 with Thompson's species and periodic edges, one dynamics step without physics took 44.0 ms with `momentum_adv_opt = 3` and 1 for moisture and scalars, 44.1 ms with 4 and 42.6 ms with 3 (median of 60 steps each, taken in turn). The regional adjoint, 4D-Var and the digital filter's own `moist_adv_dfi_opt` have no WENO form and say so by the setting's name; a filtered start keeps `moist_adv_opt = 4` for the forecast. A run with any of these names them in its report (`transport`) and in each output file's global attributes (`MOIST_ADV_OPT`, `SCALAR_ADV_OPT` and `TKE_ADV_OPT` as WRF writes them, `MOMENTUM_ADV_OPT` beside them).

## Evidence and replay

The permanent native inputs and reference outputs are kept at:

`<paper-archive>/wrf-ports/port-dyn-options/<row>/`

Each row has `MANIFEST.md` with native commit, strict build flags, command, file sizes and SHA-256 hashes. Replay receipts and GPU/reference word arrays are in the sibling `replay/<row>/` folder. Forecast logs, stage samples, all nine PNGs and map reviews are in:

`<reports>/WRF-PORTS-2026-11-01/evidence/port-dyn-options/<evidence folder>/`

To rerun on a CUDA machine with the engine installed, set `GPUWM_WRF_EXACT=1` and run:

```
python tools/port_dyn_options/replay_capture.py <paper root>/<row>/capture receipt.json
```

Create the receipt's parent directory first. The script assembles the owned MPI tiles, calls the production launchers, compares all float words and writes the full arrays beside the receipt. Strict native WRF is v4.7.1 commit `f52c197ed39d12e087d02c50f412d90d418f6186`, REAL32, GNU Fortran dmpar, `-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize`. Capture code and the whole native run recipe are in `tools/port_dyn_options/`.

Native constraints still apply. Horizontal scalar order 0 cannot use WRF's positive-definite (1) or monotonic (2) scalar transport; the ordinary transport (0) and both WENO ones (3 and 4) take it. WENO momentum selects its own horizontal WENO flux, independently of `h_mom_adv_order`. WENO scalar transport (experimental, off by default: any of the `*_adv_opt` settings at 3, and at 4 with the positive-definite limiter) does the same for scalars: on the last Runge-Kutta stage it uses WRF's fifth-order WENO in both directions, with WRF's second- and third-order fluxes one and two faces from the specified edges and the eta boundaries, independently of `h_sca_adv_order` and `v_sca_adv_order`; theta follows it when either array asks for it. Strict numerics forms its weights in double precision, as WRF does; the default forms them in single precision relative to the smoothest of the three stencils, because WRF's floor of 1e-40 is not a normal single-precision number and the default run compiles every kernel in single precision. Omitted legacy engine `h_sca_adv_order` retains its former behavior; an explicit order 2 selects native second-order scalar transport and binds that choice in checkpoints.

The order-2 positive-definite native routine leaves horizontal fluxes unwritten on the two outside y rows, then reads them in the divergence (`dyn_em/module_advect_em.F:7176–7240`). The permanent `hsca2-init-witness/` runs the unchanged public routine twice on each captured real MPI tile, with strict flags plus `-finit-real=zero` or `-finit-real=snan`. Exactly 14,504 words change, matching the unwritten band; no other word changes. The mask SHA-256 is `64e12dff5d667c74ee46762e34e450ee1e554ffdeb857e89c47f0a60604c38c3`. Replay with `--undefined-witness <paper root>/hsca2-init-witness/undefined-mask.npz`; the script validates its full shape and exact band and keeps raw and defined-only results. Native full-run allocator witnesses are also retained. All other scalar orders exclude no words. Separate geopotential replay: `GPUWM_WRF_EXACT=1 python tools/port_dyn_options/phi_replay.py replay <engine> <paper root>/phi-replay/<row>`.

The registry advertises only added rows with retained replay evidence and a real forecast. Work on other orders remains separate until their full evidence is complete. The native NBA module has a restrictive source header. A paper-based replacement must be opt-in and labelled “written from papers, not bitwise to WRF”.

Stress output replay includes the production deformation geometry with retained real WRF inputs. The separate full-domain raw stress replay checks native call arguments and outputs. Native K is supplied in the geometry test to isolate the added calculation. The native PBL-on branch leaves M33 zero. Rerun with `GPUWM_WRF_EXACT=1 python tools/port_dyn_options/stress_pipeline.py run <paper root>/m_opt-1-production/stress-pipeline/oracle.so receipt-folder --fixture <paper root>/m_opt-1-production/deformation-real_open.npz`. Its build command and source hashes are in that row's MANIFEST.md. All six history fields are prewarmed and recorded.

RK2 proof also keeps the native acoustic count, acoustic timestep and RK timestep for every stage of the whole one-minute run. The replay calls production scalar bookkeeping, ordinary update and positive-definite source folding. Its cost alternates complete RK2/RK3 steps of two real forecasts with separate evolving states; a pipe token prevents the two GPU steps from overlapping. All 600 full-step samples are saved; the ratio above compares warm medians. This full-step timing includes physics cadence.
