# 9. Reference

## 9.1 The doors

| command | what it does | needs |
| --- | --- | --- |
| `woof hex version` | report the installed distribution, version, package path | nothing |
| `woof hex doctor [--explain] [--json]` | say whether this machine can run a forecast and what to type next; exit 1 when it cannot | nothing |
| `woof hex mesh-check --grid G --static S` | validate a mesh pair; print dimensions and SHA-256 digests; a regional cull gains a `regional` receipt block; `--grid-only --grid G` validates a grid before its static exists | the pair (or the grid alone) |
| `woof hex oracle-gate --grid G --static S --fixtures DIR` | replay the source-extracted Fortran M1 fixtures against a mesh | a source checkout's oracle fixtures |
| `woof hex cull --parent-grid G --parent-static S --parent-init I --region R` | cut a limited-area grid, static and init out of a global case; `init` refuses a regional grid by name, so this is how a limited-area case gets an init at all | `rw_mpas_mesh`, the global triple, one region row |
| `woof hex init ...` | build initial conditions (chapter 5) | `rw_mpas_init`, met file, mesh pair, capsule |
| `woof hex forecast ...` | run the model on a registered mesh (chapter 6); `--preflight` answers "will it fit?" without integrating | a CUDA device with room for the mesh, the pinned `woof` installed, mesh pair, init |
| `woof hex swath {plan,metrics,explain}` | place fine grids from a coarse forecast's own fields, print the armed threat rows, explain why each candidate was taken or declined; `plan` prices every admitted swath through a real `rw_mpas_mesh --dry-run` unless `--no-size` | CPU only; a coarse forecast or its run receipt, `rw_mpas_mesh` to price |
| `woof hex cycle {plan,run}` | follow weather across cycles ([`docs/cycle-door.md`](../cycle-door.md)): `plan` says what each cycle would place and opens no device, `run` does cull → mid-window init → boundaries → forecast → render | `plan`: the parent case and `rw_mpas_mesh`. `run`: everything `forecast` needs |
| `woof hex render ...` | history → product PNGs (chapter 7) | `rw_mpas_convert`, `rw_wrfbatch` |
| `woof mesh ...` | generate a grid + static pair (chapter 4; engine door) | `rw_mpas_mesh`, `rw_mpas_static`, WPS_GEOG |
| `woof fetch-bridges` | stage the engine's published binary bundle into `~/.woof/bridges` | network |
| `woof fetch-geog --root DIR [--list]` | stage / inventory the WPS_GEOG archive | network, about 32 GB of disk |

Under the forecast door (chapter 6):
`tools/run_cuda_v841_forecast_mesh.py` (registered-mesh runner, with
`--verify-only` and `--selftest`), `woof/hex/drivers/run_cuda_v841_forecast.py` (the
arbitrary-case driver whose `execute_forecast` the door drives),
`woof/hex/drivers/run_cuda_v841_full_physics_x4.py` (the sealed proof harness: native
comparison, checkpoint/restart proof),
`tools/device_memory_ledger/hex_ledger_probe.py` (the per-allocation
device-memory ledger a footprint row is fitted from).
Obs-referee: `tools/run_obs_referee.py` with manifests under
`verification/manifests/` ([`docs/obs-referee.md`](../obs-referee.md)).

**Device memory is not `fixed + slope × cells`.** The footprint model is
`core(card, configuration)` plus the Grell-Freitas workspace at
`min(cells, SMs × 4 × 64)` columns, plus the YSU workspace at
`min(cells, SMs × 16 × 32)`, plus `bytes_per_cell × cells`; the margin held
back is the card's own RRTMG shortwave workspace plus 11.2 MiB of
instrument convention, both named and measured. Ask it with
`woof.hex.device_admission.model_for_card(card, configuration)`: the door
reads your card's multiprocessor count at the moment of the decision and
selects or derives its row, so the answer is your card's. Chapter 4.6 has
the shape, the knees and the inversion. `--device-fixed-mib` /
`--device-bytes-per-cell` survive as an escape hatch for a card whose own
ledger you have run; they are no longer the remedy of first resort, and
they are one row that must be given together.

`woof hex --help-all` and `<door> --help-all` are the authoritative flag lists;
chapter 5.3 tabulates the init switches, chapter 7.5 the render selection.

What each door has been measured on, and what a run past it does since 0.7.4 (one line instead of a refusal), is
[`docs/measured-envelopes.md`](../measured-envelopes.md).

## 9.2 Engine resolution ladder

Every door resolves every engine the same way, best rung first; an explicit
flag or variable naming a missing file is a hard error, never a
fall-through.

| binary | order |
| --- | --- |
| `rw_mpas_init` | `--engine`, `$WOOF_HEX_RW_MPAS_INIT`, `$RW_MPAS_INIT`, `$WOOF_RW_MPAS_INIT`, woof bridge directories, `PATH` |
| `rw_mpas_convert` | `--convert-exe`, `$WOOF_HEX_RW_MPAS_CONVERT`, `$MPAS_PORT_RW_MPAS_CONVERT`, `$WOOF_RW_MPAS_CONVERT`, woof bridge directories, `PATH` |
| `rw_mpas_mesh` | `--mesh-exe` (`--engine` on `cull`), `$WOOF_HEX_RW_MPAS_MESH`, `$RW_MPAS_MESH`, `$WOOF_RW_MPAS_MESH`, this wheel's `woof/hex/libexec` (from 0.6.2 the wheel carries the geometry 2 generator), woof bridge directories, `PATH` |
| `rw_wrfbatch` | `--renderer-exe`, `$WOOF_HEX_RW_WRFBATCH`, `$MPAS_PORT_RW_WRFBATCH`, `$WOOF_RW_WRFBATCH`, woof bridge directories, `PATH` |
| `rw_mpas_geometry` | `$WOOF_HEX_RW_MPAS_GEOMETRY`, `$RW_MPAS_GEOMETRY`, `$WOOF_RW_MPAS_GEOMETRY`, this wheel's `woof/hex/libexec`, woof bridge directories, `PATH` |
| `rw_mpas_stream` | `$WOOF_HEX_RW_MPAS_STREAM`, `$WOOF_RW_MPAS_STREAM`, this wheel's `woof/hex/libexec`, woof bridge directories, `PATH` |
| `rw_mpas_static` | `--static-exe`, `$WOOF_HEX_RW_MPAS_STATIC`, `$RW_MPAS_STATIC`, `$WOOF_RW_MPAS_STATIC`, this wheel's `woof/hex/libexec`, woof bridge directories, `PATH` |

The `WOOF_HEX_*` spellings are preferred; the older spellings still work
and always will: a rename never invalidates an install line that already
works. "woof bridge directories" means a woof checkout's
`tools/rustwx/target/release`, `libexec/bridges` beside the installed
package, and `~/.woof/bridges` (where `woof fetch-bridges` stages).
Every engine is looked for in this wheel's own `woof/hex/libexec` just before
the woof bridge directories; the prebuilt wheel carries three there,
`rw_mpas_geometry`, `rw_mpas_stream` and `rw_mpas_static`, because no released
woof carries the versions this release needs ([engine bridges](../engine-bridges.md)).

The other switches a user may want. An option on the command line, where there is one, wins over the environment:

| switch | option | what it does |
|---|---|---|
| `WOOF_HEX_FAST_DEFAULT=0` | `--fast off` | runs the default of woof hex 0.7.13 in place of the binary32 default ([fast mode](../fast-mode.md)) |
| `WOOF_HEX_NUMERICS=strict` | `--numerics strict` | the proof mode, byte for byte with native MPAS-A |
| `WOOF_HEX_START_NUMBERS=zero` | `--noaa-settings` sets it with the rest | an RRFS start leaves the counts of drops and ice at zero where the source has mass alone, as NOAA's does ([hrrrv5 and NOAA's RRFS v2](../hrrrv5-and-noaa.md)) |
| `WOOF_HEX_RUC_SNOW=ruclsm` | | RUC's snow as NOAA-GSL's code has it, in place of the HRRR's ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_RUC_TRANSPIRATION=ruclsm` | `--noaa-settings` sets it with the rest | RUC's plant coefficient as NOAA-GSL's code has it, in place of the leaf area's; `crop` scales crops and grassland alone, `fao56` adds FAO-56's water stress (experimental) ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_RUC_WATER=ruclsm` | `--noaa-settings` sets it with the rest | RUC's water on land as NOAA-GSL's code has it: melt of patchy snow lost, dew taken twice by the soil, wet bare soil giving more than the air receives, and what drains at the bottom in no output ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_RUC_GROUND_COVER=0` | `--noaa-settings` sets it with the rest | the soil under plants joined to the skin with the bare soil's conductivity, as NOAA-GSL's code has it ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_RUC_GROUND_STEP=ruclsm` | `--noaa-settings` sets it with the rest | RUC's ground as NOAA-GSL's code has it: 2 to 8 % too little vapour over wet ground, heat lost or made between dry and wet soil, and the heat of only a part of the dew and of the frost on snow ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_RUC_HEAT=whole` | experimental, off | RUC's soil and snow keep the heat that enters them where soil freezes or thaws and under thin or patchy snow ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_STABLE_SURFACE=mynn` | | the MYNN surface layer's own limit in calm, cold air ([physics suites](../physics-suites.md)) |
| `WOOF_HEX_HISTORY_CODEC` | `--history-codec` | how history files are compressed |
| `WOOF_HEX_SCREEN=full` | | every line of every stage on the screen, not in the output log |
| `WOOF_HEX_CACHE_ROOT` | | the folder that holds every cache; [caches](../caches.md) has a switch for each one |
| `WOOF_HEX_STEP_STALL_S` | | how long a map step may do nothing before it is stopped and named (seconds, 600; 0 turns it off; [the product door](../products-door.md)) |
| `WOOF_HEX_LICENCE_OPT_IN` | `--licence-opt-in` | accepts the licence of a scheme that is not Apache-2.0 |
| `WOOF_HEX_NO_LOCAL_GPU=1` | | no command touches a GPU of this machine (`GPUWM_NO_LOCAL_GPU=1` as well) |
| `GPUWM_WPS_GEOG` | `--geog` | the folder of the WPS geography |

A `WOOF_HEX_` or `GPUWM_FWD_` name that is set and that nothing in the release reads gets one line at the start of the
command, with the nearest name there is. The members of fast mode are in [fast mode](../fast-mode.md).

## 9.3 The mesh registry

`woof/hex/drivers/mpas_mesh_binding.py`, one entry per runnable mesh: name, declared
`nCells`/`nEdges`, exact grid/static byte counts and SHA-256 digests, static
provenance, nominal spacing (compared FP32-bit-exactly against the static's
declaration), and the declared `dt_seconds`. Adding a mesh is adding a
row: data, not a code path. Chapter 4.1 tabulates the current entries and
their forecast status.

**A timestep passes two gates.** `woof/hex/timestep_admission.py` is
the geometry gate: the versioned outer-step Courant policy, re-measured at
bind from the mesh's own complete `dcEdge` array and never from the nominal
spacing (4.1). `woof/hex/dt_admission.py` is the evidence gate: an
earned-anchor registry keyed by CONFIGURATION (the timestep together with
the cumulus selection and the surface/PBL cadence) not by timestep alone,
and not per mesh digest, so a mesh finer than the one an anchor was earned
on inherits it. Seven rows stand across five timesteps: 120, 100, 75, 20
and 5 s with Grell-Freitas, and 20 and 5 s with convection off. Each names
its schedule receipt, its integration anchor (two byte-identical forecasts
on named hardware), and a measured `physics_health` verdict against a 120 s
control on the same card, mesh and init. Read that verdict: four of the
seven rows read `DIVERGES`, so an anchor certifies that a configuration
integrates finitely and deterministically at the cadences it names, and
nothing more. Only 120 s carries a native MPAS-A reference and only it can.
A configuration with no row is refused by name, with the roster and the
mint command. Rule of thumb for what a mesh wants: `dt ≈ 6 × dx(km)`, the
textbook 20 s at 3 km and 5 s at 750 m, which are exactly the timesteps
whose rows were earned on a 120 km mesh 35× and 140× below its own Courant
limit and diverge there.

## 9.4 Where receipts live

| receipt | written by | carries |
| --- | --- | --- |
| `<name>.cull.json` | cull door | the region row, the engine, one entry per cut file with its parent, its cell counts, its lineage and the engine's own `*.cull-receipt.json` |
| `<init>.provenance.json` | init door | SHA-256 of every input, engine binary, argv, engine receipt, output |
| `render-manifest.json` | render door | engine digests, weights/output digests, per-frame product results, exact invocations |
| `forecast-receipt.json` | forecast door | the resolved request, the admission decision with every number it was made from, the mesh-binding receipt, the driver's receipt whole, the history files, the render command for them |
| `cuda-v841-forecast-receipt.json` | forecast driver | claim, nonclaims, dropped guarantees, source/authority digests, per-step records, `gf_declared_divergence` |
| `swath-plan.json` / `threat-decision.json` | `swath plan` | the armed metric rows, every track and every drop with its reason, one mesh-spec and one cull-region row per admitted swath, priced or stamped `--no-size` |
| `cascade-receipt.json` | `cycle` | one block per cycle: what was admitted, what was declined or skipped and why, the churn (which slots moved and which stayed), and every slot's legs with their timings. `cycle-NN/` beside it holds that cycle's `swath-plan.json` and `swath-state.json` |
| `--receipt-json` bind receipt | registered-mesh runner | the mesh binding: names, digests, admitted dt, fingerprints |
| `demo.receipt.json` / static receipt | `woof mesh` | generation parameters, gates applied, output digests |

The measurements this manual quotes are stated where they are quoted: the
device-footprint model (chapter 4, `docs/device-memory-ledger.md`), the
timestep anchors and the convection threshold (chapter 6), the cycling loop
(6.9, `docs/cycle-door.md`), local time stepping (6.6,
`docs/local-timestep-lam.md`), restart identity (6.5) and the observation
referee (`docs/obs-referee.md`).

## 9.5 The test battery

Three tiers, split by what a machine must own for each tier's result to mean anything
([`tools/battery/README.md`](../../tools/battery/README.md)):

```sh
PYTHONPATH=src python -m pytest tests -q -m "not gpu and not bigcard and not assets"   # tier 1: anywhere
PYTHONPATH=src python -m pytest tests -q -m assets    # tier 2: ~6.9 GiB byte-pinned authority files
PYTHONPATH=src python -m pytest tests -q -m bigcard   # tier 3: capacity preflight for the big-card gates
```

Tests that cannot run skip with the missing thing named. Anything touching
CuPy is auto-marked `gpu` by AST inspection, so it cannot leak into tier 1
by omission.

## 9.6 Names that matter

- Distribution and command: `woof hex`. Import namespace: `woof.hex`,
  renamed from `mpas_port` at 0.2.0 and settled there ([kernel packs](../kernel-packs.md#the-import-namespace),
  *The import namespace*). There is no alias shim.
- Engine versions: It runs on the published gpuwm 3.1.0 (`gpuwm>=3.1.0,<4`).
  Any 3.x from the minimum installs, so installing woof hex never downgrades an
  engine you already have, and no engine is refused for being newer than the one
  tested. Beside an older one every command that needs the engine stops and
  prints the line that updates it, and `woof hex doctor` says the same.
- Engine bytes: the sixteen-file seam manifest in `woof.hex.engine_pin` is a
  record, not a wall. A forecast runs on an engine whose files match no
  measured row, and its receipt records the comparison (`arwen_engine_pin`:
  declared version, measured version, the moved and absent files). An engine
  whose radiation helper files no row holds runs its own radiation path, with
  one line and the digests recorded. An engine that is not on PyPI (a local
  version such as `3.1.0+x.1`, which the range resolves) is named as itself
  when a measured row in `woof.hex.engine_pin.ADMITTED_ENGINES` holds its
  version and bytes. A tree passed as `--gpuwm-checkout` may be any woof that
  carries `woof/core/mpas_column_batch.py`. The x4 full-physics proof keeps
  the exact-bytes requirement.
- Licence: Apache-2.0, with only permissive upstream terms for the ported
  portions: MPAS-Atmosphere and NCAR MMM-physics (BSD-3-Clause), WRF physics
  (public-domain notice), RRTMG (AER BSD-3-Clause), MT19937 (BSD-3-Clause)
  and the Arm and CORE-MATH maths (MIT). `NOTICE`, `THIRD-PARTY-NOTICES.txt`
  and `licenses/` state them. UGWP's CUDA ports ship and the RRFS stage runs
  the fork's NOAA GSL physics with no opt-in: the project treats them as US
  Government code (2026-10-14; `NOTICE` sections 8 and 9).
  Withheld from the public distribution: the Noah-MP v5.0 CUDA port (UCAR
  terms forbid sale). No default runs code that cannot be sold: a selection
  of `config_lsm_scheme='sf_noahmp'` is refused unless the run names the
  terms with `--licence-opt-in ucar-noahmp` (`WOOF_HEX_LICENCE_OPT_IN`), and
  such a run says so on its console and in `physics.licence_opt_in`. A region or a forecast that names
  no physics runs MPAS-A's Noah; the Noah-MP of the WOOF-ArWen suites and of `gfs_v17` is the WRF-lineage v4.x (WRF
  public-domain notice), not MPAS-bitwise. This
  is not the version available from LANS and UCAR, and neither they nor their
  contributors endorse it.

## 9.7 What needs a newer woof

Every feature of this release runs on the minimum.

The versions and the checks that act on them come from one file,
`woof/hex/data/engine-support.v1.json`.
