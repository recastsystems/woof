# WRF 4.7.1's WENO scalar transport as a reference

`moist_adv_opt`, `scalar_adv_opt` and their siblings at 3 and 4 run `advect_scalar_weno` and
`advect_scalar_wenopd` of `dyn_em/module_advect_em.F` (v4.7.1, commit f52c197ed39d12e087d02c50f412d90d418f6186).
This folder compiles those two routines as they are and sets the engine's kernels beside them.

    bash tools/weno_scalar_wrf471_oracle/build.sh WRF_SOURCE_ROOT BUILD
    python tools/weno_scalar_wrf471_oracle/weno_scalar_oracle.py native BUILD REFERENCE
    GPUWM_WRF_EXACT=1 python tools/weno_scalar_wrf471_oracle/weno_scalar_oracle.py processor REFERENCE receipt.json
    GPUWM_WRF_EXACT=1 python tools/weno_scalar_wrf471_oracle/weno_scalar_oracle.py compare REFERENCE receipt.json
    WENO_BINARY32=1 python tools/weno_scalar_wrf471_oracle/weno_scalar_oracle.py compare REFERENCE receipt.json

- `build.sh` checks the WRF sources against `../advect_wrf471_oracle/SOURCES.sha256` and builds four programs:
  `reference` (-O0), `strict` (-O2 without contraction, as the native runs of docs/dynamics-options.md), `snan`
  (signalling NaN in every local) and `taps`, a copy that also stores its face fluxes (`tap_fluxes.py` adds
  assignments, nothing else). All four give the same tendencies.
- `run_weno.F90` reads the stream of `../advect_wrf471_oracle/README.md`, protocol 1, with modes 10 and 11.
- `weno_scalar_oracle.py`: fifteen cases. Eight are the fixtures of `tests/data/wrf471_advect` (real 3 km weather
  inside a domain, at open and specified edges, over steep terrain, extreme map factors, a mirrored hemisphere, a sharp
  moisture edge, tracers down to the smallest binary32 number). Seven are made from them: a 60 s step, stripes across
  a specified edge, one pair of edges open and the other periodic (both ways), a smooth wave, and patches of 1e-14 to
  1e-3 over steep terrain and at an open edge. Theta goes through option 3, as in WRF; moisture through both.
- `processor` compiles the strict kernel text with the host's compiler (`on_processor.py`); `compare` runs the
  launchers on a card.
- `native.json` keeps the SHA-256 of every native array, so `tests/test_weno_scalar_wrf471_parity.py` needs no
  Fortran.

Calls of a whole native run:

    bash tools/weno_scalar_wrf471_oracle/build_native_capture.sh WRF_BUILD_ROOT OUT
    WOOF_WENO_CAPTURE=CAP WOOF_WENO_CALLS="W1 W2 P1 P2" mpirun -np N OUT/wrf-captured.exe
    GPUWM_WRF_EXACT=1 python tools/weno_scalar_wrf471_oracle/weno_scalar_oracle.py replay CAP receipt.json
    GPUWM_WRF_EXACT=1 python tools/weno_scalar_wrf471_oracle/weno_scalar_oracle.py replay-processor CAP receipt.json

`capture_native.py` adds WRITE statements to a copy of the module; the build only reads the existing WRF build and links
a second program without them, whose history file is byte for byte the same.

What the Fortran shows besides: the namelist's orders change nothing in these two routines (six pairs tried, 0 to 6);
a nested edge is a specified edge; and `advect_scalar_weno`'s third-order faces have no `sign(1,time_step)`, so in a
backward step WRF turns the upwind side at the fifth-order faces only. Strict numerics keeps that. The plain form
turns them all.

Whole runs. Native WRF 4.7.1 on 25 May 2024 18 UTC (150 x 150 x 49 at 3 km, 12 s, Thompson 8, YSU, Noah, RRTMG,
`momentum_adv_opt = 3`, orders 5), 6 h with 4, 3 and 1 for moisture and scalars, storms from the fourth hour:

- 45 stored calls of the two routines, from the third minute to the fifth hour: 49,612,500 words, 0 differ.
- the engine from the same wrfinput and wrfbdy, option 4, rms over the inner 130 x 130 columns against native WRF:

| after | form | theta, K | 2 m temperature, K | rain, mm | columns with 35 dBZ and more, WRF / engine |
|---|---|---|---|---|---|
| 1 h | strict | 0.00016 | 0.0007 | 1e-9 | 0 / 0 |
| 4 h | strict | 0.003 | 0.007 | 0.0001 | 190 / 190 |
| 6 h | strict | 0.046 | 0.047 | 0.07 | 1419 / 1428 |
| 1 h | default | 0.011 | 0.022 | 5e-7 | 0 / 0 |
| 4 h | default | 0.071 | 0.21 | 0.004 | 190 / 174 |
| 6 h | default | 0.79 | 0.80 | 1.4 | 1419 / 1393 |

  With option 3 the strict form stands 0.0002 K after 1 h, 0.002 K after 4 h and 0.037 K after 6 h from native WRF in
  theta, the default form 0.011, 0.072 and 0.80 K.

  After 6 h the mean rain of these columns is 1.305 mm in WRF, 1.306 strict and 1.308 default (option 4); the wettest
  column has 65.6, 66.7 and 81.4 mm. With option 1 it has 68.3 mm in WRF and 75.9 in the default form.

  With option 1 the default form stands 1.4 K, 1.1 K and 2.8 mm from native WRF after 6 h. Options 1 and 4 in WRF itself
  are 2.0 K, 1.9 K and 3.6 mm apart.

`python tools/weno_scalar_wrf471_oracle/mass_budget.py OUT.json` moves the sounding's vapour, a block of cloud water with
sharp edges and scattered rain water for 600 steps in a doubly periodic box, options 0 to 4, on a card. Default form:
with 4 no total moves by more than 6e-7 and nothing falls below zero in any step; with 3 the floor at zero adds 1.7
percent to the scattered rain and 6e-5 to the block.
