# GFS v17 Noah-MP on the GPU (woof.core.noahmp_gfs)

The land model of the gfs_v17 suite: ccpp-physics `noahmpdrv_run` (lsm 2), its Noah-MP (`module_sf_noahmplsm`),
the glacier model (`module_sf_noahmp_glacier`) and the `stability` routine of `sfc_diff.f` it calls, as one CUDA
kernel, one thread a column.  Experimental and opt-in: no existing suite calls it.

## Source and licence

- ufs-community/ccpp-physics **8b1a00854f** (the ufsatm 88bf5f91 / ufs-weather-model develop f268a330 pin of
  30 Nov 2026), Apache-2.0 (`NOTICE-ccpp-physics.txt`).  File hashes in `sources.json`.
- This Noah-MP is the in-tree NOAA copy (Noah-MP 4.x lineage with the GFS changes: iopt_sfc 3 GFS surface layer,
  iopt_trs thermal roughness, iopt_diag, snow partition from microphysics, soil-carbon conductivity, the glacier
  model's GFS stability).  It is **not** the UCAR-licensed NCAR/noahmp v5, which this package does not use; that repository is
  not a submodule at this pin and was not fetched or read.
- No ufsatm (LGPL) code was read or ported.  The GFS v17 option values come from the public configuration
  (the CCPP SCM namelist input_GFS_v17_p8_ugwpv1_tempo.nml, NCAR/ccpp-scm 23afadd4; the CCPP suite and its namelist are the authority).

## How the kernel is made

`f2cu_noahmp.py` transcribes the Fortran mechanically: every binary operation keeps Fortran's order and
parenthesisation; `x**n` is gfortran's powi expansion; constant intrinsic calls are folded correctly rounded as
gfortran folds them; option words become `NMP_OPT_*` macros from the option table; module tables live in one
device struct.  `LAND_HEAT` in the same file lists the engine's land heat correction as edits of the Fortran text
made before it is parsed, under the option word `NMP_OPT_HEAT`: forecasts compile 1, and 0 is the source as
written.  `LAND_WATER` does the same for the water handed to the air, under `NMP_OPT_WATER`.  Regenerate (the sources
are ccpp-physics 8b1a00854f's, `physics/SFC_Models/Land/Noahmp` and `physics/SFC_Layer/UFS/sfc_diff.f`):

    python f2cu_noahmp.py --lsm module_sf_noahmplsm.F90 --glacier module_sf_noahmp_glacier.F90 \
        --drv noahmpdrv.F90 --tables noahmp_tables.f90 --sfcdiff sfc_diff.f \
        --out noahmp_gfs_gen.cuh --layout-out noahmp_gfs_layout.json
    python add_std.py noahmp_gfs_layout.json noahmpdrv.meta
    python table_map.py noahmp_tables.f90 > noahmp_gfs_table_map.json

After a change regenerate the tangent-linear and adjoint too (`tools/ad/gfsv17/noahmp_twin.py`, then its
`noahmp_twin_check.py` on real columns) and re-pin them (`python -m woof.ad.gfs_v17.pins --write noahmpdrv`).

## Reference test (1 Dec 2026)

Made on the source as written (`NMP_OPT_HEAT=0`, `NMP_OPT_WATER=0`), which is what the Fortran runs.

Reference: the reference harness's generated `noahmpdrv` driver (gfsv17/ref/gen/metagen.py) built with the UFS GNU
flags (`-O2 -fdefault-real-8 -fdefault-double-8 -ffp-contract=off`), with two local fixes (2-D netCDF reads;
`gpvs()` so fpvs has its table).  Columns: `make_noahmp_columns.py`, 2,048 columns of the c55 60 km case at
2024-05-21 12Z (init statics and soil liquid, the hour-12 history frame for the atmosphere, radiation, soil, snow,
skin, precipitation over hour 11-12), Noah-MP state by GFS's cold start: 192 Antarctic glacier (polar night), 128
Greenland glacier, 256 snow on land, 172 tropical deep convection, 256 terrain above 2 km, 384 daytime land, 320
night land, 128 raining land, 84 other land, 128 sea (not run).

| path | one call (1,920 land columns, 222,720 words) | 240 calls of 360 s, free-running |
|---|---|---|
| strict f64 (glibc-equal exp/log/pow, no FMA) | 99.47 % of words bitwise; rest <= 2.9e-13 relative; glacier columns bitwise | <= 2.0e-3 relative at step 240 (ground heat flux), 2.9 % of words differ |
| fast f64 (FMA, CUDA libm) | <= 8.1e-11 relative | <= 1.5 relative in one Richardson number (2.4e-3 absolute) |
| f32 (FMA, CUDA libm, `1-exp(a)` as `-expm1(a)`) | skin <= 4.5e-4 K, soil T <= 4e-5 K, fluxes <= 0.012 W/m2 | skin <= 0.042 K, soil T <= 0.11 K, fluxes <= 0.74 W/m2 (99th pct <= 0.07) |

binary32 needs one rewrite: GFS's canopy snow interception `1-exp(-snow*dt/maxsno)` cancels to 0 in binary32 for
drizzle-level snow, so no canopy ice forms and the `canice > 0` switch in precip_heat picks the liquid wet fraction
(0.14 instead of 3e-6): the canopy then evaporates its intercepted rain (152 W/m2 against 0.006).  The f32 build
evaluates every `1 - exp(a)` as `-expm1(a)`; the f64 builds keep the source form.

The residual strict differences are libm-level.  gfortran -O2 vectorises some loop `exp` calls into glibc's
libmvec (a few ulp from scalar exp): against the same reference built with `-fno-tree-vectorize`, one strict call
leaves 845 of 222,720 words different instead of 1,184, every one of the 1,222 snow-free land columns is bitwise,
and the 84 columns that differ all have snow: their snow cover fraction uses `tanh`, which is CUDA's here (fdlibm's
tanh on glibc's expm1 does not equal glibc's either: 3,116 of 2e7 arguments differ).

Existing suites: tempo_edmf 6 h at 60 km (--dt 150) with these files installed: 9 of 9 history files sha256-equal
to the candidate's (identity-tempo_edmf-6h.txt in the record folder).

Commands: `chain_ref.sh 240 1,2,10,24,60,120,240` (Fortran), `run_gpu_noahmp.py ... --steps 240 --dump-steps ...`
(GPU), `cmp_steps.py` (per-step comparison).
