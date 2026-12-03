# GFS v17 physics group (experimental, opt-in)

woof carries NOAA GFS v17's physics as a group of CUDA ports that woof hex's `gfs_v17` suite calls every model
step (`physics_order = "gfs_v17_group"`). Nothing here runs unless that suite, or one of the opt-in words below, is
named; with none of them named, the output values of a forecast are unchanged (measured on the 60 km and 3 km
default runs: every value equal; MPAS-route files differ only in the random `file_id` each run draws). The suite
as a whole, its settings, how it was checked against NOAA's Fortran and what its derivatives cover are in
woof hex's `docs/gfs-v17.md`.

## What is ported

The schemes are ports of ufs-community/ccpp-physics at commit `8b1a00854f` (the pin of ufsatm `88bf5f91`), in the
call order of `suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml` with the radiation group of `suite_FV3_GFS_v17_p8_rrtmgp.xml`,
except two that carry pins of their own. satmedmfvdifq is GFS v17's operational build: `satmedmfvdifq.F` of tag
`GFSv17.HR4` (`1d9b0765`) with `tridi.f`, `mfpbltq.f` and `mfscuq.f` of `afc1d796` (branch production/GFS.v17).
TEMPO's microphysics is NCAR/TEMPO `c62699fb` (tag tempo_v3.2.5), driven as `8b1a00854f`'s `mp_tempo` drives it
(that commit's own TEMPO submodule is `a62e2d66`, v3.2.5 with a kinds change). The RRTMGP solvers follow
RTE+RRTMGP v1.9.3. NOTICE gives each source in full.

| Module | Schemes |
|---|---|
| `woof.core.gfs_group`, `gfs_v17_bind`, `gfs_v17_host`, `gfs_state` | the group, its slot bindings by CCPP standard name, the host that calls it each step, and the GFS state (moist mass fractions) handed over from the column route and back |
| `woof.core.gfs_radiation`, `gfs_radiation_inputs` | GFS_rrtmgp_setup, GFS_rad_time_vary, GFS_rrtmgp_pre, GFS_radiation_surface, GFS_rrtmgp_cloud_mp, GFS_rrtmgp_cloud_overlap, rrtmgp_aerosol_optics (MERRA-2 climatology, GOCART optics), rrtmgp_sw_main and rrtmgp_lw_main (g112 / g128), GFS_radiation_post, dcyc2t3 |
| `woof.core.gfs_surface` | sfc_diff, the surface composites and generic interstitials, the two-pass loop control, sfc_diag, sfc_diag_post |
| `woof.ocean.nsst` | sfc_nst_pre, sfc_nst, sfc_nst_post |
| `woof.core.noahmp_gfs` | noahmpdrv (ccpp-physics' own Noah-MP, land model 2 with GFS v17's options), sfc_land |
| `woof.core.gfs_sice_ocean` | sfc_sice (three-layer sea ice), sfc_ocean |
| `woof.core.satmedmf` with `satmedmf_options = "gfs_v17"` | satmedmfvdifq with GFS v17's options and tracer layout |
| `woof.core.ugwpv1_gsldrag` | ugwpv1_gsldrag (GSL large-scale drag, blocking, turbulent form drag; UGWP v1 non-stationary drag), ugwpv1_gsldrag_post |
| `woof.core.gfs_photochem` | GFS_photochemistry (ozone 2015 scheme, stratospheric water vapour) with prognostic ozone |
| `woof.core.samf_ccpp`, `samf_shallow` | samfdeepcnv, samfshalcnv, their generic posts, cnvc90 |
| `woof.core.tempo_profile` with `tempo_profile = "gfs_v17"` | TEMPO v3.2.5 as GFS v17 calls it |
| `woof.core.gfs_mp_post` | GFS_MP_generic_post (TEMPO and Noah-MP branch), maximum_hourly_diagnostics |
| `woof.gfs_v17_start` | the suite's start fields: the GFS analysis on the mesh, Noah-MP's cold start (GFS_phys_time_vary's noahmp_init) |

Each scheme can be used alone as its module documents; numerics follow the engine's mode (strict or fast), and
several take `precision = "single"` as an opt-in.

### TEMPO in fast numerics

With `tempo_profile = "gfs_v17"` and fast numerics, TEMPO runs as one fused single-precision kernel
(`woof.core.tempo_gfs_fast`) with TEMPO's own depletion limiters, as GFS v17 runs TEMPO. `WOOF_TEMPO_GFS_FAST=0`
keeps the unfused single-precision column; `tempo_rain_snow_limiter = "closed"` selects woof's closed limiters,
which are the fast default of every other TEMPO configuration. Strict numerics runs the double-precision column with
TEMPO's limiters and matches NOAA's Fortran bit for bit. Against that Fortran, after one 360 s call on three sets of
2,048 real 60 km columns (x1.163842, 55 levels; gpuwm 3.0.8 on a 24 GB card of compute capability 8.9, where the
strict column matches every output bit for bit), the fast default's binary32 kernel gives 6 %, 2 % and 4 % less
surface rain in total, on a few deep columns; the median raining column agrees to four digits. Most of that is not single precision. TEMPO's
semi-Lagrangian rain sedimentation gives a level it has just emptied a fall speed of its own, or none, by a
comparison at the level's floor value, and rounding decides that comparison in the Fortran too: the double-precision
column with its rain nudged by one part in 10^12 gives totals from 4 % below to 2 % above the Fortran's (six nudges
a set; means 0.988, 0.995 and 1.001 of the Fortran's). The fast kernel with its rain nudged by one part in 10^6
averages 0.978, 0.986 and 0.978. Where rain evaporated at such a level TEMPO's comparison is decided by the
evaporation, not by rounding, and the fast kernel computes that case as the double-precision column does.
woof hex's `docs/gfs-v17.md` gives the other species.

`WOOF_FWD_SPEED=1` (experimental, opt-in, fast numerics only) runs the group's forward faster: the binary32 pool,
fused binary32 kernels for the non-radiation schemes and a binary32 RRTMGP (sub-switches `WOOF_GFS_V17_FP32_POOL`,
`WOOF_GFS_V17_FAST_FORWARD`, `GPUWM_RRTMGP_FAST_FLOAT`; woof hex adds its own dycore and output parts). It changes
values. It runs only on the shapes it admits, global 60 km (x1.163842, 55 levels) on one card, global 30 km
(x1.655362, 55 levels) on two and global 15 km (x1.2621442, 55 levels) on four, without local time stepping; other shapes, and strict numerics with the switch
or any sub-switch, are refused by name. With it unset, a 60 km run writes the same 14 files byte for byte and a
30 km two-card run the same 3 files. Measured on 96 GB cards: 60 km on one card over 24 h, 3.29 s per forecast hour
cold and 3.22 warm, card peak 44,025 MiB; 30 km on two cards over 2 h, 16.34 s per forecast hour against 26.01 with
the switch unset, 64,826 against 83,479 MiB a card.

`WOOF_GFS_V17_FP32_POOL=1` (experimental, opt-in, fast numerics only) holds the group's state in binary32: it
changes values and lowers card memory.

## Data

No file of NOAA's GFS fix set is inside a woof wheel. The files the group reads are listed with their NOAA URL,
size and sha256 in `woof/data/gfs_v17/radiation_fix_manifest.v1.json`, fetched from NOAA's public bucket
(`https://noaa-nws-global-pds.s3.amazonaws.com/fix/`) at first use into `~/.cache/woof/gfs_v17/`, and checked
before use.

| Files | NOAA folder | Size |
|---|---|---|
| `rrtmgp-data-lw-g128-210809.nc`, `rrtmgp-data-sw-g112-210809.nc`, `rrtmgp-cloud-optics-coeffs-lw.nc`, `rrtmgp-cloud-optics-coeffs-sw.nc` | `fix/am/20220805` | 23.9 MB |
| `global_solarconstant_noaa_an.txt`, `co2dat_4a/global_co2monthlycyc1976_2009.txt`, `co2dat_4a/global_co2historicaldata_YYYY.txt` | `fix/am/20220805` | under 0.3 MB |
| `optics_BC.v1_3.dat`, `optics_DU.v15_3.dat`, `optics_OC.v1_3.dat`, `optics_SS.v3_3.dat`, `optics_SU.v1_3.dat` | `fix/lut/20220805` | 1.5 MB |
| `merra2.aerclim.2003-2014.mMM.nc`, the two months around the start | `fix/aer/20220805` | 1.02 GB each |
| `ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77`, `global_h2o_pltc.f77` | `fix/am/20220805` | 1.9 MB |

- `WOOF_GFS_RADIATION_DATA=DIR` reads a local copy instead (the same file names); `WOOF_OFFLINE=1` never fetches.
- `python -m woof.core.gfs_radiation_fix --status` says what is present; `--stage --months M1 M2` fetches it all
  ahead of time.
- A missing or damaged file stops the run before it starts, naming the file, its URL and the folder looked in.

## Derivatives

`woof adjoint-test --suite gfs_v17` lists which pieces of a `gfs_v17` step have a tangent-linear and adjoint
twin (the physics group's slots, the radiation group, TEMPO and the slots after it, the hand-over into the GFS state
and back; with woof hex installed also its SA-TKE-EDMF twin and the coupling to the dynamics) and refuses the rest
by name. `--columns POOL` runs the gates of every physics-slot twin on the columns of a saved GFS pool, phase one
(the surface loop twice) and phase two's microphysics on the state phase one hands it (tangent-linear against centred
finite differences of the real forward, and the dot test in two forms: the sum-of-squares pair and an independent
pair, each at 1e-12), then the dot test of the composed step, and exits 1 naming each twin that fails and each record
the installed step expects that the report lacks. The pieces outside the physics group (the radiation group, the
hand-over into the GFS state and back, the dynamics) are not gated on a column pool: the door names them and exits 5,
never 0.
Each twin is generated from the forward source or pinned to it by sha256; a twin whose forward changed is refused by
name (`forward pin stale`). These are column checks: no forecast-level `gfs_v17` derivative is offered, and the
regional doors (`woof adjoint-test CASE`, `woof sensitivity`) refuse `physics_order` other than `wrf` by name. The
per-scheme numbers and their limits are in woof hex's `docs/gfs-v17.md`.
Known limit in this release: the adjoint of the after-microphysics precipitation hand-over fails an independent-pair
transpose check on the forecast window (at steps one and two; its matched pair passes), so a sensitivity that passes
through precipitation hand-over is not verified to the transpose bar.

## Licences

ccpp-physics is "Copyright 2017, NOAA, UCAR/NCAR CU/CIRES" under the Apache License, Version 2.0; TEMPO is
NCAR/TEMPO under the same licence; RTE+RRTMGP is BSD-3-Clause. Their notices are in `NOTICE` and `licenses/`. The
suite's call order and namelist values are configuration facts: no file of ufsatm or of the global workflow is
copied. NOAA's fix files are fetched from NOAA, not redistributed; NOAA asks that its data be credited, and its use
here implies no endorsement by or affiliation with NOAA. The MERRA-2 aerosol climatology derives from NASA GMAO's
MERRA-2 reanalysis.
