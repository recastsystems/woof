# GFS v17 physics: the `gfs_v17` suite (experimental, opt-in)

`gfs_v17` runs NOAA's GFS v17 physics on the hex engine's MPAS dynamics. It is experimental and off by default: no
other suite changes when it is not named.

## Running it

**Turning it on.** From the global door, the suite name is the switch:

```
woof fetch-geog      # once per machine: the geography the static stage reads (see the installation guide)
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 6 --work-dir global60 \
    --forecast-arg=--physics-suite=gfs_v17 --forecast-arg=--radiation-seconds=3600
```

The global door builds the mesh and initial conditions, runs the forecast and renders maps under the work directory. The suite sets hourly radiation itself. For another grid and its initial conditions, pass `--physics-suite gfs_v17` directly to the forecast door. [Global workflow and file layout](global-door.md)

- **Rows:** `global-120km` (x1.40962), `global-60km` (x1.163842), `global-30km` (x1.655362) and `global-15km`
  (x1.2621442) take the suite the same way; 60 km is the shape this release was measured at, 120 km is the quick one.
- **Step:** the mesh's own step that divides the hourly radiation: 720 s at 120 km, 360 s at 60 km, 180 s at 30 km,
  90 s at 15 km. TEMPO is called once a step with its own semi-Lagrangian sedimentation, as GFS v17 runs it.
- **Levels:** 55 by default; `--vertical-spec gfs-v17-l127` on the global door gives GFS v17's 127 layers ("Levels",
  below).
- **History:** the ordinary history and, beside it, a GFS-format stream (`gfs-sfcf.<valid>.nc`: GFS names, units and
  time operations, buckets emptied every `WOOF_HEX_GFS_FHZERO` hours, default 1; `WOOF_HEX_GFS_HISTORY=0` leaves it
  out). The map door draws both. The GFS-format stream is a one-card output in this release: a run on several ranks
  writes the ordinary history only and prints a line saying so.
- **Numerics:** the default fast numerics; strict numerics is the proof mode the comparisons with NOAA's Fortran
  below used.

### Choose a mesh and cards

| Global mesh | Default GFS state, 55 levels | Other configurations |
|---|---|---|
| 120 km, 40,962 cells | One 32 GB card | The 127-level grid also fits this class. |
| 60 km, 163,842 cells | One 96 GB card demonstrated. A 48 GB card is projected from the measured peak. | One 32 GB card with the binary32 physics pool, only with at least 30,548 MiB free (the largest whole-card peak of its runs there); the door refuses it with less. Use a 96 GB card for 127 levels with the default state. |
| 30 km, 655,362 cells | Two or three 96 GB cards on one host | One rank per card. A single 96 GB card cannot hold the default state. |
| 15 km, 2,621,442 cells | Plan for eight 96 GB cards on one host | The default-state admission estimate rules out six. Eight is a sizing estimate from the door's pricing; no 15 km run of the default state has completed. Fast mode (`GPUWM_FWD_SPEED=1`, binary32 state) is admitted on four 96 GB cards of one host. |

### Forward-speed mode

Fast mode is admitted on these shapes. Each `gfs_v17` shape uses 55 levels and a uniform time step.

- `gfs_v17` 60 km (x1.163842) on one card.
- `gfs_v17` 30 km (x1.655362) on two cards of one host (`--devices 0,1`).
- `gfs_v17` 15 km (x1.2621442) on four cards of one host (`--devices 0,1,2,3`).
- `hrrrv5` at 59 levels on two regional meshes: the 59,419-cell California mesh (3 km over Los Angeles to 6.8 km) on one card, and the 2,341,818-cell CONUS 3 km mesh on eight cards of one host.

Prefix the command with `GPUWM_FWD_SPEED=1`. This experimental switch selects the binary32 GFS pool, fast forward physics, dynamics kernels and history I/O. Forecast fields can change, including convective rainfall. Leave it unset for the normal forecast. The smaller-memory pool alone is available separately as `WOOF_GFS_V17_FP32_POOL=1`.

From 0.7.3 the fast-mode guard refuses only strict numerics, with gpuwm 3.0.9 as with later engines (0.7.2 removed the list on the woof hex side; gpuwm 3.0.9 has a list of its own for `gfs_v17`, which woof hex 0.7.3 no longer lets stop a run). Other meshes, the 127-level grid, other rank counts, other suites and local time stepping run; the layouts above are the ones this release measured, and no number is given here for any other. With fast mode on, `WOOF_HEX_P2P_HALO=1` (experimental, off by default) sends a same-host multi-card run's halos straight from card to card (CUDA peer-to-peer IPC) instead of through shared host memory. Also with fast mode on, the `gfs_v17` start fields are kept in `~/.cache/gpuwm-hex/gfs-v17-start-cache/`, keyed by the sha256 of every input, and reused by a later run from the same inputs (`WOOF_HEX_GFS_V17_CACHE=0` turns that off; `WOOF_HEX_GFS_V17_CACHE=1` turns it on without fast mode). Strict arithmetic has a different numerical contract. The remaining combinations are outside the shapes admitted by this build. Leave the switch unset for other supported multi-card forecasts. On `woof hex regional`, the switch applies to the forecast stage; the contract stage's strict class mint and deck run without it.

### Time per forecast hour

The following untraced runs reserved every card for the forecast (RESERVED-CARD). Each used the 21 May 2024 00 UTC cycle, 55 levels and NVIDIA RTX PRO 6000 Blackwell Server Edition cards (96 GB). Default used binary64 physics state and fast used binary32. The rate is the mean of the summed integration-step times per forecast hour over the hours shown. The runs wrote hourly history; the rates exclude output and initialization. [Run receipts and source digests](receipts/gfs-v17-global-timings.json)

| Mesh and time step | Cards | Kernel cache | Hours averaged | Default s/h | Fast s/h |
|---|---:|---|---|---:|---:|
| 60 km, 163,842 cells, 360 s | 1 | Cold | 2–24 | 7.26 | 3.29 |
| 60 km, 163,842 cells, 360 s | 1 | Warm | 2–24 | 6.74 | 3.22 |
| 30 km, 655,362 cells, 180 s | 2 | Cold | 2 only | 26.91 | 16.44 |
| 30 km, 655,362 cells, 180 s | 2 | Warm | 2–6 | 26.24 | 16.48 |

The 60 km default runs used engine `fbf7a4d20d` and hex `0037af998`. The fast runs used engine `fc79a989c9` and hex `d21609d25`. The 30 km runs used engine `c8344a268a` and hex `4aae3584d` for both modes. The 30 km warm pair's receipts are [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.7.3/tree/benchmarks/receipts/verification-30-b30-def-warm.json) and [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.7.3/tree/benchmarks/receipts/verification-30-b30-fwd-warm.json). The timing table covers the 60 km shape and the 30 km two-card shape only. At 15 km the default binary64 state was refused at admission on four 96 GB cards. Known issue: on one machine, four-card 15 km runs with the binary32 state ended in a host reset three times while the host's other cards were busy, and completed with those cards idle; the cause is not yet found.

### Cards, memory and time

The following historical runs document memory and numerical validation. Use the [reserved-card timing table](#time-per-forecast-hour) for release benchmarks.

Measured from the GFS 2024-05-21 00Z analysis with default numerics and the default binary64 GFS physics state unless
named, on the branches this release folds (the two rows with a time, woof hex 714dbf21f with woof c291d215e8).
"Card peak" is the whole card's memory as `nvidia-smi` reports it once a second (CUDA context and the allocator's pool
included). "Per forecast hour" is the median of the run's hourly integration times from the second hour on, with
their range; the first hour is longer because the kernels compile on first use.

| Mesh, levels, step | GFS state | Cards | Run | Card peak | Per forecast hour (first hour) |
|---|---|---|---|---|---|
| 120 km x1.40962, 55 levels, 720 s | binary64 | one 32 GB card | 3 h, then 1.8 h + resume + 1.2 h, strict numerics | 18,184 MiB (the run's processes) | not read |
| 120 km x1.40962, 127 levels (`gfs-v17-l127`), 720 s | binary64 | one 32 GB card | 24 h: 120 steps, 25 frames, no non-finite value | 29,146 MiB | not read |
| 60 km x1.163842, 55 levels, 360 s | binary64 | one 96 GB card | 6 h: 60 steps, 7 frames, no non-finite value | 40,923 MiB | 6.94 s, 6.82 to 7.07 s (189.0 s) |
| 60 km x1.163842, 55 levels, 360 s | binary32 | one 32 GB card | 3 h; 1.5 h resumed from its checkpoint; 6 h (three runs) | 26,668 to 29,922 MiB | not read |
| 60 km x1.163842, 55 levels, 150 s | binary32 | one 32 GB card | 6 h: 144 steps | 30,548 MiB | not read |
| 60 km x1.163842, 127 levels (`gfs-v17-l127`), 360 s | binary64 | one 96 GB card | 24 h: 240 steps, 25 frames, no non-finite value | 84,199 MiB | 17.87 s, 17.63 to 18.14 s (185.6 s) |

What a card holds, by memory class:

- **32 GB class:** 120 km at 55 levels and at 127 levels with the default state. 60 km at 55 levels only with
  `WOOF_GFS_V17_FP32_POOL=1` set in the environment of the command: the GFS physics state held in binary32
  (experimental, opt-in, fast numerics only; values change). The binary32 runs in the table had 31,642.6 MiB free on a
  card of 32,149.8 MiB and held at most 30,548 MiB of it; the door admits this shape on a card with at least
  30,548 MiB free and refuses a 32 GB card with less. The door refuses 60 km with the default state on a 32 GB
  card and names that switch. The switch ran from a fresh install of this release's wheels at 120 km (1 h, exit
  status 0).
- **48 GB class:** 60 km at 55 levels with the default state, by its measured peak (40,923 MiB); not run on such a card.
- **96 GB class:** 60 km at 127 levels (84,199 MiB at its peak); the door refuses a 32 GB card at that shape with
  either state.
- **30 km and 15 km** need several 96 GB cards ("Several cards", below): 30 km holds about 83 GB a card on two.

The door prices `gfs_v17` from runs like these and refuses, by name and before the forecast starts, a card too small
for the run, naming the switch or the card class that runs it.

### Several cards

`--devices 0,1,...` on the global door runs `gfs_v17` as one rank a listed card, all on one host (a card listed
twice holds two ranks). Measured on this release's code with the default binary64 state and fast numerics, GFS
2024-05-21 00Z, on 96 GB cards:

- **60 km** (x1.163842, 55 levels, 360 s), with every step's state compared in the run with a one-rank run's: two,
  three and four ranks on one card, and four ranks on four cards, each wrote the one-rank run's history value for
  value. Resumes from a 1 h checkpoint on two, three and four ranks wrote the straight run's 2 h history.
- **30 km** (x1.655362, 55 levels, 180 s), 6 h with a checkpoint at 3 h: two ranks on two cards, three ranks on three
  cards and four ranks on two cards ran to the end. One rank does not fit a 96 GB card at 30 km, so three and four
  ranks are compared with two: all seven hourly history files hold the same values (6,275,744,524 values, 0
  different). Resumes from the 3 h checkpoint on two and three ranks wrote the straight run's 4 to 6 h history files
  (sha256-equal).
- **One rank** is unchanged by the multi-rank code (6 files, 1,171,469,640 values, 0 different).

Not measured: a resume on four ranks at 30 km, four ranks on four cards at 30 km, the binary32 state on three or more
ranks, and 15 km. A run on several ranks writes no GFS-format files (one line in its output says so). A resume on
several ranks starts in the same work directory (the door first waits for the earlier run's store follower to end) or
in another one: at 60 km on two ranks both wrote the straight run's 2 h history file (sha256-equal).

For example, to save a checkpoint halfway through a six-hour global forecast, then replay hours four through six, keep the cycle, mesh, rank layout and end hour the same in both commands. List CUDA device IDs as they appear to the process. Supply the full checkpoint path so the door can still find it after moving the previous forecast aside.

```sh
woof hex global --row global-30km --cycle 2024-05-21T00 --hours 6 \
    --devices 0,1 --work-dir run30 --forecast-arg=--physics-suite=gfs_v17 \
    --forecast-arg=--checkpoint-hours=3
woof hex global --row global-30km --cycle 2024-05-21T00 --hours 6 \
    --devices 0,1 --work-dir run30 --forecast-arg=--physics-suite=gfs_v17 \
    --forecast-arg=--restart-from="$PWD/run30/forecast/checkpoint.2024-05-21_03.00.00.pkl"
```

### Restart

A `gfs_v17` run stopped at a checkpoint and resumed continues bit for bit: its history and GFS-format files after the
resume equal, value for value, those of a run that went straight through (one card, GFS 2024-05-21 00Z; 60 km with
the binary32 state, 3 h against 1.5 h + resume + 1.5 h; 120 km, 3 h against 1.8 h + resume + 1.2 h, in strict
numerics, in fast numerics and with the binary32 state). The GFS-format stream's running averages, extremes and
bucket amounts continue across the resume. Write a checkpoint at a history hour, then resume from it with the same
command:

```
woof hex global --row global-120km --cycle 2024-05-21T00 --hours 3 --work-dir "$PWD/RUN" \
    --forecast-arg=--physics-suite=gfs_v17 --forecast-arg=--radiation-seconds=3600 \
    --forecast-arg=--checkpoint-hours=2
woof hex global --row global-120km --cycle 2024-05-21T00 --hours 3 --work-dir "$PWD/RUN" \
    --forecast-arg=--physics-suite=gfs_v17 --forecast-arg=--radiation-seconds=3600 \
    --forecast-arg=--restart-from="$PWD/RUN/forecast/checkpoint.2024-05-21_02.00.00.pkl"
```

The checkpoint path is given whole (absolute): the door rewrites it when it moves the run aside. After a successful resume, compare the last hourly history in the new forecast directory with the file for the same valid time in the previous directory. On one rank this also applies to the GFS-format stream.

### Card families (compute capability)

`gfs_v17` forecasts were measured on cards of compute capability 12.0 (the 32 GB and 96 GB classes) on this release's
code, and the 60 km 127-level 24 h run was first made on a 10.0 card (179 GiB) on the branches this release folds. The
suite has no card-family gate of its own: like every hex forecast it runs on compute capability 7.5 and newer
(see the [installation guide](../README.md#install)), but no other family was measured with it. For the derivative commands see [GFS v17 sensitivity](gfs-v17-sensitivity.md).

### The start door and its data

The start is made by the ordinary init door plus one more file, `<physics-init>.gfs_v17.nc`: 141 fields of GFS
v17's surface and land state on the mesh (NSST, sea ice, soil, snow, vegetation, the 36 Noah-MP cold-start fields,
the drag's orographic statistics) and the prognostic ozone. The init stage builds this file on the card using the following inputs.

| Data | From | How it arrives |
|---|---|---|
| GFS analysis (`gfs.tHHz.pgrb2.0p25.f000`, `gfs.tHHz.sfcanl.nc`) | NOAA's public GFS bucket | fetched by the ordinary init door |
| Soil colour (`C768.mx025.soil_color.tile1-6.nc`) | NOAA's public GFS fix files (`fix/orog/20240917`) | fetched into the cache at first use, size and sha256 checked |
| Orographic statistics for the drag suite (large- and small-scale sets, `elvmax`) | built from the static geography on the mesh | built once per mesh, cached |
| RRTMGP k-distributions (`rrtmgp-data-lw-g128-210809.nc`, `rrtmgp-data-sw-g112-210809.nc`), cloud optics, solar constant, CO2 history, GOCART aerosol optics | NOAA's public GFS fix files (`fix/am/20220805`, `fix/lut/20220805`) | fetched into the cache at first use, size and sha256 checked |
| MERRA-2 aerosol climatology, the two months around the start (`merra2.aerclim.2003-2014.mMM.nc`, about 1 GB each) | NOAA's public GFS fix files (`fix/aer/20220805`) | fetched before the forecast takes a card |
| Ozone and water-vapour photochemistry forcing (`ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77`, `global_h2o_pltc.f77`) | NOAA's public GFS fix files (`fix/am/20220805`) | fetched into the cache at first use, size and sha256 checked |

The pinned list (file, URL, size, sha256) is `woof/data/gfs_v17/radiation_fix_manifest.v1.json` in woof. Files are
cached under `~/.cache/woof/gfs_v17/`; `WOOF_GFS_RADIATION_DATA=DIR` points at a local copy instead, and
`WOOF_OFFLINE=1` never fetches. `python -m woof.core.gfs_radiation_fix --stage --months M1 M2` stages everything
ahead of time for a machine without internet. A missing or damaged file stops the start before a card is taken,
naming the file, its URL and the folder it looked in. No file of NOAA's fix set is inside a wheel.

### Levels

- **55 levels** (the door's default MPAS grid at 60 km, lid near 11 hPa). Its top layer warms: in a 5-day 60 km run
  (GFS 2024-05-21 00Z, on the branches this release folds) the layer's mean potential temperature rose over the five
  days, most of it on the first, because the radiation sees an open lid there; the run stayed stable. That run's
  layer series was not kept, so no figure is given here.
- **127 levels to 79.3 km** (`--vertical-spec gfs-v17-l127` on the global door): GFS v17's layers as an MPAS height
  grid, hybrid up to 30 km, with the spec's own top sponge. `gfs_v17` on it ran 24 h at 60 km on the branches this
  release folds (woof hex 714dbf21f with woof c291d215e8; x1.163842, 360 s, GFS 2024-05-21 00Z, the binary64 state,
  one 96 GB card): 240 of 240 steps, no non-finite value in any field of its 25 hourly frames, 84,199 MiB at its peak
  (the whole card, once a second), hours 2 to 24 17.63 to 18.14 s each (median 17.87 s) and 185.6 s for the first; its
  maps at 12 h and 24 h were opened: clean. At 120 km (x1.40962, 720 s) it ran 24 h on one
  32 GB card, 29,146 MiB at its peak. The 60 km run needs the longwave guard this release carries: where the two top
  layers' pressures both fall under RRTMGP's lowest table pressure (cold high plateaus), the level temperature between
  them was 0/0 and the run stopped at hour 4. The door refuses a 32 GB card for 60 km on this grid, with or without
  the binary32 state.
  ```
  woof hex global --row global-60km --cycle 2024-05-21T00 --hours 24 --work-dir global60-l127 --vertical-spec gfs-v17-l127 \
      --forecast-arg=--physics-suite=gfs_v17 --forecast-arg=--radiation-seconds=3600
  ```

  The same words with `--row global-120km --hours 1` ran from a fresh install of this release's wheels (exit status
  0, 5 steps, 2 history and 2 GFS-format frames).

### Coupled ocean and sea ice (experimental, opt-in)

`WOOF_GFS_V17_OCEAN_GRID=<grid.npz>` couples a `gfs_v17` run to a three-dimensional tripolar ocean and
five-category sea ice: every `WOOF_GFS_V17_OCEAN_DT` seconds (default 720) the step's mean open-water and over-ice
fluxes (heat, fresh water, stress, downwelling radiation, snowfall) go to the ocean and the ice, and the ocean's
sea surface temperature, currents, ice fraction, ice thickness and snow on ice come back. Under NSST the ocean sets
the foundation temperature and NSST's skin layer stays on top (`WOOF_GFS_V17_OCEAN_MODE=nsst`, the default;
`direct` hands the ocean's top layer to the surface instead). Unset, nothing of it is loaded and the run is unchanged.

- **What it needs:** the woof global package beside woof (its `arwen_global.ocean_dyn` runs the ocean and the ice)
  and a tripolar grid written by its `build_tripolar_grid` from ETOPO 2022 (the GFS v17-class quarter degree with
  75 levels by default; any `nx`, rows and level count it builds). Without either, the run stops by name.
- **Exchange:** first-order and conservative in total, with either grid the finer: a wet ocean cell takes the
  area-weighted mean of the mesh's water columns whose centres lie in it, and a water column the mean of the wet
  cells in it (or, where the ocean is coarser than the mesh, the cell it lies in).
- **Scope:** one card's whole globe (a run over several cards is refused); a coupled run cannot be resumed (its
  checkpoint is marked and a resume refused: the ocean and ice keep no checkpoint state); the ocean starts from the atmosphere's own sea surface
  temperature and ice with an analytic temperature and salinity profile below, not from an ocean analysis, so its
  first days are a spin-up; no tangent-linear or adjoint of the coupled step in this release.
- **Card memory:** the quarter-degree ocean has not been run on this release's code, and no card memory is
  stated for it. A 1-degree ocean (30 levels, 270 x 360) beside the 60 km atmosphere (x1.163842, 55 levels, 360 s,
  `WOOF_GFS_V17_FP32_POOL=1`, GFS 2024-05-21 00Z) ran 6 h on one 32 GB card, 27,074 MiB at its peak. The door admits that
  atmosphere on a 32 GB card only with at least 30,548 MiB free.
- **Checked from this release's wheels:** with `WOOF_GFS_V17_OCEAN_GRID` naming a file that is not there, a 120 km
  run stops at its first step naming the variable and the path ('no tripolar grid file there'). No coupled run was
  made from this release's wheels.

## What it is

- **Schemes:** CUDA ports of ccpp-physics commit `8b1a00854f` (the ccpp-physics pin of ufsatm `88bf5f91`, 30 Nov
  2026), with TEMPO as the `v3.2.5` profile GFS v17 calls and RTE+RRTMGP `v1.9.3` for the radiation solvers.
- **Suite:** the schemes and call order of ufsatm's `suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml`, with the radiation group
  of `suite_FV3_GFS_v17_p8_rrtmgp.xml` (RRTMGP, not RRTMG). The operational GFS v17 configuration runs Thompson
  microphysics and RRTMG; `gfs_v17` is the TEMPO and RRTMGP configuration of the same suite family, not the
  operational one.
- **Order:** each model step calls the GFS physics group in GFS's order (`physics_order = "gfs_v17_group"`): the
  radiation group every 3600 s, the surface group with its two-pass loop, the boundary layer, the drag, the
  photochemistry and the convection. TEMPO runs after the dynamics, as MPAS in UFS runs its microphysics group.

| GFS group | Schemes |
|---|---|
| time_vary | GFS_time_vary_pre, GFS_rrtmgp_setup, GFS_rad_time_vary (McICA seeds), GFS_phys_time_vary (ozone and water-vapour forcing, MERRA-2 aerosol, cold starts) |
| radiation (every 3600 s) | GFS_rrtmgp_pre, GFS_radiation_surface, GFS_rrtmgp_cloud_mp, GFS_rrtmgp_cloud_overlap, rrtmgp_aerosol_optics, rrtmgp_sw_main, rrtmgp_lw_main, GFS_radiation_post |
| physics, before the surface loop | get_prs_fv3, GFS_suite_interstitial_1, GFS_surface_generic_pre, GFS_surface_composites_pre, dcyc2t3, GFS_surface_composites_inter, GFS_suite_interstitial_2 |
| surface loop, two passes | sfc_diff, GFS_surface_loop_control_part1, sfc_nst_pre, sfc_nst, sfc_nst_post, noahmpdrv, sfc_land, sfc_sice, GFS_surface_loop_control_part2 |
| physics, after the surface loop | GFS_surface_composites_post, sfc_diag, sfc_diag_post, GFS_surface_generic_post, GFS_PBL_generic_pre, satmedmfvdifq, GFS_PBL_generic_post, GFS_GWD_generic_pre, ugwpv1_gsldrag, ugwpv1_gsldrag_post, GFS_GWD_generic_post |
| physics, time-split | GFS_photochemistry, GFS_photochemistry_post, get_phi_fv3, GFS_suite_interstitial_3, samfdeepcnv, GFS_DCNV_generic_post, samfshalcnv, GFS_SCNV_generic_post, GFS_suite_interstitial_4, cnvc90 |
| microphysics, after the dynamics | mp_tempo (GFS v17's TEMPO settings), mp_tempo_post, GFS_MP_generic_post, maximum_hourly_diagnostics |
| stochastics | GFS_stochastics, GFS_physics_post (no stochastic scheme is on, so they leave the state as it is) |

## How it differs from GFS v17 in UFS

Each of these is also listed in the row (`differences_from_shaped_after`) and in every run's receipt.

- The dynamics are MPAS's, on an MPAS mesh, not FV3's. Each step hands the column state to the GFS physics (moist
  mass fractions, temperature, heights above the ground) and its tendencies back.
- `mp_tempo_condensation` (FV3's fast_physics group) is not called: MPAS in UFS has no fast_physics group.
- GFS_cloud_diagnostics (low, middle and high cloud cover; it changes no state) is not called.
- Radiation sees TEMPO's clouds through the Thompson branch of GFS_rrtmgp_cloud_mp, with TEMPO's effective radii:
  ccpp-physics `8b1a00854f` has no TEMPO branch there, and without one RRTMGP sees no cloud. SAMF's sub-grid
  convective cloud is smeared into the grid-mean cloud (`doGP_smearclds`), not handed to RRTMGP as its own optics.
- Noah-MP and NSST start cold from the GFS analysis (GFS_phys_time_vary's `noahmp_init`), not from a GFS restart.
- A `gfs_v17` run resumed from a checkpoint continues bit for bit ("Restart", above).
- Two settings are ours, not GFS v17's: `fhzero` 1 (hourly buckets for the hourly history; GFS v17 runs 6) and the
  55-level grid at 60 km (GFS v17 runs 127 layers, offered as `--vertical-spec gfs-v17-l127`).

## Settings

Every GFS v17 setting the suite uses is a value in the row's `gfs_v17_namelist` table
(`woof/hex/data/profiles/mpas-physics-suites.v1.json`), with its source and the engine word or slot that carries it.
This table is generated from that row. "CCPP SCM namelist" is `ccpp/physics_namelists/input_GFS_v17_p8_ugwpv1_tempo.nml`
of the CCPP single-column model (NCAR/ccpp-scm `23afadd400e5`, Apache-2.0), used where it is GFS v17's configuration; "GFS default" is the value
GFS takes when its namelist does not set the word; "global-workflow" is NOAA-EMC/global-workflow `be3c205`, GFS v17's
configuration; "UFS ... test" is a regression test of ufs-weather-model `f268a330` (its ufsatm pin is `88bf5f91`).
The row names the file and line of each value.

| Word | Value | Carried by | Source |
|---|---|---|---|
| `ccpp_suite` | FV3_GFS_v17_p8_ugwpv1_tempo + rrtmgp radiation group | physics_order=gfs_v17_group | suite file |
| `tend_opt_rad_scaler` | 2 | physics_order=gfs_v17_group | GFS default (GFS_typedefs) |
| `tend_opt_surface` | 2 | physics_order=gfs_v17_group | GFS default (GFS_typedefs) |
| `tend_opt_pbl` | 2 | physics_order=gfs_v17_group | GFS default (GFS_typedefs) |
| `tend_opt_gwd` | 3 | physics_order=gfs_v17_group | GFS default (GFS_typedefs) |
| `tend_opt_photochem` | 1 | oz_phys_2015=true, h2o_phys=true | GFS default (GFS_typedefs) |
| `tend_opt_deep_conv` | 1 | physics_order=gfs_v17_group | GFS default (GFS_typedefs) |
| `tend_opt_shal_conv` | 1 | physics_order=gfs_v17_group | GFS default (GFS_typedefs) |
| `tend_opt_mp` | 1 | phase two after the dycore (MPAS-in-UFS microphysics group) | GFS default (GFS_typedefs) |
| `fhswr` | 3600.0 | the row's radiation_seconds 3600, the doors' default for this suite (--radiation-seconds overrides) | GFS default (GFS_typedefs) |
| `fhlwr` | 3600.0 | the row's radiation_seconds 3600, the doors' default for this suite (--radiation-seconds overrides) | GFS default (GFS_typedefs) |
| `imp_physics` | 88 | mp_physics=900, tempo_profile=gfs_v17 | CCPP SCM namelist |
| `dt_inner` | 300.0 | tempo_profile=gfs_v17: the door's dt_inner is the model step unless --physics tempo_inner_seconds is given; at the 360 s step nint(360/300) = 1 call, the same as dt_inner 300 | global-workflow (the step, at most 300 s) |
| `sedi_semi` | true | tempo_profile=gfs_v17 (TEMPO's own semi-Lagrangian sedimentation) | CCPP SCM namelist |
| `decfl` | 10 | tempo_profile=gfs_v17 (TEMPO ignores the namelist decfl; its factor 10 is hard-coded) | CCPP SCM namelist |
| `ltaerosol` | false | tempo_profile=gfs_v17 (scalars qv qc qr qi qs qg ni nr: no nc, nwfa, nifa) | CCPP SCM namelist |
| `lthailaware` | false | tempo_profile=gfs_v17 (no ng, volg) | global-workflow; GFS default |
| `lradar` | false | tempo_profile=gfs_v17 | UFS MPAS GFS test (global-workflow: .true.; a diagnostic only) |
| `satmedmf` | true | bl_pbl_physics=901 | CCPP SCM namelist |
| `isatmedmf` | 1 | bl_pbl_physics=901, satmedmf_options=gfs_v17 | CCPP SCM namelist |
| `dspheat` | true | satmedmf_options=gfs_v17 | CCPP SCM namelist |
| `imfdeepcnv` | 2 | physics_order=gfs_v17_group: the samfdeepcnv and samfshalcnv slots | CCPP SCM namelist |
| `imfshalcnv` | 2 | physics_order=gfs_v17_group: the samfdeepcnv and samfshalcnv slots | CCPP SCM namelist |
| `shal_cnv` | true | physics_order=gfs_v17_group: the samfdeepcnv and samfshalcnv slots | CCPP SCM namelist |
| `trans_trac` | true | physics_order=gfs_v17_group: the samfdeepcnv and samfshalcnv slots | CCPP SCM namelist |
| `cnvcld` | true | physics_order=gfs_v17_group: the samfdeepcnv and samfshalcnv slots | CCPP SCM namelist |
| `progsigma` | false | physics_order=gfs_v17_group: the samfdeepcnv and samfshalcnv slots | UFS MPAS GFS test (global-workflow: .true.) |
| `ras` | false | no RAS (none in the engine) | CCPP SCM namelist |
| `do_ca` | false | no cellular automata (none in the engine) | CCPP SCM namelist |
| `lsm` | 2 | physics_order=gfs_v17_group: the noahmpdrv slot (lsm 2) | CCPP SCM namelist |
| `lsoil_lsm` | 4 | num_soil_layers=4 | CCPP SCM namelist |
| `iopt_dveg` | 4 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_crs` | 2 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_btr` | 1 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_run` | 1 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_sfc` | 3 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_trs` | 2 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_diag` | 2 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | global-workflow |
| `iopt_frz` | 1 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_inf` | 1 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_rad` | 3 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_alb` | 1 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_snf` | 4 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_tbot` | 2 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `iopt_stc` | 3 | physics_order=gfs_v17_group: the noahmpdrv slot (both surface passes) | CCPP SCM namelist |
| `sfclay_compute_flux` | false | not read: no scheme of this suite reads it | GFS default (GFS_typedefs) |
| `sfclay_compute_diag` | false | not read: no scheme of this suite reads it | GFS default (GFS_typedefs) |
| `redrag` | true | physics_order=gfs_v17_group: the GFS surface-loop slots (sfc_diff to sfc_diag_post) | CCPP SCM namelist |
| `lseaspray` | true | physics_order=gfs_v17_group: the GFS surface-loop slots (sfc_diff to sfc_diag_post) | CCPP SCM namelist |
| `frac_grid` | true | physics_order=gfs_v17_group: the GFS surface-loop slots (sfc_diff to sfc_diag_post) | CCPP SCM namelist |
| `min_seaice` | 0.15 | physics_order=gfs_v17_group: the GFS surface-loop slots (sfc_diff to sfc_diag_post) | global-workflow |
| `surface_loop_iterations` | 2 | physics_order=gfs_v17_group: the GFS surface-loop slots (sfc_diff to sfc_diag_post) | suite file |
| `nstf_name` | 2, 1, 0, 0, 0 | physics_order=gfs_v17_group: the sfc_nst slots | CCPP SCM namelist |
| `nst_anl` | true | physics_order=gfs_v17_group: the sfc_nst slots | CCPP SCM namelist |
| `gwd_opt` | 2 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot (gwd_opt 2) | CCPP SCM namelist |
| `do_ugwp_v1` | true | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `do_gsl_drag_ls_bl` | true | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `do_gsl_drag_ss` | false | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `do_gsl_drag_tofd` | true | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `do_gwd_opt_psl` | true | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `cdmbgwd` | 10.0, 3.5, 1.0, 1.0 | not read: GFS v17's drag runs drag_suite_psl (do_gwd_opt_psl), which never reads it | global-workflow, by resolution (C192 for the 60 km mesh) |
| `cnvgwd` | true | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_solver` | 2 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_source` | 1, 1, 0, 0 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_wvspec` | 1, 25, 25, 25 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_azdir` | 2, 4, 4, 4 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_version` | 1 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_palaunch` | 27500.0 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `knob_ugwp_orosolv` | pss-1986 | physics_order=gfs_v17_group: the ugwpv1_gsldrag slot | CCPP SCM namelist |
| `oz_phys` | false | off (oz_phys_2015 replaces it) | CCPP SCM namelist |
| `oz_phys_2015` | true | oz_phys_2015=true, h2o_phys=true | CCPP SCM namelist |
| `h2o_phys` | true | oz_phys_2015=true, h2o_phys=true | CCPP SCM namelist |
| `do_rrtmgp` | true | ra_lw_physics=4, ra_sw_physics=4 | UFS test of suite_FV3_GFS_v17_p8_rrtmgp |
| `rrtmgp_ngptslw` | 128 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `rrtmgp_ngptssw` | 112 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `rrtmgp_nbandslw` | 16 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `rrtmgp_nbandssw` | 14 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `dogp_lwscat` | true | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `isubc_sw` | 2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `isubc_lw` | 2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `iovr` | 3 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `iaer` | 1011 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `ialb` | 2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `iems` | 2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `ico2` | 2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `isol` | 2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `active_gases` | h2o_co2_o3_n2o_ch4_o2 | physics_order=gfs_v17_group: the GFS radiation group (every 3600 s) | CCPP SCM namelist |
| `tracers` | qv, qc, qr, qi, qs, qg, ni, nr, sgs_tke, o3mr | physics_order=gfs_v17_group: woof.core.gfs_state tracer table | UFS field table of its suite test |
| `levels_operations` | 127 | --vertical-spec gfs-v17-l127 (opt-in) | global-workflow (LEVS 128 interfaces) |
| `levels_default_60km` | 55 | door default L55 | our setting |
| `fhzero` | 1.0 | the GFS history stream (WOOF_HEX_GFS_FHZERO, default 1) | our setting: hourly buckets (GFS v17: 6) |
| `ldiag3d` | false | off (nothing to carry) | global-workflow |

## How it was checked against NOAA's Fortran

Reference: ccpp-physics `8b1a00854f` built unchanged with UFS's GNU flags in 64-bit reals (`-fdefault-real-8
-fdefault-double-8`), driven as GFS v17's physics step on 2,048 real columns of the 60 km mesh x1.163842 (55 levels;
GFS 2024-05-21 00Z start, step at 03 UTC; land, sea, sea ice, polar night, high terrain, tropical deep convection),
two consecutive steps. Our side: the bound slots of a `gfs_v17` step, with strict numerics, one card. "Bitwise" means
0 differing values in every field the slot writes; "to rounding" gives the largest relative difference.

| Slots | Result, each slot on the Fortran's own inputs |
|---|---|
| get_prs_fv3, interstitials 1 to 4, surface generic and composites, sfc_diag and its post, PBL and GWD generic pre/post, photochemistry and its post, get_phi_fv3, cnvc90 | bitwise |
| sfc_diff, NSST, sfc_sice, surface loop control (both passes) | bitwise |
| satmedmfvdifq (SA-TKE-EDMF) | bitwise |
| samfdeepcnv, GFS_DCNV_generic_post, samfshalcnv, GFS_SCNV_generic_post | bitwise, as one chain |
| dcyc2t3 | 25 of 29 fields bitwise, the rest within 4.4e-15 relative (the card's sin and cos) |
| noahmpdrv | 89 of 92 fields bitwise on the first pass, the rest within 2e-15 relative; 92 of 92 on the second |
| ugwpv1_gsldrag | 35 of 35 fields; winds within 6.5e-16 relative, on the start door's own orographic statistics |

Checked scheme by scheme against the same Fortran, outside the step comparison:

- **Radiation group** (2,048 real 60 km columns): longwave fluxes within 4e-14 relative, shortwave within 1e-11,
  heating within 2e-9 K/day; McICA seeds, gases, cloud fields and solar terms identical; the aerosol and surface
  inputs identical in every value except single-scattering terms within 2 units in the last place.
- **TEMPO with GFS v17's settings** (4,042 real 60 km columns, 55 levels, strict numerics, one card): 2,247,352 of
  2,247,352 values (16 fields) bitwise in each of four cases, model steps of 360 s (one TEMPO call of 360 s), 150 s
  (one call of 300 s), 720 s (two calls of 360 s) and 600 s (two calls of 300 s).
- **Start door's Noah-MP cold start** (every land cell of the 60 km and 15 km meshes): 37 of 38 fields bitwise, the
  last within one unit in the last place.

The whole step, chained and isolated, on five inputs (two physics steps, a radiation step and the two steps after it):
with strict numerics every bound slot matches as above, and so do the radiation group (19 of 19 fields), TEMPO's slot
(bitwise), GFS_MP_generic_post (48 of 48 fields), maximum_hourly_diagnostics (10 of 10) and GFS_stochastics (9 of 9).
Not compared: TEMPO's reflectivity (the reference computes none), the vegetation-perturbation magnitude (999 in the
Fortran, not written here) and `instantaneous_total_precipitation_advected_heat`. With the default
(fast) numerics several schemes run in single precision: carried through a whole step, the fast route differs from
the Fortran by up to about 2e-5 of the wind's scale and 2.5e-4 of moisture's, and Noah-MP's soil latent heat by up
to 5.5e-3 of its scale on two high-terrain columns. TEMPO runs by default as one fused single-precision kernel with
TEMPO's own depletion limiters, as GFS v17 runs TEMPO (`WOOF_TEMPO_GFS_FAST=0` keeps the unfused single-precision
column). After one 360 s step on three sets of the same columns, its means hold cloud water, ice and snow within 0.05 %
of the Fortran, graupel within 0.7 %, rain mass within 1.7 % and rain and ice number within 1 %; the frozen fraction
differs by more than 3 % of its scale on 16, 3 and 6 of the 2,048 columns. Surface rain is 8 %, 5 % and 6 % low, nearly
all of it on a few deep tropical columns where rain and melting snow fall through the melting layer: the median column
matches to 4 digits, and the double-precision column fed the same single-precision state is 6 %, 1.4 % and 1.4 % low.
Strict numerics matches the Fortran bit for bit. No claim is made about forecast skill.

## Sensitivity of a forecast

The experimental GFS v17 window takes its start from a global run. The four commands, their field-by-field checks and the meanings of their verdicts are in [GFS v17 sensitivity](gfs-v17-sensitivity.md). The scheme checks below test individual pieces of the physics. A whole-window result needs the receipt from that command.

### `gfs_v17` physics twins, scheme by scheme

Each twin is generated from the forward source the forecast runs and pinned to it by sha256; it refuses to build when
that source changes. Measured on real 60 km columns in 64-bit arithmetic on one card. "TL vs FD" compares the
tangent-linear with centred finite differences of the real forward (ratio, worst over the pairs judged; pairs on a
switch are counted apart); the dot test compares the tangent-linear with the adjoint. "Valid" is how well the exact
tangent predicts the real change over time for an increment of ordinary size, with the scheme alone. Cost is against
one forward call of the same scheme.

| Twin | In the door | TL vs FD | Dot test | Valid, scheme alone | Cost, TL / AD; tape |
|---|---|---|---|---|---|
| 11 bookkeeping slots (get_prs_fv3, interstitials 1 to 4, PBL and GWD generic pre/post, photochemistry post, get_phi_fv3) and the hand-over into the GFS state and back | yes | within 1.1e-11 of 1 (2,048 columns) | within 1.4e-15 | not measured alone | about 1x each |
| surface group: sfc_diff (both passes), composites, NSST, sfc_sice, sfc_diag and posts (14 slots) | yes | 1,398 of 1,399 judged pairs within 1e-6 of 1, worst 2.8e-6 (NSST); in the step, sfc_sice within 2.7e-3 | within 1.4e-15 | NSST skin temperature correlation 0.95 at 1 h, 0.94 at 3 h; ice temperature 0.97 to 1.00; NSST warm-layer internals not valid | 2.6x / 9.2x a step of the group |
| SA-TKE-EDMF (satmedmfvdifq), from hex's live tape | yes, when woof hex is installed | within 2.6e-7 of 1 for every input, the shortwave and longwave heating included (2,048 columns of a radiation step); columns where a trigger, a clamp or the tracer limiter sits on the trajectory are counted as switch columns | within 4.4e-16 | u, v, T correlation 0.96 to 0.99 at 1 h, 0.10 to 0.65 at 3 h | 2.9x / 186x on 2,048 columns with the `gfs_v17_tempo` options, 2.2 GB for the adjoint (one 32 GB card) |
| SAMF deep and shallow convection, cnvc90 | yes | within 7.9e-7 of 1 | 1.6e-15 | at increment size, not valid past one call (triggers change in 28 % of columns) | 2.2x / 97x to 129x |
| radiation group and dcyc2t3 | yes | 296 of 300 field pairs within 1e-6 of 1, worst 1.0000042 | 9.5e-15 (sum of squares); every input within 9e-12 | one call: clear-sky fluxes correlation 0.98 to 0.9999; all-sky shortwave not predicted (McICA draws new subcolumns) | not stated: no full-size measurement of this twin's cost |
| Noah-MP (noahmpdrv, sfc_land) | yes | 2,041 of 2,056 judged pairs within 1e-6 of 1, worst 1.0000083 | within 1.1e-14 | snow-free land: skin and soil temperature, fluxes correlation 0.88 to 0.99 at 1 h; snow and frozen soil: not valid past one call | 1.7x / 51x; 1.07 GB of tape a chunk |
| photochemistry (GFS_photochemistry) | yes | within 9.7e-8 of 1 | 3.1e-13 | ozone and moisture correlation 1.0000 at 1 h and 3 h | 5.3x the slot, TL and AD together |
| drag (ugwpv1_gsldrag: GSL large-scale drag, blocking, turbulent form drag, UGWP v1 non-stationary drag) | yes | within 1.05e-7 of 1 on 35,840 columns of a 60 km hour-12 state (ocean, sea ice, plains, mountains, and the precipitation band where rain feeds the non-stationary source); Taylor remainder at second order in 35,753 columns, the rest at limiter kinks; boundary-layer depth reaches it only through the blocking switch | 7.3e-16 | non-orographic winds correlation 0.60 to 0.95 at 1 h and 3 h; orographic tangent not valid beyond one step (correlation 0.19 or less) | 1.5x / 136x on 4,096 columns, 18.9 GB of tape (one 96 GB card) |
| TEMPO (GFS v17 profile) | yes | 125 of 154 resolved pairs within 1e-6; 29 rain-path pairs within 1.5e-3; 95 % of columns on a switch for some input | within 4.1e-16 of the summed terms | temperature correlation 0.98 at 1 h, 0.97 at 3 h; vapour 0.87, 0.86; rain and graupel not predicted | 23x / 26x on 4,480 columns (recording the tape 25x), up to 4.2 MB of tape a column (one 32 GB card) |

Through the door on a radiation step's state (2,048 real 60 km columns, 64-bit, strict), the bookkeeping, dcyc2t3,
photochemistry, cnvc90 and drag twins pass and every dot test is finite and within 4.3e-16. These do not pass there yet:
Noah-MP on the first surface pass (its tangent does not follow the forward on snow and canopy-water switches);
SAMF convection, none with respect to surface pressure; and NSST and sea ice on the second pass, just over the 1e-6 bar. The table's numbers above are
each scheme alone, on its own inputs.

SA-TKE-EDMF passes there: its tangent follows the forward through the radiative heating, the surface fluxes and
the tracers. Where a tracer is zero, or equal on two neighbouring levels, the scheme's tracer limiter and its column
mass fixer are not differentiable (a change of either sign leaves the branch the forecast took), and the twin
holds that branch; on a state with no such ties its Taylor remainder falls at second order in 2,010 of 2,048
columns.

The step after the microphysics (GFS_MP_generic_post and maximum_hourly_diagnostics, which hand TEMPO's surface
precipitation to the land surface of the next step) runs in the coupled step as in the forecast: the forecast's own
second step at 60 km (x1.163842, 55 levels, GFS 2024-05-21 00Z, 360 s steps, strict, 64-bit physics), replayed from
its checkpoints through the coupled step's code, gives the forecast's 8,028,258 values bit for bit. Its tangent and
adjoint are generated from the forecast's kernel; over a forecast window its adjoint fails an independent transpose
check while its matched pair passes, a limit stated in [GFS v17 sensitivity](gfs-v17-sensitivity.md). On three chunks of 8,192 columns of a 60 km window from the same
start, the generated kernels' values are the forward's bit for bit, the tangent is within 6.7e-10 of a centred
difference, the transpose holds to 3.1e-19 of the summed terms, and on the columns that sit on a switch of the step (a
surface at freezing, an hourly extreme equal to the current value, or a column that the difference's smallest step
carries across one) the tangent equals a one-sided difference. In a three-step window, scaling one step's
precipitation column by column changes the next step's soil moisture, canopy water, runoff and surface fluxes in the
tangent as in a centred difference of the forward: within 4e-5 of 1 at 60 km (2 to 7 land columns a field: little
rain falls on land in 18 minutes) and within 2e-6 at 120 km (7 to 21 columns a field); the adjoint agrees with the
tangent along that direction to 2.6e-7 at 60 km. `--columns` does not run this twin, nor the radiation group's,
TEMPO's or the dynamics coupling's, which are checked by their own tests.

**Held options (experimental, off by default).** Where the exact tangent is not a useful linear model over hours,
a named option holds the switching part along the forecast's own trajectory and differentiates the rest; the
tangent-linear and adjoint stay an exact transpose pair of that held model, which is no longer the exact derivative
of the code. Measured with the scheme alone over 3 h:

| Twin | Option | What is held | Valid with it |
|---|---|---|---|
| SA-TKE-EDMF | `options="gfs_v17_tempo_held_massflux"` | the eddy diffusivities and the updraught and downdraught mass fluxes | u 0.99, v 0.99, T 0.99, vapour 0.92 (correlation) |
| Noah-MP | `held_phase_change=True` | the frozen-soil liquid-water equilibrium | median 3 h amplitude 0.999 to 1.10 by field over the land columns (the exact tangent grows by 4,000 to 651,000) |
| TEMPO | `regularized=True` | the precipitation, collection and sedimentation processes; condensation stays live | temperature 0.994, vapour 0.982 (correlation) |
| drag | `held_orographic=True` | the orographic drag (large-scale, blocking, form drag); the non-orographic drag stays exact | as the non-orographic drag above |
| SAMF convection | `held_massflux=True` | the cloud-base mass flux | not yet measured over hours |

Limits a user must know:

- A twin differentiates the branch its trajectory took. Columns on a switch (a trigger, a phase change, a limiter)
  are where the tangent and the real change part ways; the table counts them.
- The exact tangents of the orographic drag, of SAMF convection at increment size, of Noah-MP over snow and frozen
  soil, and of TEMPO's rain and graupel do not predict the real change beyond one call. They are exact derivatives of
  the code, not useful linear models over hours; the held options above are the alternative.
- The adjoints of SA-TKE-EDMF, the drag suite and convection cost between about 97 and 186 forward calls (the
  radiation group's was not measured at full size) and need up to gigabytes of tape for a few thousand columns at 55 levels.

## Licences

The ported schemes are ccpp-physics (Apache-2.0, "Copyright 2017, NOAA, UCAR/NCAR CU/CIRES"), TEMPO (NCAR/TEMPO,
Apache-2.0) and RTE+RRTMGP (BSD-3-Clause); their notices ship in woof (`NOTICE`, `licenses/`). The suite's call
order and namelist values are configuration facts; no file of ufsatm or of the global workflow is copied. NOAA's GFS
fix files are fetched from NOAA's public bucket, not redistributed: NOAA asks that its data be credited, and that no
one imply NOAA endorses or is affiliated with a product that uses it or present altered data as NOAA's.
