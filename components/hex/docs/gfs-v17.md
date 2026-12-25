# GFS v17 physics: the `gfs_v17` suite

`gfs_v17` runs NOAA's GFS v17 physics on the hex engine's MPAS dynamics. From 0.7.5 it is the default for a plain
`woof hex global` run (and from 0.7.12 for a plain `woof hex mesh-plan --global-mesh` run) from every init source that has a `gfs_v17` start ("Starting from other init sources",
below): a run that names no suite, namelist or physics option and takes a row whose physics names no overrides. The
first line of such a run says so and names the mesh's earlier default suite as the way back. A source with no
`gfs_v17` start (regional sources), the generated `earth2-*` rows (their start is experimental and runs when named:
the model's atmosphere on ERA5's surface and soil of the inference cycle, `woof/hex/gfs_v17_rows/earth2.py`) and a run
with local time stepping keep the mesh's earlier default, and the first line says why. Naming a suite (`--physics-suite NAME`) always wins.
Other doors (`forecast`, `regional`, `moving`) run gfs_v17 only when it is named.

## Running it

**Running it.** From the global door it is the default; naming it does the same:

```
woof fetch-geog      # once per machine: the geography the static stage reads (see the installation guide)
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 6 --work-dir global60 \
    --physics-suite gfs_v17 --radiation-seconds 3600
```

The global door builds the mesh and initial conditions, runs the forecast and renders maps under the work directory. The suite sets hourly radiation itself; `--radiation-seconds` names another interval, taken to the nearest whole number of time steps. For another grid and its initial conditions, pass `--physics-suite gfs_v17` directly to the forecast door. [Global workflow and file layout](global-door.md)

- **Rows:** `global-120km` (x1.40962), `global-60km` (x1.163842), `global-30km` (x1.655362) and `global-15km`
  (x1.2621442) take the suite the same way; 60 km is the shape this release was measured at, 120 km is the quick one.
- **Step:** the mesh's own step that divides the hourly radiation: 720 s at 120 km, 360 s at 60 km, 180 s at 30 km,
  90 s at 15 km. TEMPO is called once a step with its own semi-Lagrangian sedimentation, as GFS v17 runs it.
- **Levels:** 55 by default; `--vertical-spec gfs-v17-l127` on the global door gives GFS v17's 127 layers ("Levels",
  below).
- **History:** the ordinary history and, beside it, a GFS-format stream (`gfs-sfcf.<valid>.nc`: GFS names, units and
  time operations, buckets emptied every `WOOF_HEX_GFS_FHZERO` hours, default 1; `WOOF_HEX_GFS_HISTORY=0` leaves it
  out). The map door draws both. A run on several ranks writes the GFS-format stream too: each rank folds its own
  cells and the forecast process writes each file from every rank's rows (since 0.7.4; a resumed run on several
  ranks continues the averages, extremes and bucket amounts its rank checkpoints carry). The surface state both
  streams carry is the GFS physics' own at every frame, 0 h included: snow, the soil layers and the sea-ice
  concentration (`xice`, and `icec` and the ice class of `land` in `gfs-sfcf`), from any start source. The ordinary
  history also has the physics' own friction velocity and roughness (`ust`, `znt`), snow cover, leaf area, canopy
  water and ground heat flux (`snowc`, `lai`, `canwat`, `grdflx`, the last positive into the soil; from the first step
  on), the water that has left the land since the start, over the ground and at the bottom of the soil (`sfcrunoff`,
  `udrunoff`, mm; `ssrun_acc` and `watr_acc` in `gfs-sfcf`), and the vegetation the run steps on (`ivgtyp`, `vegfra`, `shdmin`, `shdmax`, in per cent), since 0.8.0.
  Every frame carries the init's water mask `xland` (1 land, 2 water) and the sea-surface temperature `sst` as
  MPAS-A writes it, 0 K over land (since 0.7.6), so the map door adds the sea-surface temperature map to a view
  over open sea and draws it over water only, as on the MPAS physics rows; a coupled-ocean run's `sst` is the
  ocean's over water and 0 K over land.
- **Numerics:** the default fast numerics; strict numerics is the proof mode the comparisons with NOAA's Fortran
  below used.

### Choose a mesh and cards

| Global mesh | Default run (binary32 state), 55 levels | Binary64 state (`WOOF_HEX_FAST_DEFAULT=0`) and other configurations |
|---|---|---|
| 120 km, 40,962 cells | One 24 GB card: plain 6 h runs of 5 Dec 2026 held 11,734 to 11,920 MiB, and the door asks 13,112 MiB free. | One 32 GB card, also for the 127-level grid. |
| 60 km, 163,842 cells | One 32 GB card: two 24 h runs held 28,262 and 28,306 MiB. Since 0.8.0 the door asks 28,877 MiB free (31,600 before), so a display on the same card is no obstacle. | One 96 GB card, also for 127 levels. A 48 GB card is projected for 55 levels from the measured peak. |
| 30 km, 655,362 cells | Two 96 GB cards on one host, one rank per card | Two or three 96 GB cards on one host. A single one cannot hold the binary64 state. |
| 15 km, 2,621,442 cells | Four 96 GB cards on one host, one rank per card. A 6 h run from GFS 23 Dec 2026 12Z held at most 91,805 to 92,253 of 97,887 MiB on its cards, took 1.7 s a step of 90 s, and held up to 348 GB of the machine's main memory while it wrote an output time (about 250 GB between them). | Plan for eight 96 GB cards on one host. The admission estimate rules out six; eight is a sizing estimate from the door's pricing, and no 15 km run of the binary64 state has completed. |

### Forward-speed mode

Fast mode is admitted on these shapes. Each `gfs_v17` shape uses 55 levels and a uniform time step.

Known issue with gpuwm 3.0.14 and 3.0.15, partly corrected in gpuwm 3.0.16: `gfs_v17` runs hot over dry-season afternoon land, in the binary32 default and in the binary64 state (`WOOF_HEX_GFS_V17_FAST_DEFAULT=0`) alike. On a 60 km run (x1.163842, 55 levels) from GFS 2026-12-08 12Z, at 16Z the 2 m temperature reached 42.5 C at 13.5 S 43.2 W (north-east Brazil), against 38.1 C in NOAA's GFS 4 h forecast from the same analysis; at the station cells it read 45.1 C at Teresina (38 C observed) and 42.7 C at Imperatriz (31 C observed), and the skin reached 84 C at 16.3 S 43.8 W. The cause is in NOAA's land code itself, not in the port: Noah-MP's Jarvis canopy resistance is handed the leaf temperature where it asks for the air temperature, so transpiration closes once the leaf passes about 323 K, and its thermal roughness over short vegetation lacks the vegetation damping NOAA's `sfc_diff.f` applies to the same formula. NOAA's own compiled Fortran gives the same skin on the same columns.

gpuwm 3.0.16 corrects the first, on by default in fast numerics: the canopy resistance takes the lowest-level air temperature. The thermal roughness stays as NOAA wrote it, because with the damping the 2 m temperature over all land was further from the stations at 4 h and 6 h, by day and by night. `WOOF_GFS_V17_LAND_HEAT=0` or `--numerics strict` runs NOAA's code as written, and a run receipt records the switch when it is set. On the 60 km run above, the corrected land against the code as written, 4 h in (16Z): at 19 stations of north-east Brazil the 2 m temperature error falls from +3.2 to +2.4 K (mean absolute error 3.41 to 2.67 K; NOAA's GFS +0.1 K), and Teresina goes from 45.1 to 40.3 C. Over 11,539 daytime land cells the 2 m temperature comes closer to NOAA's GFS (rms 2.12 to 1.92 K) and the mean latent heat rises from 113 to 136 W/m2. The skin passes 65 C on 16 of those cells, where 77 did as written; the hottest is 78.5 C, not 86.4 C. The winter United States by day is unchanged (6 h in, +0.47 K against +0.46 K at 2,016 stations; GFS +0.41 K). Not cured by it: inland north-east Brazil is still warm, and at 13.5 S 43.2 W the 2 m temperature rises from 42.5 to 44.0 C (NOAA's GFS 38.0 C). Measured on this case only.

gpuwm 3.1.0 corrects the rest of what was found. NOAA's Noah-MP table gives woody savanna the stomatal resistance of dry shrubland and lets both savannas' leaf area fall to a mid-latitude winter's, so they stopped evaporating; and it takes the lowest level's wind alone as the wind that carries heat off the ground, so calm 60 km cells in full sun overheated. Forecasts now take the values GFS's Noah land model holds for the savannas and add the wind of thermals over hot ground ([woof's docs/gfs-v17.md](https://github.com/recastsystems/arwen/blob/main/docs/gfs-v17.md) has both). Three dry-season days at 60 km, the 2 m temperature of daytime savanna cells minus NOAA's GFS, 3.0.19 against 3.1.0: 8 Dec 2026 +1.3 to +0.4 K (3 h in), 1 Oct 2025 +0.9 to -0.3 K (10 h), 5 May 2025 +1.4 to 0.0 K (10 h); savanna cells more than 5 K above GFS fall from 166 to 26 and from 127 to 14. Against stations of southern Africa ten hours in, the mean absolute error falls from 2.39 to 2.00 K on 1 Oct 2025 (GFS 1.84 K) and from 1.75 to 1.33 K on 5 May 2025 (GFS 1.38 K). `WOOF_GFS_V17_LAND_HEAT=0` and strict numerics keep NOAA's code and table.

- `gfs_v17` 60 km (x1.163842) on one card.
- `gfs_v17` 30 km (x1.655362) on two cards of one host (`--devices 0,1`).
- `gfs_v17` 15 km (x1.2621442) on four cards of one host (`--devices 0,1,2,3`).
- `hrrrv5` at 59 levels on two regional meshes: the 59,419-cell California mesh (3 km over Los Angeles to 6.8 km) on one card, and the 2,341,818-cell CONUS 3 km mesh on eight cards of one host.

From 0.7.6 a plain `gfs_v17` run takes this fast path by default: the binary32 GFS pool, fast forward physics, the binary32 boundary layer and convection columns, dynamics kernels and history I/O, as `GPUWM_FWD_SPEED=1` does (docs/fast-mode.md). Since 0.8.0 it also takes the parts that move values in the table below, which 0.7.6 to 0.7.13 kept off unless named. Its first line says "binary32, the gfs_v17 default". `WOOF_HEX_GFS_V17_FAST_DEFAULT=0` runs the binary64 state, the default of 0.7.5 and the same bytes as before; `GPUWM_FWD_SPEED=0` and `--numerics strict` do too. Against the binary64 state on a 120 km 48 h run from GFS 2024-05-21 00Z, every global and band RMSE against GFS analyses (z500, t850, mean sea level pressure, 2 m temperature and humidity, 10 m wind) is within 0.03, and at 60 km from GFS 2026-12-08 12Z the two states agree to 0.1 K at the hottest land cells. The smaller-memory pool alone is available separately as `WOOF_GFS_V17_FP32_POOL=1`. In the table below "Default" is the binary64 state (`WOOF_HEX_GFS_V17_FAST_DEFAULT=0` since 0.7.6) and "Fast" the binary32 path, the default since 0.7.6.

These parts came later. Since 0.8.0 a plain run takes them; each has its own switch, which turns it on alone with `=1`
and keeps it off with `=0`, and strict numerics refuses each by name:

| Switch | What it does | What it moves (measured) |
|---|---|---|
| `WOOF_HEX_FAST_NATIVE_MATH` | CUDA's binary32 sin/cos/log/exp/pow in the MPAS physics carriers and the UGWP non-stationary drag, in place of the glibc-exact versions (whose kernels hold binary64 steps) | 3 km hrrrv5, Greenfield, GFS 2024-05-21 18Z, at 3 min: RMS 2.7e-4 K theta, 1.3e-4 K 2 m temperature, 1.2e-4 m/s 10 m wind, 0.015 Pa surface pressure. 120 km gfs_v17: nothing. |
| `WOOF_HEX_FAST_GFS_FOLD` | the gfs-sfcf averages, extremes and 10 m wind maximum folded in one binary32 kernel a step | 120 km gfs_v17, 6 h from GFS and IFS 4 Dec 2026 00Z: the averaged surface heat fluxes by about 1e-4 W/m2 (6.1e-5 to 1.22e-4 W/m2 across cards/frames), wind10m_max by 1.9e-6 m/s; history frames not at all, and checkpoints not at all for default 1 h buckets (`fhzero_hours=1.0`; mid-bucket checkpoints under `WOOF_HEX_GFS_FHZERO=6` hold binary32 sums). |
| `WOOF_HEX_MOVING_BUDGET_GPU` | the moving balance's column budgets and diagnostics on the card | the balanced columns in their last binary64 bits; the moving check's gates the same to three figures. |

From 0.7.3 the fast-mode guard refuses only strict numerics, with gpuwm 3.0.9 as with later engines (0.7.2 removed the list on the woof hex side; gpuwm 3.0.9 has a list of its own for `gfs_v17`, which woof hex 0.7.3 no longer lets stop a run). Other meshes, the 127-level grid, other rank counts, other suites and local time stepping run; the layouts above are the ones this release measured, and no number is given here for any other. With fast mode on, `WOOF_HEX_P2P_HALO=1` (experimental, off by default) sends a same-host multi-card run's halos straight from card to card (CUDA peer-to-peer IPC) instead of through shared host memory. Also with fast mode on, the `gfs_v17` start fields are kept in `~/.cache/gpuwm-hex/gfs-v17-start-cache/`, keyed by the sha256 of every input, and reused by a later run from the same inputs (`WOOF_HEX_GFS_V17_CACHE=0` turns that off; `WOOF_HEX_GFS_V17_CACHE=1` turns it on without fast mode). Strict arithmetic has a different numerical contract. The remaining combinations are outside the shapes admitted by this build. Leave the switch unset for other supported multi-card forecasts. On `woof hex regional`, the switch applies to the forecast stage; the contract stage's strict class mint and deck run without it.

### Wave-5 kernels (experimental, off by default)

`WOOF_HEX_FAST_WAVE5=1` replaces part of the fast dynamics and transport kernels of a global `gfs_v17` run: scalar-transport arithmetic the compiler may contract into fused multiply-adds, cells with up to 6 edges held in registers (10 slots before), a multiply by 1/12 for the third-order fluxes, `rho_edge` formed inside the potential-vorticity edge kernel with a packed (u, pv) pair for the momentum kernel, the physics preparation's wind reconstruction checked against its geometry once instead of in every lane, and, on several cards, the flux-corrected transport's edge flux held as two planes with the low-order one released before the scale exchange. It acts inside fast mode, which a plain `gfs_v17` run takes by default. Forecast values change at the level of binary32 rounding. A regional run, another physics suite, `--numerics strict` and a run with fast mode turned off refuse it by name. With it unset every kernel source and launch is the one this release runs without it.

Where the kernels only restructure, they give the words of the kernels they replace at the 60 km extent (`tests/test_fast_wave5_gpu.py`). No forecast time is claimed for them.

`WOOF_HEX_HISTORY_WRITER_NICE=N` (experimental, off by default; N from 1 to 19, Linux) runs both history writer processes, the native writer and the GFS-format writer, at batch scheduling and niceness N, set before their compression threads start, so that their compression yields a busy CPU to the forecast's own host threads. Its effect on the forecast's step time has not been measured. Unset or 0 leaves the writers at the forecast's priority. The files written are the same bytes either way.

### Cloud in the radiation at each layer's own fraction (experimental, off by default)

NOAA's code hands RRTMGP's cloud sampling (McICA) two random streams drawn from one seed, so the draw that decides the
overlap also decides the cloud: a layer of 50% cloud under cloud, at overlap 0.5, is radiated as cloudy on 75% of the
g-points. It also hands the sampling the grid-mean water, so a cloudy subcolumn of a layer of fraction f carries f times
the water of its cloud. A plain `gfs_v17` run keeps NOAA's code as written, the code graded against its Fortran
("How it was checked against NOAA's Fortran", below).

`WOOF_GFS_RRTMGP_W30=1` (WOOF 1.2.12 and later) radiates each layer at its own fraction: each g-point keeps its rank
with the overlap probability of the interface above the layer and draws a new one otherwise, from a counter-based
generator keyed by the same seeds. It divides the four water paths by the fraction, gives the top layer its cloud, and
in the shortwave combines cloud, rain and snow before one delta scaling. woof applies it to the binary32 radiation of a
default run and to the binary64 radiation alike, and refuses it under `--numerics strict` by name. Forecast values
change; woof's own page states that no skill has been measured with it. The run's receipt records the word with the
other speed and numerics switches. `WOOF_GFS_RRTMGP_W30=0` or unset keeps NOAA's sampling.

### Time per forecast hour

The following untraced runs reserved every card for the forecast (RESERVED-CARD). Each used the 21 May 2024 00 UTC cycle, 55 levels and NVIDIA RTX PRO 6000 Blackwell Server Edition cards (96 GB). Default used binary64 physics state and fast used binary32. The rate is the mean of the summed integration-step times per forecast hour over the hours shown. The runs wrote hourly history; the rates exclude output and initialization. [Run receipts and source digests](receipts/gfs-v17-global-timings.json)

| Mesh and time step | Cards | Kernel cache | Hours averaged | Default s/h | Fast s/h |
|---|---:|---|---|---:|---:|
| 60 km, 163,842 cells, 360 s | 1 | Cold | 2–24 | 7.26 | 3.29 |
| 60 km, 163,842 cells, 360 s | 1 | Warm | 2–24 | 6.74 | 3.22 |
| 30 km, 655,362 cells, 180 s | 2 | Cold | 2 only | 26.91 | 16.44 |
| 30 km, 655,362 cells, 180 s | 2 | Warm | 2–6 | 26.24 | 16.48 |

The 0.7.6 plain default (the binary32 fast path) on 60 km, 55 levels, 360 s, GFS 2026-12-08 12Z, one RTX PRO 6000 Blackwell Server Edition card (96 GB), gpuwm 3.0.13, the mean hourly sum of step times over hours 2 to 6 of a 6 h run with hourly history (writing the files is outside the step times, as in the table above): 3.39 s/h with a warm kernel cache (hours 3.33, 3.36, 3.36, 3.40 and 3.49; step 1 12.9 s). `GPUWM_FWD_SPEED=1` alone on the same case, cold cache: 3.31 s/h (step 1 179.2 s). The binary64 state (`WOOF_HEX_GFS_V17_FAST_DEFAULT=0`) on the same case and card class: 7.89 s/h over steps 2 to 30 of a 3 h run with a cold cache. Since 0.7.4 a step whose scalar vertical Courant number passes 1 moves its scalars in sub-steps; the table's fast runs came before that, and this case sub-steps its scalars three times from step 1.

On the table's own cycle, 21 May 2024 00 UTC, with the same mesh (60 km, 163,842 cells, 55 levels, 360 s), one RTX PRO 6000 Blackwell Server Edition card (96 GB), gpuwm 3.0.13 and a warm kernel cache, the mean hourly sum of step times over hours 2 to 6 of a 6 h run: the 0.7.6 plain default 3.27 s/h, the mean of two runs (3.280 and 3.262 s/h) whose history files are bit for bit equal; `GPUWM_FWD_SPEED=1` alone 3.273 s/h; the default with `WOOF_HEX_FAST_NATIVE_MATH=1` and `WOOF_HEX_FAST_GFS_FOLD=1` 3.385 s/h; the binary64 state (`WOOF_HEX_GFS_V17_FAST_DEFAULT=0`) 7.480 s/h. A run with the scalar sub-steps turned off ran 3.004 s/h; that is a timing only, not a setting this release offers: its values differ from the default's (2 m temperature by up to 11 K at 6 h). Step times leave out writing the history files.

The 60 km default runs used engine `fbf7a4d20d` and hex `0037af998`. The fast runs used engine `fc79a989c9` and hex `d21609d25`. The 30 km runs used engine `c8344a268a` and hex `4aae3584d` for both modes. The 30 km warm pair's receipts are [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-b30-def-warm.json) and [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-b30-fwd-warm.json). The timing table covers the 60 km shape and the 30 km two-card shape only. At 15 km the default binary64 state was refused at admission on four 96 GB cards. Known issue: on one machine, four-card 15 km runs with the binary32 state ended in a host reset three times while the host's other cards were busy, and completed with those cards idle; the cause is not yet found, and the forecast warns before such a run ([known issues](known-issues.md#memory-and-cards)).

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
| 60 km x1.163842, 55 levels, 360 s | binary32 | one 32 GB card | 24 h twice (GFS 4 and 11 Dec 2026 00Z): 240 steps, 25 frames each, scalars sub-stepped (0.7.8) | 28,262 and 28,306 MiB | not read |
| 60 km x1.163842, 127 levels (`gfs-v17-l127`), 360 s | binary64 | one 96 GB card | 24 h: 240 steps, 25 frames, no non-finite value | 84,199 MiB | 17.87 s, 17.63 to 18.14 s (185.6 s) |

What a card holds, by memory class:

- **32 GB class:** 120 km at 55 levels and at 127 levels with the default state, and 60 km at 55 levels with the binary32
  state, which a plain run takes (fast numerics). 60 km asks 28,877 MiB free, where an idle card reads about 31,642; up
  to 0.7.13 it asked 31,600 and needed the card to itself. A run with less than 31,600 MiB free keeps 1,024 MiB of
  physics scratch in place of 3,747 and takes its columns in turns, which gives the same forecast; one with more keeps
  the large block. One hour (GFS 20 Dec 2026 12Z) with the small block and the array memory held to 26,500 MiB completed
  at 27,776 MiB; with the small block and with the large one all 234,784,972 values of the history were the same. A card
  with much more free is used further: the same hour held 29,742 and 31,960 MiB on a 96 GB card.
  `WOOF_FAST_ARENA_CAP_MIB` sets the block by hand, and the run is then asked the old figure. Two 24 h runs of 0.7.8
  completed on a 32 GB card, holding 28,262 MiB (GFS 4 Dec 2026 00Z) and 28,306 MiB (GFS 11 Dec 2026 00Z). The first is the start that ran out of memory twice on 0.7.5, after which 0.7.5 to
  0.7.7 refused a 32 GB card. With the binary64 state or strict numerics 60 km is still refused there, before the start.
  A mesh a little larger than the 60 km one asks that shape's 28,877 MiB plus the rise to the next measured size,
  about 0.115 MiB a column (0.7.12; 0.7.11 asked the whole curve plus the margin at one column more). A 60 km globe with
  a 1 x 1 degree 30 km box (164,098 cells) was asked 31,629.4 MiB by 0.7.12 and ran there through `mesh-plan --global-mesh
  --generate --run` (GFS 2026-12-18 00Z, 1 h): the forecast held 27,406 MiB and the whole command 26,331 MiB of host
  memory. The 60 km globe with the 30 km CONUS box (184,939 cells) asks 31,297.7 MiB (34,020.7 up to 0.7.13), so an
  idle 32 GB card holds it by its price; it has not been run on one.
- **24 GB class:** 60 km at 55 levels runs with what the card cannot hold in the machine's own
  memory, taken by itself on a card that could not hold it even empty (`--host-memory`, docs/manual/06-forecast.md):
  one hour on a 32 GB card held to 22,695 MiB free kept 6,182 MiB outside the card, wrote every history value equal to
  the run on the free card, and stepped in 0.537 s against 0.310 s.
- **48 GB class:** 60 km at 55 levels with the default state, by its measured peak (40,923 MiB); not run on such a card.
- **96 GB class:** 60 km at 127 levels (84,199 MiB at its peak); the door refuses a 32 GB card at that shape with
  either state.
- **30 km and 15 km** need several 96 GB cards ("Several cards", below): 30 km holds about 83 GB a card on two, 15 km up to
  97 GB (92,253 MiB) a card on four, and 15 km also needs 350 GB of main memory.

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

The binary32 default ran at 15 km on four ranks on four cards (6 h, GFS 23 Dec 2026 12Z).

Not measured: a resume on four ranks at 30 km, four ranks on four cards at 30 km, and a resume at 15 km. A run on several
ranks writes the GFS-format files from every rank's cells (0.7.4). A resume on several ranks starts in the same work directory (the door first waits for the earlier run's store follower to end) or
in another one: at 60 km on two ranks both wrote the straight run's 2 h history file (sha256-equal).

For example, to save a checkpoint halfway through a six-hour global forecast, then replay hours four through six, keep the cycle, mesh, rank layout and end hour the same in both commands. List CUDA device IDs as they appear to the process. Supply the full checkpoint path so the door can still find it after moving the previous forecast aside.

```sh
woof hex global --row global-30km --cycle 2024-05-21T00 --hours 6 \
    --devices 0,1 --work-dir run30 --physics-suite gfs_v17 \
    --checkpoint-hours 3
woof hex global --row global-30km --cycle 2024-05-21T00 --hours 6 \
    --devices 0,1 --work-dir run30 --physics-suite gfs_v17 \
    --restart-from "$PWD/run30/forecast/checkpoint.2024-05-21_03.00.00.pkl"
```

### Restart

A `gfs_v17` run stopped at a checkpoint and resumed continues bit for bit: its history and GFS-format files after the
resume equal, value for value, those of a run that went straight through (one card, GFS 2024-05-21 00Z; 60 km with
the binary32 state, 3 h against 1.5 h + resume + 1.5 h; 120 km, 3 h against 1.8 h + resume + 1.2 h, in strict
numerics, in fast numerics and with the binary32 state). The GFS-format stream's running averages, extremes and
bucket amounts continue across the resume. A checkpoint resumes on any count of cards, and a plain resume takes the
count that wrote it (0.8.0; one written before resumes on its own count only). It resumes with another time step too
(`--dt`, 0.8.0): the state, the held radiation, the land and the running averages go on, and the clock and the steps
between two radiation calls are counted again. Write a checkpoint at a history hour, then resume from it with the same
command:

```
woof hex global --row global-120km --cycle 2024-05-21T00 --hours 3 --work-dir "$PWD/RUN" \
    --physics-suite gfs_v17 --radiation-seconds 3600 \
    --checkpoint-hours 2
woof hex global --row global-120km --cycle 2024-05-21T00 --hours 3 --work-dir "$PWD/RUN" \
    --physics-suite gfs_v17 --radiation-seconds 3600 \
    --restart-from "$PWD/RUN/forecast/checkpoint.2024-05-21_02.00.00.pkl"
```

The checkpoint path is given whole (absolute): the door rewrites it when it moves the run aside. The hours before the
resume are linked back into `forecast/`, so the maps, the export and the scoring take the whole run. After a successful resume, compare the last hourly history in the new forecast directory with the file for the same valid time in the previous directory. On one rank this also applies to the GFS-format stream.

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
`WOOF_OFFLINE=1` never fetches. The missing files are downloaded side by side, with their size said first and a line
every few seconds on how far they are; `woof hex physics-resources fetch --cycle YYYY-MM-DDTHH` does it ahead of a
start, and `woof hex doctor` lists what is not here yet. `python -m woof.core.gfs_radiation_fix --stage --months M1 M2`
stages the radiation, photochemistry and aerosol files for a machine without internet. A missing or damaged file stops the start before a card is taken,
naming the file, its URL and the folder it looked in. No file of NOAA's fix set is inside a wheel.

### Starting from other init sources

gfs and gfs-rrfs hand the engine the GFS analysis itself (above). Every other source goes through one shared builder
(`woof.hex.gfs_v17_builder`, one row file per source under `woof/hex/gfs_v17_rows/`): the source's own surface, soil and
ozone are put into a surface file shaped like the GFS surface analysis, remapped by surface type, soil layers to
GFS's four by depth overlap, soil moisture moved to the same place between wilting point, field capacity and
saturation of the target Noah-MP soil type. What the source lacks comes only from the substitutes its row names, and
the run's first lines (`gfs_v17 start from <source>: ...`, also in `<physics-init>.gfs_v17_sources.json`) list every
one. GFS's fixed land fields (vegetation and soil types, green fraction, albedos, deep soil temperature), the NSST
profile and the surface diagnostics always come from the GFS surface analysis of the start time or up to 6 h before.
A start older than 22 Mar 2021 12Z takes them from the same month, day and hour of the nearest year NOAA's bucket
holds, with the NSST profile cold-started, and says which year.

| Source | Row file | Substitutes the row names |
|---|---|---|
| `ifs`, `ifs-0p1`, `ifs-gfs-top`, `ifs-ens` | `ecmwf.py` | ice concentration, ice thickness, canopy water, roughness from GFS; snow depth from IFS snow density; ozone climatology |
| `aifs`, `aifs-ens` | `ecmwf.py` | as IFS; below AIFS's two soil layers (0.28 m) the deepest is held down to 2 m; snow depth is AIFS snow water over GFS's own snow density |
| `aifs-ifs-soil`, `aifs-ens-ifs-soil` | `ecmwf.py` | as IFS, with IFS soil; snow depth as AIFS |
| `gefs` (one member or `--members`) | `gefs.py` | roughness from GFS; the member's own ozone |
| `icon` | `icon.py` | ice thickness, canopy water, roughness from GFS; ozone climatology; ICON's own soil type for the moisture scaling |
| `cfs`, `gfs-gdex` | `cfs_gdex.py` | canopy water, ice thickness, 2 m temperature and humidity, roughness from GFS, and snow depth from GFS where the file has no SNOD record; ozone climatology. CFS publishes SNOD over land only: snow water on water and sea ice takes GFS v17's sea-ice snow density (330 kg m-3), land snow water with zero depth GFS v17's Noah-MP cold-start rule (depth = snow water / 1000 kg m-3) |
| `era5`, `era5-cds` | `era5.py` | ice thickness, roughness from GFS; ERA5's own ozone |

Every row takes the ice surface temperature from the source's skin over ice, and every row but era5 (which gives its
own sea-surface temperature) the open-water foundation temperature from its skin over open water. Glaciers start as
in a gfs start from every source: GFS's glacier points (vegetation type 15) keep the GFS analysis's own snow water and
depth, and a source that stores its land ice as snow water (ERA5 and IFS put 10 m of water on every glacier point,
ICON's ice sheet carries its store as snow) has that store, and the part of it its 0.25 degree grid spreads onto the
land beside (more than 600 kg m-2 within 1 degree of its ice), left out, so GFS land that is not glacier takes the
nearest seasonal snow. The first lines count the glacier points and the points left out. Frozen-soil liquid
is Koren et al. (1999) where the source gives none (every row but gefs). Forecasts of a year before 2020
need gpuwm 3.0.11 (its CO2 tables for 1957-2019).

### Levels

- **55 levels** (the door's default MPAS grid at 60 km, lid near 11 hPa). With gpuwm 3.1.0 the radiation closes the
  column above the lid with four clear layers, ozone included, and the top layer keeps its temperature: -0.04 K over the
  globe in 6 h (60 km, GFS 8 Dec 2026 12Z). With 3.0.19 and earlier it warms, 0.8 K over the globe and 1.2 K in the
  tropics on the same forecast. `WOOF_GFS_V17_RAD_LID_LAYERS` sets another number of layers.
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
      --physics-suite gfs_v17 --radiation-seconds 3600
  ```

  The same words with `--row global-120km --hours 1` ran from a fresh install of this release's wheels (exit status
  0, 5 steps, 2 history and 2 GFS-format frames).

  Scalars on this grid (0.7.4): hex moves every scalar once per model step (MPAS-A's split transport; the dynamics take
  three sub-steps), so the scalars' vertical Courant number uses the whole 360 s step, and the 127-level grid's layers
  are about half as thick as the 55-level grid's. In 0.7.1 at 60 km that number passed 1 in 37 to 158 columns in every
  hourly frame and reached 4.71 (gpuwm 3.0.9 + woof hex 0.7.1, GFS 2024-05-21 00Z, frames to +28 h); the transport's
  limiter is monotone only at or under 1, and total ozone rose 142.5 DU in one hour in the column of that 4.71. A run of
  the same command had stopped at step 415 (+41.5 h) with a negative hydrometeor. Since 0.7.4 a step past 1 moves its
  scalars in ceil(C) sub-steps (at most 8) with the step's averaged fluxes; a step at or under 1 is unchanged. One card,
  or local time stepping, where each step class counts its own, and since 0.8.0 regions on one card and on several;
  `WOOF_HEX_SCALAR_SUBSTEP=0` turns it off. `--numerics strict` (the proof mode against native MPAS-A, which
  never sub-steps its scalars) leaves it off unless `WOOF_HEX_SCALAR_SUBSTEP=1` asks for it (0.7.6).

### Sea temperature and sea ice through the run

Since 0.8.0 dated surface records reach the GFS surface fields, and the global door gives a run longer than 24 hours the
records of a forecast by default ([which one](global-door.md#sea-temperature-and-sea-ice)). Up to 0.7.13 a `gfs_v17` run
kept the start's sea temperature and ice to its last hour; a series given to it was read, and its receipt said so, but
the GFS physics never saw it.

- **Sea temperature.** A GFS record holds the skin temperature, its daytime warm layer included, and NSST makes that layer
  itself. So a record moves the foundation temperature by the records' change over 24 hours, at the record nearest 06
  local solar time: each cell once a day, the first time a day after the start. A coast cell whose records swing by more
  than 5 K in a day holds land in its interpolation and stays as it is.
- **Sea ice.** The ice fraction follows the records' change. New ice starts 0.2 m thick at its freezing point (271.2 K);
  where the records lose the ice, water at that point is left.
- The receipt's `gfs_sea_records` lists every record used, with the cells moved and the ice formed and melted.

### Coupled ocean and sea ice (experimental, opt-in)

`WOOF_GFS_V17_OCEAN_GRID=<grid.npz>` couples a `gfs_v17` run to a three-dimensional tripolar ocean and
five-category sea ice: every `WOOF_GFS_V17_OCEAN_DT` seconds (default 720) the step's mean open-water and over-ice
fluxes (heat, fresh water, stress, downwelling radiation, snowfall) go to the ocean and the ice, and the ocean's
sea surface temperature, currents, ice fraction, ice thickness and snow on ice come back. Under NSST the ocean sets
the foundation temperature and NSST's skin layer stays on top (`WOOF_GFS_V17_OCEAN_MODE=nsst`, the default;
`direct` hands the ocean's top layer to the surface instead). Unset, nothing of it is loaded and the run is unchanged.

- **What it needs:** the gpuwm-global package (its `arwen_global.ocean_dyn` runs the ocean and the ice), which cannot
  share an environment with recast-woof: install `gpuwm-hex[ocean]` in an environment of its own and run it there,
  and a tripolar grid written by its `build_tripolar_grid` from ETOPO 2022 (the GFS v17-class quarter degree with
  75 levels by default; any `nx`, rows and level count it builds). Without either, the run stops by name.
- **Exchange:** first-order and conservative in total, with either grid the finer: a wet ocean cell takes the
  area-weighted mean of the mesh's water columns whose centres lie in it, and a water column the mean of the wet
  cells in it (or, where the ocean is coarser than the mesh, the cell it lies in).
- **Scope:** one card's whole globe (a run over several cards is refused); a coupled run cannot be resumed (its
  checkpoint is marked and a resume refused: the ocean and ice keep no checkpoint state); the ocean starts from the atmosphere's own sea surface
  temperature and ice with an analytic temperature and salinity profile below, not from an ocean analysis, so its
  first days are a spin-up; no tangent-linear or adjoint of the coupled step in this release.
- **Quarter degree on this door:** one run, not on this release's code (GFS 2024-05-21 00Z, gpuwm 3.0.9 with the
  3.0.10 coupler, woof hex 0.7.1, one 96 GB card, peak 86,134 MiB, 3 Dec 2026): in range through coupling 452 (90.4
  h); at coupling 453 the sea-surface salinity reached 1,383 psu and the ice 488 m at the Antarctic ice edge (63S
  172E, under a 946 hPa low), and at 91.1 h the run stopped on a non-finite ice step, by name, 52 minutes after launch
  (start-up included). woof global 0.5.1's implicit ice drag came after it and has not been run past 90 h here;
  woof's docs/gfs-v17.md prints the command at 72 h for that reason. For a longer quarter-degree coupled run use
  `--ocean-mode coupled` ([coupled-ocean.md](coupled-ocean.md)): at 60 km L55 with the quarter-degree, 75-level ocean
  and its 5-category sea ice it ran 10 days (960 couplings, GFS 2025-11-08 00Z) to the end with no non-finite value,
  at default and fast numerics, each on one 96 GB card (peak 85,735 MiB at default numerics; 0.7.6 and later).
- **Card memory, 1 degree:** a 1-degree ocean (30 levels, 270 x 360) beside the 60 km atmosphere (x1.163842, 55 levels, 360 s,
  `WOOF_GFS_V17_FP32_POOL=1`, GFS 2024-05-21 00Z) ran 6 h on one 32 GB card, 27,074 MiB at its peak (1 Dec 2026).
  The atmosphere alone asks 28,877 MiB at 60 km (the 32 GB class, above); the coupled run was not repeated on 0.7.8.
- **Checked from this release's wheels:** with `WOOF_GFS_V17_OCEAN_GRID` naming a file that is not there, a 120 km
  run stops at its first step naming the variable and the path ('no tripolar grid file there'). No coupled run was
  made from this release's wheels.

### Variable meshes, local time stepping and moving regions

What runs in this release:

| | Plain run | Evidence (GFS 3 Dec 2026 00Z, 3 h, one RTX PRO 6000) |
|---|---|---|
| Per-cell drag rows on a variable mesh | on | 60-15 km globe, 210,178 cells: runs to 3 h; a uniform 60 km mesh gives the same bytes as before |
| Shadow local time stepping (`--fullstep-local-timestep --fullstep-lts-mode shadow`) | runs | writes the fixed step's history byte for byte |
| Local time stepping (`--fullstep-local-timestep`) | runs when named, experimental | 192 to 3 km globe, 40,418 cells, GFS 19 May 2025 18Z, 6 h on an RTX 5090: no non-finite value, the same storm lines as the fixed step's run beside it, 16.5 s against 31.5 s per forecast hour on a shared card, 23,740 against 14,304 MiB held (before the classes shared the aerosol climatology); scored against MRMS on a 96 to 3 km zoom below |
| Moving region | runs when named, experimental | a 60 km region in a 240 km globe went through its two moves on this release; on an earlier build a 15 km region in a 60 km globe ran 3 h with 5 moves and no non-finite value |


- **Drag on a variable mesh.** GFS sets two gravity-wave drag settings by grid size (the C48 to C3072 rows of
  `woof.core.ugwpv1_gsldrag.GFS_RESOLUTION_LADDER`). On a mesh whose widest cell spacing is at least twice its
  narrowest (a 60-15 km globe, a zoom globe), each cell now takes the row of its own size instead of one row for the
  whole mesh's mean spacing. The run's receipt names the rows the mesh holds and how many columns each has. A
  quasi-uniform mesh (x1.40962 to x1.5898242) keeps its one row and runs the same kernels, byte for byte. The decision
  is made on the whole mesh, so every card, rank and class of a run agrees. Naming `knob_ugwp_tauamp` (or both drag
  knobs) in the drag settings keeps one value everywhere. The WOOF-route drag (the `gfs_v17_drag` physics override) does the same.
- **Local time stepping** (`--fullstep-local-timestep`). Each step class reads its own columns of the `gfs_v17`
  start, and the drag's whole-mesh setup is gathered from every class before the first step. The GFS-format history
  files (`gfs-sfcf`/`gfs-atmf`) are not written under local time stepping; the run says so in its first lines. MPAS
  history, products and maps are written as usual.
  Scored against MRMS on one case: the 96 to 3 km zoom globe centred on Iowa (102,914 cells, four step classes,
  GFS 21 May 2024 12Z, 24 h). Over the 3 km area (20,204 cells) it rains 9.87 mm where the fixed step rains 9.96 mm
  and MRMS 16.60 mm; the fractions skill score at 50 km is 0.882 against 0.907 at 5 mm and 0.612 against 0.634 at
  10 mm. The 3 km area's rain is grid-scale in both runs (9.97 and 10.07 mm grid-scale, 0.09 mm convective at 24 h).
  In the coarser cells, which take two to eight times the step, more of the rain comes from the convection scheme:
  cells of 36 km and more 0.85 mm grid-scale and 2.01 mm convective, against 2.29 and 1.36 mm with the fixed step.
  The 60 km globe with gfs_v17 on the fixed step moves its rain the same way when only the step changes (GFS
  19 Dec 2026 12Z, 12 h, global means): 0.48 mm grid-scale and 1.01 mm convective at a 144 s step, 0.92 and
  0.69 mm at 18 s. The coarser cells' split follows their longer step, as GFS physics' split does on any mesh;
  the class executor does not make it.
  Memory: the classes of one card read one copy of the radiation aerosol climatology (1,713 MiB) and share one
  scratch buffer, where each class had held its own (four copies on that mesh). The run held 29,292 MiB at
  its peak against 23,414 MiB for the fixed step (two hours of the same case, one card); the plan and the forecast's
  memory check ask for 29,708 MiB. CuPy's own pool held less (20,888 MiB against 22,187 MiB); the difference sits
  outside it. On the same mesh `arwen_mpas_column`'s pool held at most 16,198 MiB with local time stepping and
  16,962 MiB without (1 h).
- **Moving regions** (`woof hex moving case ... --physics-arg=--physics-suite=gfs_v17`). Each member's init records
  its own analysis and grid, so the member's own `gfs_v17` start is built for its mesh. At a move, the GFS physics
  state is carried to the new member one table row at a time (`woof.hex.moving_gfs_v17`): place-fixed fields come
  from the new member's own start; Noah-MP, the sea-surface (NSST) profile, sea ice, snow and each surface type's
  skin come from one matching donor column (never averaged); every level and tracer (ozone, the sub-grid TKE) is
  carried by area overlap with height interpolation; whole-number fields take the largest-overlap donor; the rest are
  area means, except that a field holding a fill value anywhere (a surface-type field where its type is absent) or
  named for one surface type (`..._over_land`, `..._over_water`, `..._over_ice`, the Noah-MP drag coefficients) takes
  the surface donor's column, and that donor must hold the new cell's GFS surface type. The move's receipt counts
  the fields in each row and the donors it replaced.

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
- The cold start puts the water table at 2.5 m (aquifer 4900 mm) on every land cell. GFS v17's groundwater
  (`iopt_run = 1`) then moves water between the 1-2 m soil layer and the aquifer until the layer's suction matches
  that table, so a start's deep soil moved in its first hours whatever its source (an `icon` start of 4 Dec 2026 00Z:
  land mean 0.340 to 0.385 in 6 h, the layers above under 0.001). The start door puts each land cell's water table
  where the start's own 1-2 m layer is in balance with it instead (no flux at the start; a table 2.005 to 27 m deep,
  the aquifer's range below the soil), and says so in its first lines and in the start receipt's `water_table`.
  Evergreen broadleaf forest keeps the 2.5 m where the balance is deeper, because its trees draw on water below the 2 m
  of soil the model has. On a 60 km globe of 8 December 2026 12Z the 1-2 m layer gains 0.011 of water in 6 h over land
  (0.004 outside that forest) against 0.053 with 2.5 m everywhere. The mean absolute error of 2 m temperature at hour 6
  is slightly larger with it: 1.38 K against 1.37 K at 2,283 stations in daylight, 2.82 K against 2.75 K at the 165 in
  South America (one start). The soil moisture itself is the analysis's. Strict numerics and `WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE=0` keep `noahmp_init`'s 2.5 m.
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
| `fhswr` | 3600.0 | the row's radiation_seconds 3600, the doors' default for this suite (`--radiation-seconds` overrides) | GFS default (GFS_typedefs) |
| `fhlwr` | 3600.0 | the row's radiation_seconds 3600, the doors' default for this suite (`--radiation-seconds` overrides) | GFS default (GFS_typedefs) |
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
| `tracers` | qv, qc, qr, qi, qs, qg, ni, nr, sgs_tke, o3mr; smoke, dust and sea salt after them with `--chemistry-config` ([aerosol transport](chemistry-transport.md)) | physics_order=gfs_v17_group: woof.core.gfs_state tracer table | UFS field table of its suite test |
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
tangent along that direction to 2.6e-7 at 60 km. The engine's `woof adjoint-test --suite gfs_v17 --columns` runs
this twin and TEMPO's slot twins on the pool's columns; it does not run the radiation group (`GFS_radiation`), the
hand-overs into and out of the GFS state or the dynamics coupling, which are checked by their own tests.

In the coupling to the dynamics, the interface TKE the boundary layer hands the convection and the host's binary64
temperature (theta times Exner) have a tangent and an adjoint generated from their forward kernels
(`tools/ad/gen_window_rules.py`, input pinned by sha256). Not every rule the window runs is generated: the
post-transport clamp (`clamp_wsm6_v841_f32`), the lagged microphysics heating (`add_lagged_diabatic_theta_v842_f32`)
and the five analytical rules of `mpas_special_ad.cu` (`prep_mass`, `couple_cells`, `recover_wsm6`,
`enforce_rw_endpoints`, `acoustic_prepare`) are written by hand; the clamp, the heating and `couple_cells` are
checked by unit tests of their tangent and reverse, the other four only through the window's own transpose in
`adjoint-test`.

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

In the derivative commands `sensitivity` turns these options on by itself for a window longer than 1 h
([which window gets what](hillclimb-investigate.md#the-adjoints-window)); otherwise they are chosen by environment. `WOOF_AD_STABILIZE=1`
turns on the SAMF, TEMPO and SA-TKE-EDMF holds with trajectory-only damping of the moist increments, and the commands
price its extra card memory (15 per cent more than the plain window); with an engine that has them,
`WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE=1` and `WOOF_AD_STAB_DRAG_HELD_ORO=1` add the Noah-MP and drag holds.
`--ad-preset damped` (`WOOF_AD_STAB_PRESET=6h`; `6h` was its word until 0.8.0) on a derivative command is the stabilisation with both of these holds and stronger damping, run over 2 steps and not shown over hours ([GFS v17 sensitivity](gfs-v17-sensitivity.md#damped-preset-experimental)).

`adjoint-test` says so in its verdict line, which begins `WOOF_AD_STABILIZE=1: the gradient is the derivative of the
held and damped model`. Its dot, squares-pair, species and zero checks are unchanged: they hold the stabilised adjoint
to the stabilised tangent. Its Taylor check cannot hold that gradient to the forward's own change, which is the exact
derivative's, so the command first runs the exact tangent of the same window along the same direction (one more
recorded forward and one more tangent). The exact slope over the stabilised one is the factor by which the
stabilisation moves the slope there; the forward's centred difference over the stabilised slope is judged in the band
of that factor within the usual bar, 0.01. A steady ratio inside the band, at three or more consecutive sizes over a
decade, prints `STABILISED AGREES` with the band, the factor and the ratios, and exits 0. A ratio outside the band is
still `FAIL`, exit 3. At 240 km over one step the factor is about 0.964, the band about 0.954 to 0.973, and the ratios
read 0.954 to 0.968. The band is set by each window: two steps with `WOOF_AD_STAB_LAGGED_RATE_SCALE=0.25` read 0.993
to 0.997.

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
