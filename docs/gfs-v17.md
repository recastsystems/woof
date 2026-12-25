# GFS v17 physics on an MPAS mesh

The `gfs_v17` suite in woof hex runs GFS v17 physics on MPAS dynamics. The engine supplies the column physics. MPAS supplies the grid, transport and time stepping. `woof hex global` runs this suite by default (`--physics-row mpas` runs MPAS-A's own physics); every other command runs it only when it is named. The suite is experimental. It starts Noah-MP land and the near-surface sea temperature model (NSST) from a GFS analysis.

## Plan a forecast

The global command requires woof and woof hex in the same environment. This example previews a six-hour forecast. With `--stage all`, it fetches the mesh and forcing, initialises the atmosphere and runs the forecast. [Installation guide](../README.md#install)

```sh
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 6 --work-dir gfs60 --forecast-arg=--physics-suite=gfs_v17 --stage plan
```

The default vertical grid has 55 layers. The global option `--vertical-spec gfs-v17-l127` selects 127 layers and needs more device memory. The model steps at 120, 60, 30 and 15 km are 720, 360, 180 and 90 seconds respectively. Shortwave and longwave radiation run every 3,600 seconds. Hourly history uses one-hour accumulation buckets.

### Radiation above a low model top

GFS v17's radiation has no layer above the model top, because GFS itself runs to 0.01 hPa. On the 55-layer grid the top is near 11 hPa: the ozone above it was missing from the radiation, and the top layer warmed by 0.8 K in the first 6 h over the globe, 1.2 K in the tropics (60 km, GFS 8 Dec 2026 12Z). A run whose model top is above 1 hPa in pressure now closes the radiation column with 4 clear layers, evenly spaced in log pressure up to the lowest pressure of the RRTMGP tables, and the same forecast's top layer changes by -0.04 K over the globe and -0.11 K in the tropics. Their temperature follows WRF's upper-atmosphere climatology, shifted to meet the model's top layer. Their ozone follows the RRTMGP trace-gas climatology, scaled to meet the model's top-layer ozone. Water vapour keeps the top layer's value, and the layers hold no cloud or aerosol. The model's own layers receive their heating rates; the surface and top-of-atmosphere fluxes come from the closed column. A model that reaches higher, such as the 127-layer grid, keeps GFS's own column, and so does strict numerics.

`WOOF_GFS_V17_RAD_LID_LAYERS=N` sets another number of layers (1 to 32) and `0` none; a run records it. Every radiation route of fast numerics takes the layers. The radiation derivative differentiates GFS's own column and refuses a set switch by name.

The experimental switch `WOOF_GFS_RRTMGP_W30=1` (off by default) gives the RRTMGP cloud another form. NOAA's code draws McICA's overlap stream from the seed of its cloud stream, so the two are one: a layer of 50% cloud under cloud at overlap 0.5 is sampled cloudy on 75% of the g-points. It also gives every cloudy subcolumn the grid mean water path. The default keeps both, graded against the Fortran. With the switch each layer is sampled at its own fraction, from a counter-based generator keyed by the same seeds; the water paths are divided by the fraction; any cloud water has a fraction, with no detection threshold, up to the top layer; and cloud, rain and snow are combined and then delta-scaled once. It changes forecast values. From GFS 19 Jan 2025 12Z at 60 km it leaves cloud water as it is and lowers sunlight at the ground over 12 to 24 hours, from 221 to 218 W/m² at 0-30S and from 246 to 241 W/m² at 30-60S (ERA5 258 and 260), so it stays off by default. It runs on the standard and the binary32 RRTMGP route (up to gpuwm 3.0.19 the standard route left it out); strict numerics, `GPUWM_WRF_EXACT=1` and the radiation derivative refuse it by name.

### Stage the tables

The initial conditions and mesh come through woof hex. The engine fetches the physics tables separately. To inspect the cache or stage the two aerosol months bracketing the example cycle, run

```sh
python -m woof.core.gfs_radiation_fix --status
python -m woof.core.gfs_radiation_fix --stage --months 5 6
```

| NOAA fix directory | Inputs |
|---|---|
| `am/20220805` | Shortwave g112 and longwave g128 RRTMGP gas and cloud-optics coefficients, solar constant, historical and monthly CO₂, ozone and stratospheric water-vapour forcing |
| `lut/20220805` | GOCART optical properties for black carbon, dust, organic carbon, sea salt and sulfate |
| `aer/20220805` | The two bracketing monthly MERRA-2 aerosol climatologies, about 1 GB per month |

The wheel carries the URL, expected byte count, SHA-256 and runtime name of each file in `woof/data/gfs_v17/radiation_fix_manifest.v1.json`. First use fetches from the [NOAA fix archive](https://noaa-nws-global-pds.s3.amazonaws.com/fix/) and verifies the inputs. Set `WOOF_CACHE_DIR` to choose the parent of the `gfs_v17` cache, or `WOOF_GFS_RADIATION_URL_BASE` to use a mirror. For a staged, offline run set `WOOF_OFFLINE=1` and point `WOOF_GFS_RADIATION_DATA` at the files under their runtime names. Separate directories are supported through `WOOF_GFS_MERRA2_DIR` and `WOOF_GFS_PHOTOCHEM_DIR`. A missing or damaged input stops the run and identifies the expected file.

## What runs during a step

The call order comes from `suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml` with the radiation group from `suite_FV3_GFS_v17_p8_rrtmgp.xml`. In the table, **CCPP** means ufs-community/ccpp-physics commit `8b1a00854f8355ce8860c5081c7e1e3bd5370834`, pinned by ufsatm `88bf5f91` in ufs-weather-model `f268a330`.

| Scheme or stage | What the engine does | Source revision |
|---|---|---|
| State exchange and suite interstitials | Convert MPAS state to GFS moist mass fractions, pressure and heights, then apply tendencies in suite order. | CCPP for GFS quantities and ordering |
| RRTMGP | Set solar geometry, gases, aerosols, cloud optics and overlap. Solve longwave and shortwave transfer, compute heating and apply the diurnal surface-flux adjustment. Cloud optics use the Thompson branch with TEMPO's effective radii. | CCPP wrapper and aerosol optics, RTE+RRTMGP v1.9.3 `c4098f55` |
| Surface exchange | Compute composites and drag, run two passes of the surface layer and finish near-surface diagnostics. | CCPP `sfc_diff`, loop control and surface interstitials |
| NSST and open water | Run the NSST pre-step, temperature update and post-step, with the ocean surface fluxes. | CCPP `sfc_nst*` and `sfc_ocean` |
| Land and ice | Run the CCPP Noah-MP driver with GFS options, land exchange and three-layer sea ice. | CCPP `noahmpdrv`, `sfc_land`, `sfc_sice` |
| SA-TKE-EDMF | Mix momentum, heat and tracers with the GFS SATMEDMF options. | CCPP `satmedmfvdifq.F` at GFSv17.HR4 `1d9b076503`, with `tridi.f`, `mfpbltq.f` and `mfscuq.f` from production/GFS.v17 `afc1d79697`. |
| UGWPv1 / GSL drag | Apply large-scale orographic drag, blocking, turbulent form drag and nonstationary gravity-wave drag. | CCPP `ugwpv1_gsldrag` and post-step, global-workflow settings `be3c205` |
| Photochemistry | Update prognostic ozone and stratospheric water vapour. | CCPP `GFS_photochemistry` and post-step |
| SAMF convection | Run deep then shallow convection, their tendency updates and `cnvc90` cloud cover. | CCPP `samfdeepcnv` and `samfshalcnv` |
| TEMPO | After dynamics, update cloud species and precipitation with TEMPO's semi-Lagrangian sedimentation. | NCAR/TEMPO v3.2.5 `c62699fb` for the engine port. The CCPP `mp_tempo` wrapper pins `a62e2d66`, v3.2.5 with a kinds change. |
| Microphysics post-step and diagnostics | Apply the TEMPO and land updates, hourly maxima and final bookkeeping. Stochastic perturbations are disabled in this configuration. | CCPP `mp_tempo_post`, `GFS_MP_generic_post`, `maximum_hourly_diagnostics`, `GFS_stochastics`, `GFS_physics_post` |

### Land in full sun

As NOAA's code stands, GFS v17's land model overheats dry land under a high sun, and NOAA's own compiled Fortran gives the same numbers on the same columns. The canopy resistance (the Jarvis form, which GFS's Noah land model feeds the air temperature) is handed the leaf temperature, so a leaf near 50 °C stops transpiring and heats further.

Forecasts correct this in the form NOAA's source uses elsewhere: the resistance takes the lowest-level air temperature, as GFS's Noah land model does. The land model's arithmetic on bare ground and land ice is unchanged.

From GFS 8 Dec 2026 12Z at 60 km (x1.163842, 55 levels), 4 h in (16Z), against 19 stations of north-east Brazil the 2 m temperature error falls from +3.2 to +2.4 K (mean absolute error 3.41 to 2.67 K; NOAA's GFS +0.1 K), and Teresina goes from 45.1 to 40.3 °C (38 °C observed). Daytime land 2 m temperature comes closer to NOAA's GFS (rms 2.12 to 1.92 K over 11,539 cells), and the mean latent heat there rises from 113 to 136 W/m². Land skin passes 65 °C on 16 of those cells, where 77 did as written (the hottest, 86.4 °C, is now 78.5 °C); at 16.3 S 43.8 W the skin is 53.5 °C, not 78.2 °C (NOAA's GFS 37.8 °C). The winter United States by day keeps its error: 6 h in, +0.47 K against 2,016 stations, where the code as written gives +0.46 K and NOAA's GFS +0.41 K. Two things remain. Inland north-east Brazil is still warm: at 13.5 S 43.2 W the 2 m temperature rises from 42.5 to 44.0 °C (NOAA's GFS 38.0 °C). And the thermal roughness of short vegetation stays as NOAA wrote it, without the vegetation damping GFS applies to the same formula in `sfc_diff.f` ([Zheng et al. 2012](https://doi.org/10.1029/2011JD015901)): with the damping the skin is cooler, but 4 h and 6 h in the 2 m temperature over all land is further from the stations, by day and by night. Measured on this case only.

NOAA's Noah-MP table also gives woody savanna the stomatal resistance of dry shrubland (300 s/m) and lets both savannas' leaf area fall to 0.2, a mid-latitude forest's winter. Forecasts take the values GFS's Noah land model holds for the same types: 70 s/m, a radiation term of 65 W/m² and a leaf area of at least 3 (`woof.core.noahmp_gfs_tables.SAVANNA_RS`, `SAVANNA_RGL`, `SAVANNA_LAI_MIN`). On the same 8 Dec 2026 12Z forecast, 3 h in, daytime savanna is 0.6 K warmer than NOAA's GFS at 2 m where it was 1.3 K, its latent heat is 158 W/m² where it was 118 (GFS 182), and the hottest cell of north-east Brazil is 42.5 °C where it was 47.6 °C (GFS 41.3 °C).

Calm air over hot ground is the third part. The source takes the wind at the lowest level as the wind that carries heat off the ground, so on a 60 km cell at 0.5 to 1 m/s the ground reached 57 °C and the air at 2 m stood 5 to 9 K above the lowest level. Thermals under a calm sky bring their own wind. Where the ground gives heat to the air (more than 0.1 W/m²), forecasts add it to the wind in quadrature: 1.2 times the convective velocity of a 1,000 m boundary layer, the form and the constants of the same module's `sfcdif2`. Four hours into that forecast the hottest cell of tropical South America is 40.6 °C where it was 45.5 °C (GFS 42.2 °C), and daytime savanna is 0.3 K warmer than GFS where it was 0.6 K. Strict numerics keep the source's wind.

`WOOF_GFS_V17_LAND_HEAT=0` runs NOAA's code as written, and so does strict numerics. The derivative follows the forecast's choice.

### Water from snow and frozen ground

NOAA's land driver turns the land's latent heat into water with the heat of vaporisation, 2.5 MJ/kg. The land model had made that heat with the heat of sublimation, 2.844 MJ/kg, wherever the ground or the canopy is frozen. So the air was handed 13.8 % more water than snow and frozen soil lost, and 0.4 % more than unfrozen land did; NOAA's own compiled Fortran does the same on the same columns. Forecasts hand the air the water the land model itself took out of its canopy, plants and ground. `WOOF_GFS_V17_LAND_WATER=0` runs NOAA's code as written, and so does strict numerics. The derivative follows the forecast's choice.

### Frozen soil at the start

A start from an analysis made by another land model (GFS v16's Noah, ERA5, IFS) carries that model's split of soil water into liquid and ice. Noah's supercooled-water form leaves more liquid in frozen soil than Noah-MP's own limit (`iopt_frz` 1), so Noah-MP's first step froze the excess and its latent heat warmed the soil toward 0 C: from GFS 16 Dec 2026 12Z at 60 km, 5,676 snow-covered cells' top layer warmed by 5 K or more in the first hour. The start now splits each layer's water by Noah-MP's rule at the analysed temperature, with temperature and total water kept, and melts the ice of soil above freezing. `WOOF_GFS_V17_SOIL_LIQUID=source` keeps the analysis's split, as ccpp's cold start does, and so does strict numerics. Under `WOOF_GFS_V17_NOAHMP_OPTIONS=FRZ=2` frozen soil keeps the analysis's liquid, which is Koren's form too.

### Other Noah-MP option sets (experimental)

Noah-MP runs GFS v17's option words by default. Another set is opt-in and off by default: `WOOF_GFS_V17_NOAHMP_OPTIONS` takes `WORD=value` pairs over the GFS v17 set, for example `WOOF_GFS_V17_NOAHMP_OPTIONS=CRS=1,RUN=3`, and from Python `woof.core.noahmp_gfs.use_options({"CRS": 1, "RUN": 3})` sets the same word for the process and the processes it starts. The words are Noah-MP's: `DVEG` (1-9), `CRS` (1-2), `BTR` (1-3), `RUN` (1-4), `SFC` (1-4), `FRZ` (1-2), `INF` (1-2), `RAD` (1-3), `ALB` (1-2), `SNF` (1-5), `TBOT` (1-2), `STC` (1-3), `TRS` (1-4), `DIAG` (1-3, which GFS's 2 m diagnostic also follows), `RSF` (1-4), `GLA` (1-2) and `Z0M` (1-2). Each value is one the land model has a branch for; any other is refused by name. Four are refused because NOAA's Noah-MP driver cannot run them: `RUN=5` (MMF groundwater has no lateral flow or water-table maps there), `SOIL` other than 1 and `PEDO` other than 1 (no soil composition), and `CROP` other than 0 (the driver sets every column's crop type to 0). The land heat correction keeps its own word, `WOOF_GFS_V17_LAND_HEAT`. A run with another set says so once on standard error and records the word with its experimental switches. Only the GFS v17 set is compared with NOAA's Fortran on this page, and only it has a derivative: the tangent-linear and adjoint refuse another set by name.

## Comparison against NOAA's Fortran

The reference ran the pinned CCPP Fortran in binary64 on **2,048 real columns** of the 60 km x1.163842 mesh, 55 levels, a 360 s step, from the 21 May 2024 00 UTC GFS start. The samples include land, ocean, ice, high terrain and deep convection. Engine `a3ab4ac019` replayed the saved calls with strict numerics on one GPU. In an *isolated* replay each scheme starts from the Fortran inputs. In a *chained* replay the next scheme receives the previous scheme's output.

| Recorded step | Slots bound | Isolated replay | Chained replay |
|---|---:|---|---|
| Physics, four samples | 52 of 52 in each | All compared rows within tolerance | All compared rows within tolerance |
| Radiation step, one sample | 61 of 61 | All compared rows within tolerance | Five rows outside tolerance |

The first chained radiation difference was in clear-sky downward shortwave flux at `dcyc2t3`. Later differences appeared at TEMPO, its generic post-step, hourly maxima and stochastic bookkeeping. Some calls are fused and checked together. Reflectivity, vegetation-perturbation magnitude and the advected-heat precipitation diagnostic are outside this comparison. The source-tree replay tool `tools/gfs_v17_bind/harness.py` uses the same initial `00_pool_before_get_prs_fv3.nc` and per-call `NN_<scheme>_iter<K>.nc` layout. The separate standalone radiation reference patches the cloud-optics branch to accept TEMPO. The receipt identifies every source report by digest. [Column comparison receipts](receipts/gfs-v17-columns.json)

### Rain in fast numerics

In the default fast numerics TEMPO uses a fused binary32 kernel and its native depletion limiters. When a sub-step of the rain fall empties a level, the last bit of a binary64 sum in TEMPO decides whether the level keeps a fall speed of its own, and that speed reaches the levels below. Before 3.1 the fast kernel took that decision from binary32 rounding: mean surface rain after one 360 s call was **6.02%, 1.73% and 3.58% lower** than the Fortran on three 2,048-column samples. It takes the decision in binary64 now. On two sets of real 60 km columns (2,867 and 3,072, one 360 s call, seven fast and nine binary64 runs with starts 1e-7 apart, upstream snow and limiters in both) mean surface rain is 0.01% above and 0.02% below the binary64 column; before, it was 2.28% and 1.50% lower. Single columns still move both ways by rounding. [TEMPO surface-rain receipts from before the change](receipts/gfs-v17-columns.json)

A species that a process uses up reads back as none. Binary32 used to leave a trace of melted snow, and the level gave the snow falling through it a speed of its own: in 69 and 77 of the same columns the snow at the ground, averaged over the runs, moved by more than 0.1%, and single runs were off by up to 40 mm a day. It is 11 and 13 columns now. Mean surface snow is now within 0.08% of the binary64 column in both sets.

The fast TEMPO forms write the saturation over ice about -60 °C instead of 0 °C. It is the same polynomial. About 0 °C binary32 put it 0.95% too high on average at 193 to 200 K, and ice near the tropopause took up a quarter to a third too little vapour in a step.

`WOOF_TEMPO_GFS_FAST=0` selects the unfused binary32 TEMPO column. The separate `WOOF_GFS_V17_FP32_POOL=1` option holds the GFS state in binary32 under fast numerics.

### Cloud droplets over the sea

TEMPO's cloud has two droplet numbers: 100 per cm³ over land and 50 over sea. NOAA's GFS v17 driver passes TEMPO no land mask, so its rain formation takes the land number everywhere, while its radiation takes the sea number over sea. With twice the droplets, cloud over the sea rains out later and holds more water. Forecasts hand TEMPO the land mask the radiation already uses (sea ice counts as sea). From GFS 19 Jan 2025 12Z at 60 km, one day in, cloud water over the sea falls from 101 to 84 g/m² at 30-60N (ERA5 61), from 67 to 52 at 0-30N (ERA5 52) and from 111 to 89 at 30-60S (ERA5 65). Sunlight at the ground over 12 to 24 hours rises from 246 to 251 W/m² at 30-60S (ERA5 260). Land columns keep their bits. `WOOF_GFS_V17_SEA_DROPLETS=0` keeps the driver's single number, and so does strict numerics.

### Water in convection

NOAA's SAMF schemes make a little water. The layer an updraft or a downdraft starts from is charged the flux-limited content of the air sinking past it, not the content the plume left with, and the shallow scheme leaves its starting layer out of the update. On 5,939 real 60 km columns the deep scheme's rain, cloud and vapour came to 1.0 to 1.3 % more than it took, up to 36 mm a day in one column. The fast form charges the plume's own content (`woof.core.samf_books`), and the sum closes to rounding. `WOOF_GFS_V17_SAMF_WATER=0` runs NOAA's lines, and so does strict numerics.

### Convective cloud in the radiation

RRTMGP sees the condensate convection left in the air, in strict and in fast numerics. NOAA's own RRTMGP step reads the scratch field `convective_cloud_water_mixing_ratio`, which `GFS_DCNV_generic_post` has just set to zero after saving it, so only the shallow scheme's cloud, 2 % of the total, reaches the radiation there. NOAA's RRTMG step reads the saved field, `convective_cloud_condensate_mixing_ratio`, and so do we. Against NOAA's compiled suite, sunlight at the ground is therefore 13 to 16 W/m² lower on average over two samples of 3,000 columns chosen for active weather, and about 100 to 120 W/m² lower under tropical rain; with NOAA's field put in, the fast radiation gives NOAA's surface short wave to 0.0003 W/m² (rms).

### Forward-speed forecasts

The experimental switch `GPUWM_FWD_SPEED=1` enables the binary32 state pool, fused non-radiation kernels and binary32 RRTMGP through `WOOF_GFS_V17_FP32_POOL`, `WOOF_GFS_V17_FAST_FORWARD` and `GPUWM_RRTMGP_FAST_FLOAT`. The hex driver also changes dynamics and history output. Forecast values change. The switch is off by default. Strict numerics refuse these switches, and derivative runs use the ordinary path.

The binary32 RRTMGP route works through the columns in chunks of a bounded width. `WOOF_RRTMGP_V2_CHUNK=W` sets the width in columns. By default it is 16,384 columns at 64 layers or fewer, 81,920 when the card has at least 48 GiB free, and 8,192 above 64 layers. A wider chunk takes more card memory and fewer launches. `WOOF_RRTMGP_V2_GRAPH=0` runs the chunk sequence launch by launch instead of replaying it as one captured CUDA graph (the default, `1`).

The start build (`python -m woof.gfs_v17_start`) uses an indexed nearest-ring search, a land-only soil-colour remap and ozone interpolated in slabs. Since 3.0.11 this has its own experimental switch: `WOOF_GFS_V17_START_FAST=1` builds the start this way on any run and `WOOF_GFS_V17_START_FAST=0` builds it the way 3.0.8 did. Unset, `GPUWM_FWD_SPEED=1` selects it, as in 3.0.9, and a plain run builds its start as before.

The forward-speed switch runs on every shape. The measured shapes are global L55 meshes with local time stepping off: 60 km (163,842 cells) on one GPU, 30 km (655,362 cells) on two GPUs on one host, and 15 km (2,621,442 cells, 90 s step) on four GPUs. Two later one-card runs (4 Dec 2026, one 96 GB card, L55): a 15-in-60 km variable globe (210,178 cells) ran 24 h with a card peak of 42,548 MiB; 30 km (655,362 cells) ran its first hour and then ran out of card memory, so run 30 km on two or more GPUs. The binary64 default did not fit on four 96 GB GPUs at 15 km; the binary32 pool alone is a separate baseline for that configuration. Any other shape (other rank counts, L127, variable and regional MPAS meshes) starts with one log line saying it is not among the measured ones; a shape whose memory does not fit stops with the allocator's out-of-memory error. On regional WRF grids the same switch turns on separate speedups, each with its own `GPUWM_REGIONAL_*` switch (see the 3.0.9 changes). [15 km default-precision refusal](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/m15-cand-off-refusal.json)

The measurements below used the 21 May 2024 00 UTC cycle, untraced, on reserved 96 GB GPUs of compute capability 12.0. Each receipt names the exact card model. The steady rate is the arithmetic mean of the step times summed per simulated hour, excluding initialisation, the first forecast hour and history writes.

| Mesh, levels and step | Cards | Start and sample | Seconds per forecast hour | Engine / hex revision | Receipts |
|---|---:|---|---|---|---|
| 60 km, 163,842 cells, L55, 360 s | 1 | Cold and warm, hours 2–24 | Fast binary32 3.29 cold, 3.22 warm | `fc79a989c9` / `d21609d25` | [Cold](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/verification-60-on-cold.json) · [Warm](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/verification-60-on-warm.json) |
| 30 km, 655,362 cells, L55, 180 s | 2 | Cold, hour 2 | Default binary64 26.91, fast binary32 16.44 | `c8344a268a` / `4aae3584d` | [Default](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/verification-30-m30-off.json) · [Fast](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/verification-30-m30-on.json) |

## Derivatives

The engine checks tangent-linear and adjoint rules for the physics slots on saved columns. The land model's derivative is built for GFS v17's Noah-MP option set only; a process that sets `WOOF_GFS_V17_NOAHMP_OPTIONS` to another set is refused by name, `woof adjoint-test --suite gfs_v17` included (exit 2). A passing set of slot checks exits 5 and names radiation, state hand-overs and dynamics as outside that pool. The experimental forecast-window commands live in woof hex. The independent transpose check for the precipitation hand-over is documented with its mesh, precision and source revisions in the adjoint guide. [Checks and interpretation](adjoint.md#gfs-v17-column-and-forecast-checks)

## Experimental ocean coupling

The coupling requires woof global alongside the engine and `WOOF_GFS_V17_OCEAN_GRID` set to a tripolar grid built by that package. On one whole-globe GPU the atmosphere sends accumulated surface fluxes to the ocean and sea ice. The ocean returns currents, ice and sea surface temperature. NSST uses the ocean temperature beneath its skin layer. The ocean initialises from surface conditions with an analytic subsurface profile, so allow for spin-up. A checkpoint holds the ocean, the sea ice and the coupling clock (about 6 GB more at a quarter degree with 75 levels), and a resumed run goes on from them, with the grid variable set again or not. Multi-card coupling is refused. Ocean and ice derivatives are outside the suite's adjoint. `WOOF_GFS_V17_OCEAN_CHECK=FILE` (experimental) writes the ocean's and ice's ranges after every coupling and stops the run, naming the coupling, if a value is not finite or is one no ocean can hold. [Atmospheric derivative coverage](adjoint.md)

A 60 km run coupled to the quarter-degree, 75-level ocean (gpuwm-global 0.5.1 or later; the grid build takes about 9 GB of host memory, and the coupled run peaked at 86,134 MiB of one 96 GB card on 3 December 2026):

```bash
gpuwm-global ocean build-grid --kind tripolar_025 --etopo-bed ETOPO_2022_v1_60s_N90W180_bed.nc --etopo-surface ETOPO_2022_v1_60s_N90W180_surface.nc --out tripolar_025.npz
export WOOF_GFS_V17_OCEAN_GRID=$PWD/tripolar_025.npz WOOF_GFS_V17_OCEAN_CHECK=$PWD/ocean-check.jsonl
woof hex global --row global-60km --cycle 2024-05-21T00 --hours 72 --work-dir c60 --forecast-arg=--physics-suite=gfs_v17
```

How far this door has run at quarter degree: one run, from the 21 May 2024 00 UTC GFS start, on one 96 GB card (gpuwm 3.0.9 with the 3.0.10 coupler, woof hex 0.7.1, woof global's 0.5.1 branch before its implicit ice drag). Its first 360 couplings (72 h) held no non-finite value, sea surface temperature -1.8 to 33.7 C and salinity 32.7 to 35.5 psu. It stayed in range through coupling 452 (90.4 h). At coupling 453 the sea-surface salinity reached 1,383 psu and the ice 488 m, at 63S 172E on the Antarctic ice edge under a 946 hPa low, and at 91.1 h the run stopped, refusing a non-finite ice step by name, 52 minutes after launch (start-up included). The implicit ice drag that woof global 0.5.1 shipped after that run has not yet been run past 90 h on this door, so the command above stops at 72 h. Keep `WOOF_GFS_V17_OCEAN_CHECK` set on a longer run: it stops the run at the first coupling with a value no ocean can hold, and names it.

For a longer coupled run, use woof hex's own coupling, `woof hex forecast ... --ocean-mode coupled` (or `--forecast-arg=--ocean-mode=coupled` through `woof hex global`; the commands are in woof hex's docs/coupled-ocean.md). On the same 60 km, 55-level mesh with the quarter-degree, 75-level ocean and its 5-category sea ice, it ran 10 days (960 couplings) from the 8 November 2025 00 UTC GFS start to the end with no non-finite value, at default and at fast numerics, each on one 96 GB card (peak 85,735 MiB at default numerics; woof hex 0.7.6 and later, with the woof global that page names).

CCPP and TEMPO use the Apache 2.0 license. RTE+RRTMGP uses BSD-3-Clause. The fetched NOAA tables remain at their source, and the aerosol climatology derives from NASA GMAO MERRA-2. [Notices](../NOTICE)
