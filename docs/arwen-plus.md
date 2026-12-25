# WOOF-ArWen+

Fused fast paths for regional domains: single domains, nests, several cards (`[devices]`), tiles (`[tiles]`),
ensembles and branches. Since 3.1 a plain run takes them wherever its configuration allows. `ARWEN_PLUS=0` turns them
off. `ARWEN_PLUS=1`, or `--arwen-plus` on `woof go`, `woof run` and `woof sim`, asks for them by name, and then a run
they hold no part of is refused instead of running without them. They change forecast values at rounding level and are
recorded in every history file (`GPUWM_EXPERIMENTAL_SWITCHES`). With `ARWEN_PLUS=0`, and under strict numerics, a
forecast is the ordinary one, byte for byte.

| Part (each turned off by name with `=0`) | What it does |
|---|---|
| `ARWEN_PLUS_ADVECTION` | momentum and theta advection in two launches a stage |
| `ARWEN_PLUS_MIXING` | horizontal Smagorinsky mixing and the sixth-order filter in one pass |
| `ARWEN_PLUS_RK3_SLOW` | the slow and held tendencies and the small-step finish, fused |
| `ARWEN_PLUS_ACOUSTIC` | the acoustic step without register spills, and its mean mass fluxes |
| `ARWEN_PLUS_SCALARS` | vapour, hydrometeors, numbers and aerosols transported several to a launch, limiter and lateral relaxation included |
| `ARWEN_PLUS_TEMPO` | TEMPO v3.2.5 in binary32, dry columns skipped |
| `ARWEN_PLUS_MYNN` | the GSD 4.1 MYNN boundary layer in binary32 with fused launches |
| `ARWEN_PLUS_RADIATION` | the legacy RRTMG longwave's and HAILCAST's math in binary32 |
| `ARWEN_PLUS_LAND` | RUC's fused land step at a lower register count |

It also turns on `WOOF_FWD_SPEED_ALL=1` (docs/regional-fast.md) unless that is set.

**What it runs.** Each domain of a run takes the parts its own configuration allows and runs the ordinary kernels for
the rest. The run prints one line a domain saying which and why, and its report keeps the lines:

```text
note: WOOF-ArWen+ on d01, 9 km: advection, mixing, slow tendencies, acoustic step, scalar transport; ordinary kernels: microphysics (mp_physics = 10); cumulus (cu_physics = 1); boundary layer (bl_pbl_physics = 1); land (sf_surface_physics = 2) (docs/arwen-plus.md)
```

| Part | A domain takes it when |
|---|---|
| advection | `h_mom_adv_order` and `h_sca_adv_order` are 5 |
| mixing | `diff_opt = 2`, `km_opt = 4` and a boundary-layer scheme runs |
| slow tendencies | `h_sca_adv_order = 5` |
| acoustic step | always |
| scalar transport | `h_sca_adv_order = 5`, `v_sca_adv_order` 3 or 5, `moist_adv_opt` 1, 3 or 4 (and one of these for every other transported scalar; 3 and 4 are WENO, docs/dynamics-options.md), `cu_physics` not 16; with `zadvect_implicit = 1`, `zadvect_implicit_variant = "wrf_471"` |
| TEMPO | `mp_physics = 900`, `tempo_version = "v3.2.5"`, precision not `mixed` |
| MYNN | `bl_pbl_physics = 5` with `bl_mynn_version = "gsd_41"`, `bl_mynn_mixscalars = 0`, `bl_mynn_tkeadvect = false` on every domain that runs it |
| longwave | `ra_lw_physics = 4` with the legacy RRTMG |
| land | `sf_surface_physics = 3` (RUC) |

The first five are the dynamics and read no physics scheme, so a domain with a cumulus scheme, Morrison, YSU or Noah
takes them. One-way and two-way nests, storm-following nests and the adaptive clock run as they do without it: a nest's
edges are held and relaxed by the same steps, and feedback reads the same fields.

**Several cards.** A domain split by `[devices]` gives the same output as on one card, byte for byte. The host's share
of a split step does not shrink with the grid, so a small grid is slower on many cards than on few. A run given only a
card count (`--devices 4`, or `[devices] count = 4`) takes the fastest number of cards up to it that the run fits on,
and prints one line with its estimate for each: 300 x 300 at 3 km goes on two of four, 1000 x 900 on all four. Naming
`ids`, `grid`, `shares` or `domains` splits it as named, and the line then says when fewer would be faster.

**Ensembles and branches.** The members of an ensemble take WOOF-ArWen+ together or not at all: one configuration it does
not hold keeps all of them on the ordinary kernels. An ensemble whose members can share packed launches uses those
instead. Each member of `woof ensemble --branch-from` is a run of its own.

**Not taken by any domain** when the run has `use_theta_m = 1`, chemistry or smoke, a digital-filter start, a domain
whose edges are neither specified nor nested, or the regional adjoint. A run that took WOOF-ArWen+ by default prints one line
saying which and runs the ordinary kernels. A run that asked for it by name is refused before anything is fetched, as it
is under strict numerics and `GPUWM_WRF_EXACT=1`, and with the switches that replace the same kernels:
`WOOF_RK3_GRAPH`, `WOOF_MYNN_W30`, `WOOF_MICRO_W30`, `WOOF_STORM_SCALE_FAST`, `WOOF_MULTIRATE_PHYSICS`.

## Measured

### On one card and on two

Seconds per forecast hour once the run steps, output writing included, on 96 GB cards of compute capability 12.0; 49
levels, HRRR analyses, the HRRR physics (aerosol Thompson, MYNN, RUC, legacy RRTMG), forecasts of 1 to 6 h. One and two cards wrote the same values in every
compared file (2.5 billion values for the first case, 5.8 billion for the large nest, 3.9 billion for the small one).

| Case | One card | Two cards | Faster |
|---|---|---|---|
| 300 x 300 at 3 km | 9.5 | 8.0 | 1.18x |
| 1000 x 900 at 3 km | 75.9 | 39.6 | 1.91x |
| 500 x 450 at 3 km with 900 x 840 at 1 km | 197 | 122 | 1.62x |
| 252 x 202 at 3 km with 378 x 300 at 1 km | 37 | 41 | slower: runs on one card |

### Nests and coarse domains

One 96 GB card of compute capability 12.0, output writing included; ms a step is the median (mean). "Without" is the
same release with `ARWEN_PLUS=0`.

| Case | Domain | Without, ms a step | WOOF-ArWen+, ms a step | Without / WOOF-ArWen+, s a forecast hour |
|---|---|---|---|---|
| 3-1 km, Texas storms, 6 h, HRRR | 252 x 202 | 90 (100) | 82 (92) | 60.5 / 37 |
| | 378 x 300 | 88 (87) | 35 (44) | |
| the same, two-way | 252 x 202 | 92 (104) | 79 (90) | 62.3 / 42.1 |
| | 378 x 300 | 87 (90) | 52 (54) | |
| 9-3 km, Pacific Northwest winter, 12 h, GFS | 158 x 126 | 54 (77) | 34 (51) | 12.8 / 7.1 |
| | 240 x 192 | 44 (58) | 25 (30) | |
| 9-3-1 km two-way, Texas storms, 12 h, GFS | 204 x 162 | 93 (110) | 97 (115) | 73.4 / 57.9 |
| | 306 x 240 | 80 (80) | 57 (60) | |
| | 330 x 258 | 76 (76) | 54 (55) | |
| 12 km, Morrison, Kain-Fritsch, YSU and Noah, GFS | 340 x 260 | 110 | 45 | 5.9 / 3.1 |

The two-way and the 9-3-1 km runs shared the card with other forecasts. 2 m temperature, dewpoint and 10 m wind against
METAR and 30 dBZ reflectivity against MRMS: over the nine HRRR and GFS domains above but the last row's, the errors of
the two runs differ by at most 0.10 C and 0.08 m/s and the fractions skill score by at most 0.010, some better and some
worse. The largest are on the 1 km domain of the 9-3-1 km case (114 station-hours): 2 m temperature 2.27 and 2.37 C,
wind 2.49 and 2.56 m/s, skill 0.544 and 0.553. A nest's outer rows are as smooth as without WOOF-ArWen+.

A 3 km domain with three storm-following 1 km nests of 150 km took 46 s a forecast hour. A 1000 x 900 domain streamed
as 9 tiles took 1,358 ms a step against 1,810 without, on a card shared with other work.

One domain of 256 x 256 x 49 at 1 km, one hour from HRRR's analysis, same card class, ms a step: 117 (129) with 3.0.19,
85 (95) with `ARWEN_PLUS=0`, 54 (57) by default.

### Against a plain run of 3.0.16

Model stepping (the forecast's own per-step wall times, summed) on one 32 GB card of compute capability 12.0
held whole for the six runs, 3.0.16, 256 x 256 x 49 at 1 km, 6 s step, 6 h from HRRR's analysis with HRRR
boundaries:

| Case | Plain run | WOOF-ArWen+ | Faster |
|---|---|---|---|
| West Texas, 26 May 2026 16Z | 331.5 s | 176.4 s | 1.88x |
| Gulf coast, 13 Dec 2026 00Z | 224.4 s | 112.4 s | 2.00x |
| Pacific Northwest, 11 Dec 2026 12Z | 230.3 s | 113.3 s | 2.03x |

The first case of each column includes its first-use kernel compile; without each run's first 10 steps the
totals of the three are 685.9 s and 338.8 s. The whole runner, history writing included: 1,121 s and 671 s.

The release's prebuilt kernel images hold WOOF-ArWen+'s kernels for the suites `woof domain` writes at 12, 9, 4, 3 and
1 km, on one domain and in a nest, so a first run compiles none. Another combination of schemes compiles its own at the
first run: in a 3 h run of 300 x 300 x 49 at 3 km the first ten steps then took 90 s.

Against METAR and MRMS over the three cases, +1 to +6 h (plain run, then WOOF-ArWen+): 2 m temperature RMSE 1.32 and
1.32 C, dewpoint 1.09 and 1.08 C, 30 dBZ FSS at 15 km 0.606 and 0.606, 1 h rain RMSE 6.84 and 6.82 mm. 10 m wind
RMSE 2.28 and 2.49 m/s, all of it in convective hours: West Texas +4 h at 6 stations (1.39 against 4.76 m/s) and
+5 h (1.66 against 2.45), Gulf coast +6 h (3.43 against 3.85); every other hour is within 0.2 m/s. The two runs'
10 m winds start 0.01 to 0.06 m/s apart at +1 h; by +4 h the maps show the same storms and outflow with the cells
placed differently.

Scope: three cases, one card model, this release. WOOF-ArWen+ includes `WOOF_FWD_SPEED_ALL=1`; the plain run has
neither.
