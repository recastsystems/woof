# WOOF-ArWen+ (EXPERIMENTAL)

Fused fast paths for one regional domain on one card: `ARWEN_PLUS=1`, or `--arwen-plus` on `woof go`, `woof run`
and `woof sim`. Off by default. It changes forecast values at rounding level and is recorded in every history file
(`GPUWM_EXPERIMENTAL_SWITCHES`). With it off a forecast is the ordinary one, byte for byte.

| Part (each turned off by name with `=0`) | What it does |
|---|---|
| `ARWEN_PLUS_ADVECTION` | momentum and theta advection in two launches a stage |
| `ARWEN_PLUS_MIXING` | horizontal Smagorinsky mixing and the sixth-order filter in one pass |
| `ARWEN_PLUS_RK3_SLOW` | the slow and held tendencies and the small-step finish, fused |
| `ARWEN_PLUS_ACOUSTIC` | the acoustic step without register spills, and its mean mass fluxes |
| `ARWEN_PLUS_TEMPO` | TEMPO v3.2.5 in binary32, dry columns skipped |
| `ARWEN_PLUS_MYNN` | the GSD 4.1 MYNN boundary layer in binary32 with fused launches |
| `ARWEN_PLUS_RADIATION` | the legacy RRTMG longwave's and HAILCAST's math in binary32 |
| `ARWEN_PLUS_LAND` | RUC's fused land step at a lower register count |

It also turns on `WOOF_FWD_SPEED_ALL=1` (docs/regional-fast.md) unless that is set.

**What it runs.** One specified domain on one card with the HRRR family's physics: Thompson aerosol-aware (28) or
TEMPO v3.2.5 (900), MYNN GSD 4.1 boundary and surface layer, RUC land, no cumulus scheme, `diff_opt = 2` with
`km_opt = 4`, fifth-order horizontal advection, dry theta, no chemistry, no digital-filter start. The kernels it
copies carry 3.0.16's fixes (correct-mode MY2 in the boundary layer); the rest are built from the engine's own text.

**Refused by name at the door**, before anything is fetched: nests, `[tiles]`, `[devices]` (several cards), any
other physics value, strict numerics and `GPUWM_WRF_EXACT=1`, the regional adjoint, `woof ensemble` and
`woof branch`, and the switches that replace the same kernels: `WOOF_RK3_GRAPH`, `WOOF_MYNN_W30`,
`WOOF_MICRO_W30`, `WOOF_STORM_SCALE_FAST`, `WOOF_MULTIRATE_PHYSICS`.

## Measured

Model stepping (the forecast's own per-step wall times, summed) on one 32 GB card of compute capability 12.0
held whole for the six runs, 3.0.16, 256 x 256 x 49 at 1 km, 6 s step, 6 h from HRRR's analysis with HRRR
boundaries:

| Case | Plain run | WOOF-ArWen+ | Faster |
|---|---|---|---|
| West Texas, 26 May 2026 16Z | 331.5 s | 176.4 s | 1.88x |
| Gulf coast, 13 Dec 2026 00Z | 224.4 s | 112.4 s | 2.00x |
| Pacific Northwest, 11 Dec 2026 12Z | 230.3 s | 113.3 s | 2.03x |
| All three | 786.2 s | 402.0 s | 1.96x |

The first case of each column includes its first-use kernel compile; without each run's first 10 steps the
totals are 685.9 s and 338.8 s (2.02x). The whole runner, history writing included: 1,121 s and 671 s (1.67x).

A machine's first WOOF-ArWen+ run compiles its kernels, which are not among the release's prebuilt kernel images. In a 3 h
run of 300 x 300 x 49 at 3 km the first ten steps took 90 s, and each step after them under half a plain run's.

Against METAR and MRMS over the three cases, +1 to +6 h (plain run, then WOOF-ArWen+): 2 m temperature RMSE 1.32 and
1.32 C, dewpoint 1.09 and 1.08 C, 30 dBZ FSS at 15 km 0.606 and 0.606, 1 h rain RMSE 6.84 and 6.82 mm. 10 m wind
RMSE 2.28 and 2.49 m/s, all of it in convective hours: West Texas +4 h at 6 stations (1.39 against 4.76 m/s) and
+5 h (1.66 against 2.45), Gulf coast +6 h (3.43 against 3.85); every other hour is within 0.2 m/s. The two runs'
10 m winds start 0.01 to 0.06 m/s apart at +1 h; by +4 h the maps show the same storms and outflow with the cells
placed differently.

Scope: three cases, one card model, this release. WOOF-ArWen+ includes `WOOF_FWD_SPEED_ALL=1`; the plain run has
neither.
