# Regional fast switches

A forecast with nothing set runs with every switch on this page on, since 3.1. Strict numerics
(`--numerics strict`) and `GPUWM_WRF_EXACT=1` match WRF and keep its arithmetic, binary64 words included; they refuse
each switch asked for by name: `woof go`, `woof run`, `woof sim` and the forecast runners refuse a switch that is set
on at their door, in one line, before anything is fetched or written. With all of them off (`WOOF_FAST_DEFAULTS=0` and
none set) every history variable of a forecast is word-identical to one without them.

## On by default in fast numerics

| Since | What |
|---|---|
| 3.0.13 | `GPUWM_RRTMG_FAST` (the legacy RRTMG lane), `WOOF_THOMPSON_FAST_POW`, `GPUWM_DYCORE_FAST_ACOUSTIC`, `GPUWM_DYCORE_FAST_ADVECTION`, `GPUWM_DYCORE_FAST_DEFORMATION` |
| 3.1 | every other switch on this page: the six parts of `GPUWM_FWD_SPEED`, `WOOF_THOMPSON_F32`, `GPUWM_DYCORE_FAST_SLOW`, `GPUWM_NEST_FAST_INTERP`, `WOOF_REGIONAL_LES_FAST_LIBM`, and `GPUWM_RRTMG_FAST`'s RRTMGP reach |
| 3.1 | `WOOF_BINARY32`: the kernels measured to give the same fields in binary32 are compiled in it (next section) |
| 3.1 | WOOF-ArWen+ (`ARWEN_PLUS`, docs/arwen-plus.md), on every configuration its kernels hold |

Each is on unless set to `0`, and each applies only where its scheme runs (classic Thompson for the powers, legacy RRTMG
for the radiation). Where WOOF-ArWen+ does not hold the configuration the run takes the other parts, and one line on the
console says why (`note: WOOF-ArWen+ is not used by this run: ...`); no run is refused for it.

### Binary32 kernels (`WOOF_BINARY32`)

WRF's physics holds binary64 words: its software libm, double-precision intermediates and tables. On cards of compute
capability 12.0 a binary64 instruction runs at 1/64 of the binary32 rate, and only strict numerics has a use for them. In
default fast numerics a kernel source listed in `woof/fp32_named.py` is turned into binary32 where it is compiled: the software libm becomes
CUDA's binary32 functions (`expf`, `logf`, `powf`), and `double` becomes `float`. A kernel is listed when it gave the
same fields in both widths from the same real inputs; every other one runs as it is written, and `WOOF_BINARY32=all`
turns those too, for measuring them. No kernel file changes. A word the host
lays out as binary64 (a kernel argument, an array, a structure) keeps its eight bytes and is converted with integer
instructions. A kernel that cannot be turned into binary32, or whose binary32 form does not compile, is compiled as
written and named in one line. `python -m tools.binary32_check` (a source checkout; no card needed) compiles the binary32
form of every kernel in the package, and the release suite fails on one that does not compile, does not load or keeps a
binary64 instruction. A precision a configuration names `double` (`satmedmf_precision`, `gfs_sas_precision`,
`gfs_photochem_precision`) is binary64 under strict numerics only. The lookup tables that must
match a recorded digest (the old GFS cumulus scheme's, BMJ's and the GFS TKE boundary layer's) are built once at the start
in binary64; the columns that read them compute in binary32.

HAILCAST integrates its hailstones one to a thread, and only in the columns whose updraft lasted 15 minutes. In 16 calls
of the forecast below (105 to 423 such columns of 90,000) every hail field was the same, bit for bit, and a call took 3 to
12 ms instead of 10 to 37.

One forecast with nothing set, 3 km, 300 x 300 x 49, 6 h, west Texas, 26 May 2026 16Z, HRRR start (`mp_physics = 28`,
MYNN, RUC, legacy RRTMG), on a 16 GB card of compute capability 12.0 held alone, against the default of 3.0.19:

| | 3.0.19 | 3.1 |
|---|---|---|
| Median time between steps | 163 ms | 97 ms |
| All steps | 192 s (977 steps) | 125 s (989 steps) |
| 2 m temperature error at 134 stations (782 pairs), RMS | 2.03 K | 1.99 K |
| 2 m dew point, RMS | 2.20 K | 2.20 K |
| 10 m wind speed, RMS | 2.20 m/s | 2.17 m/s |
| Rain-echo (30 dBZ) placement score at 9, 15, 33 km (1 is perfect) | 0.384, 0.429, 0.529 | 0.378, 0.424, 0.524 |

This is one case. The storms and their outflow are the same on the maps; the strongest gusts sit in the same cores and
differ by a few knots.

- `WOOF_BINARY32=0` keeps the binary64 words and leaves the other parts on.
- The run's `report.json` lists it under `fast_numerics_defaults`: `binary32` (units rewritten, functions replaced, units
  left in binary64) and `ordinary_kernel` (a part that is on and gave a launch to the ordinary kernel, with the reason).
- Off without a word under strict numerics, `GPUWM_WRF_EXACT=1`, the regional adjoint and the HIP backend.

They apply in WOOF-ArWen's own doors: every `woof` command (and `python -m woof`), the two prepared forecast runners
(`woof-prepared-forecast`, `woof-prepared-tree-forecast`), and the library entry points `run_prepared_forecast`,
`run_prepared_tree` and the regional adjoint's `woof.ad.regional.attach()` (the PyTorch front calls it), which takes
the defect fixes and keeps the ordinary kernels of these parts. Entering one sets `WOOF_FAST_DEFAULTS=1` in the
process, so the processes a run starts inherit it; a value already set is kept. A program that imports the engine's
physics directly (woof hex, for one) runs 3.0.12's arithmetic unless it sets a switch by name or
`WOOF_FAST_DEFAULTS=1`.

- Turn one off by name: `GPUWM_DYCORE_FAST_ADVECTION=0 woof go case.toml`.
- Restore the whole 3.0.12 default arithmetic, WOOF-ArWen+ and binary32 kernels off: `WOOF_FAST_DEFAULTS=0 woof go
  case.toml`. On 3.0.13 every history
  variable of that run is word-identical to 3.0.12's default run (the files differ in the `GPUWM_VERSION` attribute).
  Defect fixes made since stay on.
- Strict numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint keep the ordinary kernels without a word; their
  history variables are word-identical to 3.0.12's. (Set by name, a switch is still refused there.)
- Under strict numerics, `GPUWM_WRF_EXACT=1` and `WOOF_FAST_DEFAULTS=0` the positive-definite limiter is the
  one-pass `pd_renorm_apply`. Its two-pass form writes the same words there but measured slower at working shape
  (0.56 to 0.76 times the one-pass speed at 500 x 400 x 49 and 674 x 540 x 50 on a 24 GB card of compute capability
  8.9; CHANGELOG 3.0.14), so it is not used in those modes.
- A run records the fast defaults it has on: `report.json` key `fast_numerics_defaults` (`on`, `taken`, and
  `not_read` for a part its suite does not read, such as the Thompson powers under `mp_physics = 28`), and each
  history file's global attribute `GPUWM_FAST_NUMERICS_DEFAULTS`. A restored or strict run writes neither.

How far the five parts of 3.0.13 move values: the differences are round-off size. At 3 h on the 3 km 200 x 160 x 49 HRRR-route case
(`mp_physics = 28`, MYNN, RUC, legacy RRTMG; GFS 2026-12-03T12), the five against the ordinary kernels moved 2 m
temperature by RMS 0.019 K (largest 0.23 K, mean -0.00003 K) and surface pressure by RMS 0.28 Pa; a +0.001 Pa nudge to
one cell's dry-air mass moved them by RMS 0.019 K (largest 0.22 K) and 0.21 Pa, and two such nudges at different cells
differed from each other by the same amount. On the same box with classic Thompson, YSU and Noah, the five moved 2 m
temperature by RMS 0.0069 K and surface pressure by RMS 0.28 Pa against 0.0072 K and 0.32 Pa for the nudge. The
pattern is the same as the nudge's (a thin strip at the east boundary included), with no mean shift.
Speed: on a 16 GB card of compute capability 12.0 held alone, the 6 h 3 km 200 x 160 x 49 HRRR-route forecast
(legacy RRTMG and the three dynamical-core parts taken; `mp_physics = 28` does not read the Thompson powers) stepped in
a median 52 ms against 53 to 54 ms with `WOOF_FAST_DEFAULTS=0` (three interleaved runs each; trimmed mean 51.98 against
53.55 ms, 2.9 % less). Its whole run, start-up and history writing included, took 72.4 to 72.9 s against 72.5 to 76.1 s.

A run with any of them set (or with a gfs_v17 switch of docs/gfs-v17.md) says so on its console
(`note: experimental switches on ...`), names them in its `report.json` (`experimental_switches`) and in each history
file's global attribute `GPUWM_EXPERIMENTAL_SWITCHES`, as set (`NAME=value`). A switch set by name that the run's
suite does not read is said once (`note: ... is not read by this run`) and listed under `not_read` in the report.

`WOOF_FWD_SPEED_ALL=1` (3.0.13) turns every switch on this page on at once (next section).

Turn one on with its environment variable before `woof run`, `woof sim` or `woof go`, for example:

```bash
GPUWM_FWD_SPEED=1 woof run case.toml
WOOF_THOMPSON_F32=1 WOOF_REGIONAL_LES_FAST_LIBM=1 woof run les.toml
```

### Saturation in the cold (3.1)

WRF's schemes take saturation vapour pressure from eighth-degree polynomials about 0 C. At -75 C terms of up to 4,000 Pa
cancel to less than 0.1 Pa, more than binary32 holds: over ice the result was 0.94 % too high on average at 193 to 200 K (5 %
at most; Morrison's own fit 0.83 % too low) and 0.18 % at 200 to 210 K. Every kernel a plain run compiles now sums the same
polynomials about -60 C (`woof/cold_saturation.py`), right to 0.001 % at every temperature, still in binary32 and at the same
cost. Strict numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint keep WRF's words. TEMPO has had this since 3.1's fast
form. A kernel added with a fit written another way stops `tests/test_cold_saturation.py`.

## The radar echo of a plain run and of a strict one

From one state, a plain run and one under strict numerics write a different `REFL_10CM` with the schemes below, by choice. The
forecast fields are not touched by it.

- WSM6 (`mp_physics` 6, 106), SBU-YLin (13), WDM5 (14), WDM6 (16) and WDM7 (26): a plain run leaves out WRF's term for melting
  snow and graupel on every frame. In a 3 km forecast it tripled the area above 35 dBZ against observed radar (MRMS). Strict
  numerics keeps WRF's routine.
- Thompson (8, 28): the start frame alone is without that term, as in the HRRR's own first step. Strict numerics keeps it.
- CAM 5.1 (11), FAST_SBM (30), Eta Ferrier (95) and MAD-WRF (96): WRF hands these schemes no echo, and strict numerics writes
  zeros. A plain run works it out from the scheme's own particle sizes.

## Land-surface fixes on by default (3.0.16, 3.1)

Defects of WRF's own surface and boundary-layer code are fixed in fast numerics at the same doors as the defaults above. Strict
numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint keep WRF's arithmetic word for word. Setting the name to `0`
keeps it in a fast run, and the run records that.

- `WOOF_MYNN_ZOLRI_SOLVE`: the HRRR surface layer (`mynn_sfclay_variant = "gsl_wrf39"`) searches for z/L in five
  passes and, where that is not enough, takes 8 x Ri (5 x Ri unstable), several times the root. The root is solved
  for there instead. On a 292 x 230 3 km winter forecast that was 89 of 276,666 stable land columns, where the heat
  flux ran at about half its value. Every other column keeps its words. The surface layers of WRF 4.6.1 (`wrf_461`)
  and WRF 4.8.0 (`mynnsfc_b66187f`) take 19 steps and then their first guess, 5 to 9 times the root over trees in light
  wind; the same name solves for it there.
- Open water beside ice (3.1, no name): with `fractional_seaice = 1` WRF 4.8.0's surface layer, which runs only where a file sets
  `mynn_sfclay_variant = "mynnsfc_b66187f"`, works a cell with some ice twice, as ice and as open water, and took its ice routine both times. Open water at -1.8 C under air at -15 C lost 4 to
  5 percent too much heat and 7 percent too much vapour, and its latent heat was a seventh. The water now gets the water's routine.
- `GPUWM_RUC_CANOPY_DRIP`: the water a full canopy sheds over snow. RUC drops it where rain falls on a pack with no
  fresh snow, and adds it as a depth to a rate where rain and snow fall together on partial cover. With a full canopy
  (LAI 4, 90% vegetation) that lost 19.5% of the rain, or added 185% of the precipitation, of a 20 s step. Where a cell's
  plant cover falls to 1% RUC also drops what the leaves still hold, up to 0.5 mm once; that water reaches the ground too.
- `GPUWM_RUC_LEAF_TRANSPIRATION` (3.1): RUC's crops, grass and forest transpire by their leaf area. RUC lets a well-watered
  canopy transpire at 0.8 of the potential rate only past a leaf area of 4 and gives every other one its land class's
  coefficient, 0.40 for crops and grass, so July maize of leaf area 2 to 3 transpired as if it had just come up. The
  coefficient is now taken times the leaf area, never below itself and never above 0.8, the form RUC's authors left in a
  comment. Leaf areas of 1 and less, and dry soil, are as before. Two July days at 3 km, 12 h, hours 1 to 12, mean absolute
  error at the airports without and with it: Michigan 2026 from GFS (142) dew point 2.96 and 2.37 C, temperature 1.82 and
  1.57 C; Georgia 2025 from HRRR (164) 2.13 and 1.92 C, 2.14 and 2.03 C. Both days stay too dry and too warm.
- `GPUWM_RUC_DRAINAGE` (3.1): the water that leaves RUC's soil at the bottom is in the underground runoff total,
  `UDROFF`. RUC keeps the moisture of its deepest level and no output had what flowed into it: 10 mm an hour from wet
  sand, under 0.1 mm from clay. Rain now equals evaporation, `SFROFF`, `UDROFF` and the change of the water in soil,
  snow and canopy. Where the deepest level is the wetter one, water is drawn up from it and `UDROFF` falls; a river model
  then takes nothing from that cell. RUC's irrigation (`ruc_irrigation`) puts water into the dry roots of crops and takes it
  from nowhere, up to 50 mm in the first step of a winter start; `UDROFF` falls by it. Dry sand over wet sand no longer makes
  water: RUC let the wet level below pull water out of a level that had none and then filled that level again, up to 4 mm in
  six hours in 96 of 40,876 cells over Georgia and up to 33 mm in made-up columns. Such a column is solved once more without
  that pull. In every other column no other field changes.
- `WOOF_NOAH_ICE_SNOW` (3.1): any snowfall in the cold, 0.1 mm too, set the whole snow pack on land ice and sea ice to
  200 kg/m3 in WRF's Noah, so a pack of 330 kg/m3 grew 1.65 times deeper in one step and held back 3.2 times more heat. The
  pack now keeps the mean of the old and the new snow.
- `WOOF_WIND_AIR_DENSITY` (3.1): turbine tables (`windfarm_opt = 1`) are read at the wind of equal power in the model's
  air. WRF gives the power of 1.225 kg/m3 air everywhere: 22% too much below the rated wind where the air is 1.0 kg/m3.
- `WOOF_TKE_VAPOUR_FLUX` (3.1): the subgrid energy of `km_opt = 2` (no boundary-layer scheme) counts evaporation in its
  buoyancy at the ground. WRF counts the heat flux alone there, and vapour everywhere above. Over a warm sea with 3 m/s of
  wind (3 km cells, 2 hours) the lowest layer's energy goes from 0.09 to 0.17 m2/s2 and its vapour from 11.7 to 11.3 g/kg.
- `WOOF_NOAH_PRECIP_HEAT` (3.1): the heat of rain and snowfall on Noah's snow, land ice and sea ice. WRF takes it from the
  surface twice, once at the new skin temperature and once at the last step's: 6 mm/h of snowfall at -5 C warmed a skin at
  -14 C by 32 W/m2 more than it held, and 6 mm/h of rain at 7 C on a melting pack melted it with up to twice its heat. It
  is taken once, at the new skin temperature. `NOAHRES`, the scheme's own residual, showed the second part.
- `WOOF_PBL_LAND_HEAT` (3.1): Noah, Noah-MP, SSiB, the slab, Pleim-Xiu and the lake model give up the surface heat flux
  as energy, and YSU, QNSE, MYNN, ACM2, BouLac, TEMF, Shin-Hong, EEPS, k-epsilon and SASE take it as a flux of potential
  temperature, and so does the vertical mixing of a run with no boundary-layer scheme (`diff_opt = 2`). The column warmed by
  the flux times (surface pressure / 1000 hPa)^0.286: 5% of the heat was lost at 840 hPa, 8% at 750 hPa and 14% at 590 hPa
  (43 of 300 W/m2). They now read the flux divided by that factor over land and lakes. The flux in the files is the energy,
  as before. TEMF's own surface layer gives energy over the sea too, so there it is divided everywhere. RUC already divides
  its own. GBM, UW, GFS, MRF and GFS v17's scheme take the flux as energy: they never lost any with the other land schemes,
  and over RUC land, where they warmed the air by 5% too much at 840 hPa and 13% at 650 hPa, they now read RUC's flux
  multiplied by the factor. The surface layers publish a flux of potential temperature over water as well, so these five
  warmed the air over a lake at 1,900 m by 7% more than the lake gave; over lakes, and over any water higher than 50 m,
  they now read the flux multiplied by the factor, and a mixed-layer ocean (`sf_ocean_physics`) that runs there gives up
  the same heat. The open sea is left as it was to the last bit: at 1013 hPa the factor is 1.004. Two more sources lost the same share and follow the same switch: a building model
  (`sf_urban_physics` 2 or 3) hands the heat of every column, open land included, to YSU, MYJ or BouLac level by level, and
  a fire (`ifire`) heats each level of its smoke layer.
- `GPUWM_PBL_SURFACE_FLUX` (3.1): MYJ and QNSE do not read the surface flux. Their lowest layer exchanges heat and
  water with a skin value and its own new value, so what entered the air was not what left the ground. The lowest layer now
  takes the published flux, and QNSE mixes theta as its difference from the lowest layer's, so that a deep mixed layer does
  not round one way.
- `WOOF_GFS_SFCLAY_MAVAIL` (3.1): the GFS surface layer (`sf_sfclay_physics = 3`) leaves the ground's moisture
  availability out of the exchange coefficient that RUC and the slab read with it in, as WRF does. RUC's nearly dry sand gave
  890 W/m2 of latent heat at noon, against 4 under the MM5 surface layer. The coefficient now carries it over land.
- `GPUWM_PBL_COLUMN_WATER` (3.1): YSU, Shin-Hong, BouLac, GBM, k-epsilon and MRF count a layer's moist air and WRF adds
  their water to its dry air, so 0.8% of an afternoon's evaporation and 2.5% of the night's dew was lost (medians of 1,600
  columns over the Plains). GFS v17's scheme (SA-TKE-EDMF), UW, MYJ, QNSE and GFS counted the moist air twice instead and
  gave the column 0.9 to 1.4% more than the ground did. The column now changes by the surface flux to 0.05%.
- `GPUWM_PBL_AIR_DENSITY` (3.1): EEPS, ACM2, TEMF, MRF and SASE mixed without the density of the air and so made or lost
  heat and water as they carried them to thinner air; TEMF also gave each layer the thickness of the one below, and made up to
  35 W/m2 in cloud on the way back from its own variables. Their fluxes now carry it. SASE (`bl_pbl_physics = 900`) mixed the wind and its
  subgrid energy the same way: the wind column lost 3% to 10% less, or under a low jet up to 6% more, than the ground took.
- `GPUWM_BOULAC_COLUMN_HEAT` and `GPUWM_KEPS_COLUMN_HEAT` (3.1): the counter-gradient heat flux of BouLac and of k-epsilon
  entered the second level and never left the first, which made heat, 12 to 22% of the surface flux on convective columns with
  BouLac and more than the surface flux with k-epsilon after 90 minutes. It now leaves the first. Both also let heat and
  water out through the top level; that is closed.
- `GPUWM_RUC_GROUND_COVER` (3.1): heat between the soil and the skin passes through the plants. RUC joins its skin
  to the soil 1 cm down with the bare soil's conductivity under any cover, so on a calm, clear night the soil holds the
  skin up and the 2 m temperature stays warm. Now the part of a cell that its plants cover has a conductance of 10 W/m2/K
  in series with the soil's, ECMWF's values for low vegetation: 85% of grass, crops and forest, 50% of shrubs and tundra,
  and none of towns, bare ground and barren tundra. Snow keeps WRF's path. With 85% in every cell with
  some green, towns and deserts too, clear nights came out too cold there. At airports in towns the 2 m temperature was
  1.27 C too cold with the plants and 0.71 C without them (445 reports); among shrubs it was 0.54 C too cold with 85% and
  0.15 C too warm with none (482 reports). Both were measured with single columns under HRRR's weather, 21 to 22 May 2024.

  The figures from here to the end of the table were measured with 85% in every cell. At stations with 2 kt or
  less the mean 2 m temperature error of 3 km forecasts, 10 to 13 hours of night each, changed as below. Over all
  reports a December day on the southern Plains went from 2.02 to 1.89 C (mean absolute error), a July day in the
  Southeast from 1.41 to 1.47, a windy December night on the Plains from 1.20 to 1.26 and a cloudy one in the Southeast
  from 0.88 to 0.85. A windy corner of a calm region that was already too cold gets colder: 8 to 12 kt in the Midwest
  went from 1.22 to 1.70 C (42 reports).

| Calm night | reports | mean error, C | mean absolute error, C |
|---|---|---|---|
| Midwest, 16 December 2026 | 613 | +1.42 to +0.13 | 1.62 to 1.07 |
| Southeast, 12 December 2026 | 1,052 | +2.74 to +1.86 | 2.78 to 2.00 |
| southern Plains, 16 December 2026 | 127 | +1.38 to +0.69 | 1.85 to 1.65 |
| Southeast, 20 July 2026 | 987 | +0.48 to +0.12 | 0.83 to 0.74 |

- `GPUWM_RUC_GROUND_VAPOUR` (3.1): RUC's ground, snow and ice hold as much vapour as the air above counts. WRF's RUC takes
  0.622 e/p for the vapour of saturated air at the ground and sets it beside the air's mixing ratio, 0.622 e/(p - e). That is
  1.2% short at 10 C, 2.4% at 20 C and 4.4% at 30 C, and since only the difference to the air evaporates, a moist summer
  noon evaporated 4 to 6% too little (13 to 15 W/m2 at 18Z in Iowa and Georgia). HRRR has the same words.
- `GPUWM_RUC_LEVEL_HEAT` (3.1): what one level of RUC's soil gives, the next one gets, and the skin gets the heat of all the
  dew. WRF divides the heat that crosses a layer by that layer's own heat capacity, so dry ground over wet ground made or
  lost several W/m2, and of the heat of the dew the skin received only the share its leaves and drying soil would
  evaporate (21 W/m2 missing on one dewy night). Snow with plants above it had the same with frost: 4 of 17 W/m2 missing under
  30 percent green cover and 10 of 19 under 70, and the skin 0.15 and 0.4 C too cold. Between its levels a column with frost at any
  level keeps WRF's division bit for bit: there the capacity holds the heat of freezing, and the same change is most of what
  `GPUWM_RUC_HEAT_BOOKS=1` does to a cold night, which scored worse against stations. That option has a heat step of its own,
  which takes the place of this one.
- `GPUWM_RUC_SNOW_BOOKS` (3.1): the water RUC's snow loses is the water the soil, the runoff, the melt total and the
  air receive. Where snow covers less than three quarters of a cell, WRF's RUC gives the ground the melt times the cover
  and loses the rest: of 5 mm that melt on a sunny day at 5 C, 0.4 mm reach the ground. The pack also loses vapour as if
  no plant stood in it: under 40 percent green cover, 1.7 mm for each 1 mm the air receives.
- `GPUWM_RUC_SOIL_BOOKS` (3.1): RUC's soil takes dew once. WRF's adds it to the water that infiltrates and then again
  as vapour at the surface, so bare ground gains two millimetres for each one the air gives it. By day bare soil gives what
  the air receives; ground wetter than field capacity gave up to 1.6 times that, up to 0.2 mm too much in a sunny hour.
- `GPUWM_RUC_HEAT_BOOKS=1` (3.1, experimental, off by default): RUC's soil, snow and sea ice gain the heat that enters them, no more and no less. RUC
  divides the heat that crosses a layer by that layer's own heat capacity, not by those of the soil it leaves and
  enters, takes the heat of freezing in the middle of a layer while the ice forms at its edges, drops heat where it holds
  a temperature at 0 C, and melts the patchy snow of a whole cell with the heat of its snow-covered part. So freezing and
  thawing ground, thin snow and patchy snow gained or lost hundreds of W/m2 that never crossed the surface. In the table
  one column of loam under grass runs for five hours with the air held. The soil's levels, the skin and up to two layers
  of snow are now solved together, with the ice at each level as RUC's own curve of unfrozen water gives it. The flux of
  heat to the air counts the difference of potential temperature: RUC takes the two temperatures as they are, so ground
  warmed air of its own potential temperature, by 11 W/m2 on a plains day with a lowest level at 8.7 m. Needs
  `GPUWM_RUC_SNOW_BOOKS`. The ground has a snow cover of its own. RUC's (`SNOWC`) counts snow water, 32 mm for a whole cell,
  so 22 mm of new snow, 33 cm deep, cover 0.69, and RUC solves the other 0.31 as open ground. The share of the ground under
  the snow is now tanh(4000 h / rho), with the depth h in m and the density rho in kg/m3 (Niu and Yang 2007, 1 cm of
  roughness), and at least `SNOWC`. From 0.75 on the cell is one surface over snow, with `SNOWC` in its albedo, its emissivity
  and its melt; a few millimetres of old snow stay patches. Sea ice keeps RUC's cover. Members with perturbed soil (`spp_lsm = 1`) run the same land step and have all of these.
  The first step of a cold start splits each level's water between ice and liquid by the step's own soil (with `mosaic_soil = 1`
  the mean of the cell's classes), once and without heat: the start splits it for the cell's main class.

| Column, five hours | heat out of the ground, W/m2 | heat its levels lost, W/m2 | skin, C |
|---|---|---|---|
| 1 C soil, 2 mm of snow, air at -15 C | 131 to 208 | 545 to 205 | -13.4 to -10.4 |
| 1 C soil, 10 mm of snow, air at -15 C | 121 to 242 | 475 to 229 | -12.7 to -10.1 |
| wet bare soil at 0.85 C, air at -5 C | 81 to 114 | 241 to 114 | -5.5 to -4.5 |
| frozen bare soil at -5 C, sun, air at 2 C | -217 to -226 | -316 to -226 | 10.4 to 9.7 |
| frozen soil at -4 C, 10 mm of snow, sun, air at 4 C | -125 to -136 | -31 to -130 | 2.3 to 7.5 |

  Each pair is WRF's form, then this one; the few W/m2 left between the two columns are carried by water that moves.

  It is off by default because over freezing ground the forecast is not better with it. 2 m temperature of 3 km forecasts from
  HRRR against airports, mean error and mean absolute error in C; the plants of `GPUWM_RUC_GROUND_COVER` are in both:

| Case | reports | WRF's heat | `GPUWM_RUC_HEAT_BOOKS=1` |
|---|---|---|---|
| Midwest, calm night, 16 December 2026, hours 1 to 12 | 1,298 | -0.09, 1.01 | +1.01, 1.54 |
| Kansas, 15 December 2025, first night, hours 1 to 14 | 1,025 | -1.24, 1.43 | -0.55, 1.07 |
| the day after it, hours 15 to 24 | 734 | -0.48, 1.17 | -1.10, 1.57 |
| the second night, hours 25 to 30 | 439 | -1.42, 2.02 | -2.00, 2.32 |
| New York under snow, 3 February 2026, hours 3, 6, 9 and 12 | 97 | +0.78, 2.65 | +0.86, 2.70 |

  With the heat closed the day-night swing of the 2 m temperature over freezing ground is too small; why is not known. On the
  Midwest night at 06Z bare ground gave the surface 68 to 77 W/m2, and 60 to 70 with WRF's heat, whose soil was 0.6 to 3 C
  colder 4 cm down. In Kansas at 18Z it took 105 to 130 W/m2, against 66 to 89 into soil that was 1.4 to 4.6 C warmer. Thin new
  snow counts as a whole cover: 27 reports with 5 mm of snow water or more on the Midwest night had a mean error of -3.4 C,
  against +1.1 C.

## Cloud sizes in the radiation, on by default (3.1)

`WOOF_ICE_SIZE`: a microphysics scheme tells the radiation by a radius how large its cloud ice, snow and droplets are, and
WRF looks that number up as it is. RRTMG's table for ice and snow is laid out in another length, Fu's generalized size,
which is 1.54 times the radius of solid ice with the same mass and area. So cloud ice blocked sunlight and heat as if it
were 1.54 times as much. Thompson's snow was taken for solid spheres of half its own size: flakes of 60 microns came out
1.8 times too thick, flakes of 300 microns six times too thin. The droplets of WSM3, WSM5, WSM6 and WSM7 are handed over
1.82 times too large. RTE+RRTMGP takes the diameter of the ice, and ice and snow were averaged into it by mass or number.
Now a cloud keeps the area its scheme gives it, in both codes, whatever the scheme: `woof/core/ice_size.py` holds one row
for each. FARMS and the 3-D cloud shadow read the same sizes.

Four 12 h forecasts of the central United States (800 x 640 x 49 at 3 km, from HRRR at 12 UTC on 5 January and 2 April 2025,
15 July and 18 November 2024), the same clouds looked up both ways every hour. Model less seen, and rms or mean absolute
error, W/m2:

| Mean of the four days | seen | WRF's radii | the sizes |
|---|---|---|---|
| Sunshine at the ground (GOES-16) | 368 | +53, 135 | +39, 125 |
| the same, under ice cloud | 241 | +85, 160 | +45, 135 |
| Sunlight reflected to space (GOES-16) | 302 | -19, 97 | -6, 97 |
| Outgoing longwave (from GOES-16's window channels) | 219 | +10.6, 30.3 | +10.4, 30.1 |
| Sunshine at 8 SURFRAD and SOLRAD stations | 308 | +47, 88 | +37, 81 |
| Sunshine at 48 climate network stations | 289 | +87, 103 | +76, 96 |

On the April day the outgoing longwave got worse, +14.5 to +15.4 W/m2. The forecast has too little high cloud that day:
cloud that takes more than 15 K off the window temperature covers 44% of the area, against 61% in GOES-16, and the wrong
look-up hid part of that. `WOOF_ICE_SIZE=0` keeps WRF's radii, and so do strict numerics, `GPUWM_WRF_EXACT=1`,
`physics.mode = "exact"` and the regional adjoint.

## The start's cloud in the first radiation call, on by default (3.1)

`WOOF_START_SIZES`: radiation comes before microphysics in a step, so the first radiation call of a forecast read the
particle sizes the arrays were set up with, 2.5 microns for droplets, 5 for ice and 10 for snow, and took them for real
ones. The schemes' own snow is 100 to 700 microns, so the snow of an analysis was 10 to 50 times too opaque until the
second radiation call. Now the size routine of Thompson (8, 28, 38), TEMPO, WSM5, WSM6, WSM7 and NSSL runs once on the
fields of the start before that call. A run that brings its sizes, from a checkpoint or in a moved region, keeps them, and
a mass without its particle number is sized by the radiation, as before. WSM3, WDM5, WDM6, WDM7, WSM6R, Goddard's 4ICE, RCON,
Morrison (10 and 40), P3 and ISHMAEL make their sizes inside their step: since 3.1 that step runs once on the start, its sizes are
kept and every other field is put back, so the first microphysics call of the forecast is the one it was. With the sizes of the section above, Thompson's and TEMPO's snow has one size at every
call, so what changes there is cloud ice and droplets. It costs one kernel a run. `WOOF_START_SIZES=0`, strict numerics, `GPUWM_WRF_EXACT=1`,
`physics.mode = "exact"` and the regional adjoint keep WRF's first call. tests/test_start_sizes.py.

## Resolved cloud where MYNN has none, on by default (3.1)

`WOOF_MYNN_RESOLVED_CLOUD`: with the MYNN boundary layer (`icloud_bl = 1`) radiation takes its cloud fraction from MYNN alone.
MYNN sets that to zero from its own tropopause up, and below it wherever its distribution of moisture stays under
saturation, so the ice, snow and droplets the grid holds there were clear air to both beams: 10 to 24 % of the layers with
more than 1e-6 kg/kg of cloud in four 12 h forecasts at 3 km (HRRR suite), and above 200 hPa most of them on three of the four
days. Now a layer where MYNN's fraction is at most 0.001 keeps the fraction diagnosed from the resolved cloud, which is what
the same run without MYNN uses; WRF does the same on the first step. MYNN's own cloud is as before.

Two whole forecasts against GOES-16 (2 April 2025 and 15 July 2024, 12 h, 800 x 640), without and with it: longwave to space
too high by 17.4, now 13.4 W/m2, and by 10.0, now 8.8; cloud-top (window) temperature too high by 8.6, now 6.5 K, and by 4.6,
now 4.0; sunshine at the ground too strong by 42, now 39 W/m2, and by 39, now 38. `WOOF_MYNN_RESOLVED_CLOUD=0`, strict
numerics, `GPUWM_WRF_EXACT=1`, `physics.mode = "exact"` and the regional adjoint keep WRF's merge.
tests/test_mynn_resolved_cloud.py.

## Every switch at once: `WOOF_FWD_SPEED_ALL=1` (3.0.13)

`WOOF_FWD_SPEED_ALL=1` turns on every switch on this page: it acts as `GPUWM_FWD_SPEED=1` for that group of six,
and turns on `WOOF_REGIONAL_LES_FAST_LIBM`, `WOOF_THOMPSON_F32`, `WOOF_THOMPSON_FAST_POW`, `GPUWM_RRTMG_FAST`,
`GPUWM_DYCORE_FAST_ACOUSTIC`, `GPUWM_DYCORE_FAST_ADVECTION`, `GPUWM_DYCORE_FAST_DEFORMATION`,
`GPUWM_DYCORE_FAST_SLOW` and `GPUWM_NEST_FAST_INTERP`. Set any of them to `0` to keep that part off. Each switch
applies only where its scheme runs. Strict numerics and `GPUWM_WRF_EXACT=1` refuse it by name. It covers the switches
on this page only; the experimental switches of other suites (the gfs_v17 suite's, docs/gfs-v17.md) are not in it.

```bash
WOOF_FWD_SPEED_ALL=1 woof go case.toml
WOOF_FWD_SPEED_ALL=1 GPUWM_RRTMG_FAST=0 woof go case.toml   # everything but the fast radiation
```

## The `GPUWM_FWD_SPEED=1` group (since 3.0.9)

`GPUWM_FWD_SPEED=1` turns on the six switches below together. Set any one of them to `0` to leave that
part off, or set one alone to `1` to turn on only that part.

| Switch | What it changes |
|---|---|
| `WOOF_REGIONAL_FAST_LIBM` | The regional physics units' software binary64 math words (YSU, revised MM5 and MYNN surface layers, Noah, RUC, Noah-MP, MYNN PBL, WSM/WDM/Morrison microphysics, Grell-Freitas and others) become CUDA's binary32 hardware math, and the acoustic Rayleigh damping uses `__sinf`. Since 3.0.13 it also covers the upper-level wind limiter's power, the Rayleigh damping of the map-factor column kernel and of `GPUWM_DYCORE_FAST_ACOUSTIC`'s fused kernel, and a mixed-scheme nest edge's Thompson-to-NSSL number diagnosis (binary64 `pow(x, 0.25)` becomes two binary32 square roots). It also takes the fast physics forms below. Thompson, the large-eddy closure and the RRTMG and RRTMGP solvers are not in it. The memory plan prices the fast Noah-MP images from their own frame readings (`tools/measure_noahmp_frames.py measure --fast-libm`; 456 B a thread at most on sm_89 and sm_120), as it prices the ordinary ones. |
| `WOOF_REGIONAL_DYCORE_FAST` | Fused face mass fluxes, the acoustic substeps replayed as one CUDA graph, cached unit map factors for the sixth-order filter. |
| `WOOF_REGIONAL_PHY_PREP_REUSE` | One fused kernel for the physics preparation (destaggered winds, heights) into reused scratch. |
| `WOOF_REGIONAL_YSU_REUSE` | YSU's column workspace and outputs reused across steps. |
| `WOOF_REGIONAL_RUC_DEVICE_EXNER` | RUC's 2 m Exner powers on the card instead of a host round trip. |
| `WOOF_REGIONAL_MYNN_SCRATCH` | MYNN's scalar-mixing workspace reused across steps. |

No whole-forecast speed for this group has been measured yet; 3.0.9 stated none.

### What `WOOF_REGIONAL_FAST_LIBM` also does since 3.0.13

- **Fast forms of five units.** MYNN PBL (all three generations), WSM6, P3, Grell-Freitas and Tiedtke
  (`cu_physics = 6`) are compiled from their ordinary files with a fast form laid over them as they are composed
  (`woof/core/kernels/fast/<file>.diff`; MYNN's through the shared loader's fast-libm hook, P3's in its own loader,
  the others in `woof/core/physics_fast.py`, so the shared loader is unchanged). Each form puts binary32 words
  beside the ordinary ones under the unit's own define (`MYNN_FAST_MATH`, `WSM6_FAST_F32`, `P3_FAST_F32`,
  `GF_FAST_MATH`, `TIEDTKE_FAST_MATH`), and adds kernels: MYNN's mass-flux plumes marched in registers without the
  plume scratch, its tendency and prediction kernels without local memory; a WSM6 column kernel held to 96
  registers that reads the step from device memory; Tiedtke at 128 threads a block. Morrison has no fast form: its
  driver and kernel are frozen for `mp_physics = 10`, and it keeps the fast libm words it had. The ordinary files are
  not changed: a default or strict process compiles exactly what it compiled before. A hunk that no longer matches its
  ordinary file is refused by name, and so is a physics parameter whose literal the fast form repeats.
- **Binary32 intermediates.** MYNN's, Noah's and the wrf_461 YSU unit's (`ysu`, with its topographic-drag header)
  binary64 intermediates (`AD_WIDE`) and MYNN's `atanf` become binary32. YSU's default wrf_480 generation (`ysu_480`)
  keeps its binary64 intermediates.
- **More units.** The 1980s Kain-Fritsch (`cu_physics = 99`), both Tiedtke schemes, Dudhia shortwave, the legacy RRTMG
  solar geometry and nest microphysics take the fast libm words.
- **Multiply-adds.** The fast WSM6 unit and the WSM family's fast build compile with contraction (the ordinary units'
  no-FMA request serves the WRF column oracles, which grade the ordinary build).
- **CUDA graph.** The WSM6 call is recorded once and replayed; its column kernel reads the step from device memory,
  so a changed adaptive step needs no new graph. MYNN has no graph: its call cuts a 3 km domain into column pieces.

`WOOF_PHYSICS_CUDA_GRAPH=0` turns every physics graph off (the calls run eagerly, with the same arithmetic). A graph is
also off on a card that two threads share (two slabs of a split run on one card).

## Binary32 Thompson: `WOOF_THOMPSON_F32=1` (3.0.10)

The classic Thompson scheme (`mp_physics = 8`, the WRF 4.6.1 generation) keeps WRF's binary64 collection
and freezing tables and does its rate arithmetic in binary64. On cards whose binary64 rate is 1/64 of
binary32 (RTX 5090, RTX PRO 6000, the B300 class) each of those instructions runs at that rate. With the switch on the scheme runs as a
separate unit whose tables, rates and constants are binary32: its compiled code for compute capability 12.0
has no binary64 instruction (6,442 before). The tables are copied to binary32 once per card.

Since 3.0.13 the switch also covers the aerosol-aware scheme (`mp_physics = 28`): its five units are compiled as
binary32 units (`thompson_aerosol_<unit>_f32`: every `double` a `float`, binary32 literals, a subnormal literal 0 and
one beyond binary32 its largest value, the binary64 rounding words and libm calls their binary32 forms, and the
scheme's add, subtract, multiply and divide words plain operators, so multiply-adds contract). Its snow and graupel
fallout runs one thread per column, which since 3.0.13 is also the default form for `mp_physics = 28` in every
numerics mode (the same words as the level-parallel form it replaced).
Since 3.0.17 every binary32 unit is rewritten from the source the same run compiles without the switch, so it keeps
the run's limiter: in a fast run that is Thompson's closed limiter (`WOOF_THOMPSON_CLOSED`, on by default), and
WRF's with `WOOF_THOMPSON_CLOSED=0`. Before, the aerosol-aware units were rewritten from the kernel files as
written and kept WRF's limiter, which creates water, while the run without the switch did not. On compute
capability 12.0 the closed limiter's bound picks are integer-pipe code on binary64 words; the binary32 unit takes
their portable form.
Without moist potential temperature, the aerosol-aware call is recorded once as a CUDA graph and replayed (fixed and
adaptive steps, with or without a named profile); a step that asks for reflectivity launches it after the replay, where
until 3.1 it ran the whole call without one. The call's binary32 kernels
(the classic unit's among them) read the step from a module word the graph sets, so a changed adaptive step needs no
new graph. Since 3.1 the kernels of the WRF 3.9 fork (the HRRR suite) and of the hail-aware scheme do too: before,
each step length made a graph of its own, about 6 MB each, and a 3-1 km nest on the adaptive clock filled a 16 GB card
after 3 h 13 min of forecast. The classic call runs without a graph: its adapter makes array temporaries, which a capture cannot
allocate. With `thompson_cloud_surface_booking`, the booked column water is summed in binary32 in one kernel (gated by
`thompson_f32.enabled()` and refused under strict numerics).
`GPUWM_FWD_SPEED=1` does not turn this switch on.

Not covered: the WRF 4.4 generated column route and TEMPO. With
moist potential temperature (`use_theta_m`) the adapter's entry and finish kernels keep the ordinary unit. The
regional adjoint refuses the switch by name.

## Large-eddy closure math: `WOOF_REGIONAL_LES_FAST_LIBM=1` (3.0.10)

The TKE closure (`km_opt = 2` and `3`: calculate_N2 and tke_km) and the `km_opt = 5` closure call float32
math words that compute in binary64, on every cell of every step. With the switch on they use CUDA's binary32
`powf`, `expf` and `logf`; their compiled code for compute capability 12.0 has no binary64 instruction
(892 and 587 before). The units keep their IEEE division and square root. Since 3.0.13 the closure units' fixed
0.5 and 1.5 powers are taken as square roots: the stable mixing length's `(|g/theta dtheta/dz|)**0.5` is `sqrtf`, and
the dissipation's `tke**1.5` is `tke * sqrtf(tke)`. `GPUWM_FWD_SPEED=1` does not turn this switch on.

## Fast legacy RRTMG: `GPUWM_RRTMG_FAST=1` (3.0.12)

The legacy RRTMG lane (`ra_lw_physics = ra_sw_physics = 4`, or `ra_physics = 4`, with
`ra_rrtmg_variant = "rrtmg_legacy"`) rounds every shortwave and longwave operation as WRF's Fortran does. Its shortwave
solves each g-point in its own thread with its profiles in global memory; its longwave march and flux sums run as one
kernel, one block per column, the radiances in shared memory and summed in WRF's order
(`rlw_rtrn_march_accum_ordered`, 3.0.12). With the switch on, both engines compile a second module, assembled from the
ordinary one when the first radiation call runs; the ordinary modules are not changed:

| Part | What it changes |
|---|---|
| Shortwave solver | The spectral solver and the band sums run as one kernel, one block of 128 threads per column (the 112 g-points), with the upward sweep in shared memory. It replaces `rsw_spcvmc_gpt_b` and `rsw_spc_accum_b` and their per-g-point slabs. A column with no subcolumn cloud stops after its clear-sky pass. Columns whose two profiles do not fit the shared memory the card grants a block on request keep the ordinary pair: deeper than 108 layers on cards that grant 96 KiB or more, deeper than 71 layers on cards of compute capability 7.5 (64 KiB). |
| Longwave march | `rlw_rtrn_march_accum_fused` replaces `rlw_rtrn_march_accum_ordered`: also one block of 160 threads per column, but the sums are reduced across the block (warp shuffles) instead of in WRF's band order, and a cloudy layer's gas source is formed as (Planck fraction x source) x transmittance from the untabled optical depth. Columns deeper than 64 layers take the ordered kernel, compiled with the fast arithmetic below. |
| Arithmetic | In both modules the round-to-nearest words become plain operators the compiler may fuse into multiply-adds; shortwave division becomes `__fdividef`; the software binary64 `logf`, `expf` and `powf` become CUDA's binary32 ones; the shortwave's exponential table lookups become `__expf`. |

The band sums are added in a different order, the shortwave multiplies by the reciprocal of the cosine of the zenith
angle where the ordinary solver divides by it, and the arithmetic above rounds differently, so every flux and heating
rate moves and the forecast with them. `GPUWM_FWD_SPEED=1` does not turn this switch on. Its group is the six switches
above, and its fast libm leaves RRTMG longwave out on purpose.

### RRTMGP under `GPUWM_RRTMG_FAST` (3.0.13)

The switch also covers RRTMGP (`ra_lw_physics = ra_sw_physics = 4` with the RTE+RRTMGP variant): its solver and McICA
units take their fast form (`kernels/fast/rrtmgp_rte_default.cu.diff` and `rrtmgp_mcica.cu.diff`, composed when the
units are loaded with `RRTMGP_FAST_MATH`): binary32 exponentials and divisions in the two-stream solvers, McICA masks
as one bit per g-point (a column with no cloud writes zeros and stops), and, without chemistry aerosols or staged
solvers, one kernel per column for the longwave gas optics and solve and one for the shortwave, on 50,000-column
chunks (both standalone and with a resident `SharedRRTMGPChunkWorkspace` attached). The McICA input checks and
gas-optics range validation stay. `GPUWM_FWD_SPEED=1` and `WOOF_REGIONAL_FAST_LIBM=1` leave RRTMGP alone.

## Algebraic powers in classic Thompson: `WOOF_THOMPSON_FAST_POW=1` (3.0.12)

The classic Thompson scheme (`mp_physics = 8`, the WRF 4.6.1 generation) forms its drop and crystal size slopes and its
rain fall speeds with library power calls whose exponents are constants. With the switch on, the scheme runs as a
separate unit whose source has:

- `powf(x, 1.0f / 3.0f)` replaced by `cbrtf(x)` (14 places);
- binary64 `pow(x, 3.0)`, `pow(x, 4.0)`, `pow(x, -5.0)`, `pow(x, 2.5)` and `pow(x, -3.5)` replaced by products of `x`,
  still in binary64 (19 places);
- `powf(x, 3.0f)` replaced by `x * x * x` (2 places).

On a 24 GB card of compute capability 8.9 the binary64 products are within 5 units in the last place of the `pow` they
replace and `x * x * x`
within 2 of `powf(x, 3.0f)`. `cbrtf` is within 1 unit of the true cube root; `powf(x, 1.0f / 3.0f)` raises to the
binary32 one third and lies up to 9.5 units from it, so the two differ by up to 10 units. No form equals the call it
replaces, so the forecast moves.
With `WOOF_THOMPSON_F32=1` set as well, the binary32 unit is built from the rewritten source. Not the WRF 4.4 column
route, `mp_physics = 28` or TEMPO: on those a run that sets it says once that it does not read it. With moist
potential temperature, the adapter's entry and finish kernels keep the ordinary unit. The regional adjoint refuses the switch by name. `GPUWM_FWD_SPEED=1` does not turn it on.

## Dycore acoustic columns: `GPUWM_DYCORE_FAST_ACOUSTIC=1` (3.0.12)

The acoustic substep runs two column kernels. With the switch on, the mass, theta and Omega update forms the
stage's reference mass divergence once, on the first substep, and reads it back on the later substeps (the winds and
the stage-start mass it is built from do not change within a stage); it takes one reciprocal of the map factor and
copies the old theta and pressure in the same pass. The w-phi solve runs as two column passes in registers: the
forcing with the forward sweep, then the backward sweep with the Rayleigh damping, the geopotential update and the
pressure diagnosis. The reassociated arithmetic moves values at the 1e-7 relative level per call. It applies to
map-factor domains with specified or periodic lateral boundaries; radiative open boundaries and the joined column
launch keep the ordinary kernels. `GPUWM_FWD_SPEED=1` does not turn this switch on. The regional adjoint refuses it
by name.

## Dycore scalar advection: `GPUWM_DYCORE_FAST_ADVECTION=1` (3.0.12)

On a domain with specified lateral boundaries at fifth-order horizontal advection, the scalar flux divergence shares
each x face flux across a warp and each y face flux through shared memory, so every face is formed once, and the 1/60
and 1/12 of the fifth- and third-order stencils become reciprocal multiplies (the advection unit compiled with
`GPUWM_ADVECTION_RECIPROCAL`). In RK stages 1 and 2 the same kernel writes the coupled update of each moisture species
that has no lateral tendency of its own (not qv), so its tendency array is never written or read. Until 3.1 only qc
and qr took it, in stage 2 alone, and only qv, qc and qr the fused limiter below; now every species does (ice, snow,
graupel, the number concentrations, aerosols and the transported TKE). The u momentum flux
divergence uses the same reciprocals. The positive-definite limiter of the last stage forms each cell's scale once,
into one more domain-sized scratch field that the memory plan prices only with the switch on, and writes the same
words as the one-pass limiter. Where the last stage allows it (no exported qv forcing for cumulus 16, fifth-order
horizontal advection) the limiter instead runs as three kernels of its own: the six face fluxes with
1/dt taken once and the stencils' 1/60 and 1/12 as reciprocal multiplies, then each cell's low-order divergence
stored once beside its scale, then the limited divergence read back from that store with the specified-zone ring
excluded and the coupled update with its clamp in the same pass. That needs a second planned domain-sized field
and moves values at the 1e-7 relative level. With `zadvect_implicit = 1` it takes the explicit share of the vertical mass
flux, and the implicit share is then solved on the updated species in place, in the columns that carry any.
`GPUWM_FWD_SPEED=1` does not turn this switch on. The regional adjoint
refuses it by name.

## Smagorinsky deformation: `GPUWM_DYCORE_FAST_DEFORMATION=1` (3.0.12)

With `km_opt = 4` each step forms WRF's deformation tensors D11, D22 and D12 for the Smagorinsky coefficient. With
the switch on they come from `wrf_smag_deform_fast`: one thread per mass cell on a 32 x 8 block, the 1/g of each
slope folded into the grid spacing once per thread, the vertical interpolation pairs formed only where they are read,
and the unit compiled with contracted multiply-adds and flushed subnormals (the ordinary unit is IEEE). On synthetic
terrain-following fields the tensors differ from the ordinary kernel's by at most 1.1e-6 of their largest value, so
the forecast moves. The ordinary kernel keeps the diff_opt = 2 TKE route, the km_opt = 5 package and the ensemble
batch. Strict numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint refuse it by name; `GPUWM_FWD_SPEED=1` does not
turn it on.

The ordinary kernel (`wrf_smag_deform`, the one strict numerics, `WOOF_FAST_DEFAULTS=0` and `GPUWM_WRF_EXACT=1`
take) launches on the same 32 x 8 block since 3.0.14 (`dycore.launch_wrf_smag_deform`, every route but the ensemble
batch). It computes each cell from its inputs alone, so the shape changes no word; only its time changes.

## Nest boundary interpolation: `GPUWM_NEST_FAST_INTERP=1` (3.0.13)

Each parent step a nest's boundary tables are interpolated from the parent (WRF's `bdy_interp1`): the SINT
interpolation is compiled without multiply-add contraction so it rounds like its binary64 mirror, and the boundary
tendency multiplies by the reciprocal of the parent step in binary64. With the switch on, the tables come from a
second build of the same unit with contraction allowed and the reciprocal in binary32. The VALUE tables (the child's
own boundary) do not change; the TENDENCY tables move at the binary32 rounding level, and the nest's forecast with
them. Feedback, nest initialization and preparation keep the ordinary unit. Strict numerics and
`GPUWM_WRF_EXACT=1` refuse it by name; `GPUWM_FWD_SPEED=1` does not turn it on.

## Dycore large-step forcing: `GPUWM_DYCORE_FAST_SLOW=1` (3.0.13)

Each Runge-Kutta stage forms the large-step forcing of the acoustic system (the equation of state, the horizontal
pressure gradient, the w buoyancy, the Coriolis and curvature terms and the geopotential forcing) and seeds the
acoustic perturbations. With the switch on:

- the equation of state runs one thread per cell instead of one per column, with its power p0 x^(cp/cv) formed as
  `x * exp2f(0.4f * __log2f(x))` (hardware base-2 exponential and logarithm);
- the horizontal pressure gradient forms each cell's terms once and shares them with the x neighbour by warp shuffle
  and with the y neighbour through shared memory;
- the w buoyancy and the Coriolis and curvature terms run as one pass; with the Thompson schemes (`mp_physics` 8 and
  28) the w water loading reads the stage's moisture factor `cqw` instead of the six species;
- the geopotential forcing runs on a 3-D grid;
- the first stage's acoustic seed, whose time-t copies are the stage state, is written as zeros without reading
  anything; the later stages form it on one 3-D grid.

The sums are added in another order than the ordinary kernels' and the power is a hardware pair, so pressure moves at
the 1e-6 relative level and the forecast with it. It applies to map-factor domains with fifth-order horizontal
advection of scalars and momentum, dry potential temperature (`use_theta_m = 0`) and periodic or specified
lateral boundaries; anything else keeps the ordinary kernels. The last stage with `zadvect_implicit = 1` takes the same
kernels around its column solves. Strict
numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint refuse it by name; `GPUWM_FWD_SPEED=1` does not turn it on.

## Storm-scale long-step switches (separate profile, not in `WOOF_FWD_SPEED_ALL`)

The storm-scale long-step switches (`WOOF_IEVA_LONG_STEP`, `WOOF_MULTIRATE_PHYSICS`,
`WOOF_SPARSE_RADIATION`) and their named profile (`WOOF_STORM_SCALE_FAST`) are documented in
[docs/storm-scale-fast.md](storm-scale-fast.md). They are off by default, are **not** turned on by
`WOOF_FWD_SPEED_ALL`, and are refused by name under strict numerics, `GPUWM_WRF_EXACT=1`, regional
adjoint recording, nested trees, and `[devices]` / `[tiles]` runs.

## MYNN boundary layer: two experimental forms

Both are off by default, and a run without them is unchanged. Neither is a port of a WRF or NOAA build, and no forecast
skill has been measured with either.

- `GPUWM_MYNN_RADIATION_CLOUD=preserve` changes what radiation sees under MYNN subgrid cloud (`icloud_bl = 1`). WRF and
  the GSD fork set radiation's cloud fraction to MYNN's in every layer after the first step, so resolved cloud in a
  layer MYNN gives no fraction is radiated as clear sky. `preserve` keeps the larger of the two fractions and of each
  phase's water in every layer, on legacy RRTMG, RTE+RRTMGP and every other coupling that takes MYNN cloud. `wrf` is the
  default. On a 3 km December stratus forecast over the Ohio Valley it lowered surface sunlight by 31 W/m2 and 2 m
  temperature by 0.3 K at 4 h. Little of that is cloud the reference merge drops, which there is 7 to 9% of a thin ice
  path and no liquid: it is MYNN's subgrid water counted where it exceeds the resolved water, which WRF leaves out.
- `WOOF_MYNN_W30=1` replaces the transport and the plumes of `bl_mynn_version` `wrf_461` and `gsd_41`. The columns
  are solved in dry mixing ratios over dry-air mass with an implicit upwind mass flux; water is projected onto
  nonnegative vapour, liquid and ice of the same total instead of repaired; heat is an enthalpy flux. A TKE sink is
  taken implicitly, and TKE keeps the limits of the scheme it replaces: 0.001 to 150 m2 s-2 on `wrf_461`, a floor of
  0.0001 on `gsd_41`. The run's report counts the cells they hold (`mynn_w30_tke_limits`). Plumes are integrated in
  kinetic energy, a stalled plume stops alone, the surface heat-flux limiter is gone, and plume condensate is an
  equilibrium liquid and ice mix at any height, its ice transported as ice. A column that cannot go on (a value that
  is not finite, a layer with less water than its sinks take) stops the run and the message names the cause. It needs
  fast numerics; strict numerics, `GPUWM_WRF_EXACT=1`, an attached adjoint, `bl_mynn_cloud_tendency_form = "gsd_41"`
  and the generated `wrf_471` and `wrf_480` MYNN refuse it by name.
