# 3.1.0: every change, with its measurements

The 3.1.0 section of `CHANGELOG.md` is the short list. This page is the long one: what changed since 3.0.19, what was
measured, and which switch brings the earlier form back. Repairs are on in a plain run. Strict numerics and
`GPUWM_WRF_EXACT=1` keep WRF's words unless a line says otherwise. "Before" is the form without the repair, on the same
case. A single case is one day in one place, and the line names it.

## Starts

### The air near the ground (GFS, ECMWF, ERA5 and every source on pressure levels)

These sources give the air at 2 m and then at the first level above the ground, 17 to 21 hPa up in GFS and 40 to 50 in
ECMWF's open data. real.exe draws a line between the two. Held against HRRR's own columns read at those levels, land,
lowest 25 hPa:

| Levels | | Before | Now |
|---|---|---|---|
| ECMWF open data | temperature by day, mean error | +0.67 K | +0.10 K |
| GFS | temperature by day, mean error | +0.39 K | +0.02 K |
| ECMWF open data | vapour by day, mean error | +0.16 g/kg | -0.01 g/kg |
| ECMWF open data | temperature under an inversion, rms | 1.46 K | 0.88 K |
| GFS | temperature under an inversion, rms | 0.85 K | 0.48 K |
| ECMWF open data | wind over land by night, mean error | -1.33 m/s | -0.27 m/s |
| GFS | wind over land by night, mean error | -0.35 m/s | +0.08 m/s |

By day 14 hours in six months, by night 19 hours; one of the 19 is worse, by 0.02 K. In a forecast of 810 km at 3 km around
36.5 N 94 W from 10 July 2025 06 UTC, against 165 airports, the rms error of the 2 m temperature after 1, 2 and 3 h went from 1.28,
1.26 and 1.22 K to 1.11, 1.07 and 1.02 with ECMWF, and from 2.08, 2.17 and 2.29 K to 1.91, 2.01 and 2.15 with GFS.
`vinterp_ground_floor = false`, `physics.mode = "exact"` and strict numerics keep the line. The sources' own 2 m values are
kept: at 13 stations round Pensacola the dew point of GFS was 1.7 F too high and that of ECMWF 2.0 F.

### Snow, ice and lakes

- **The US snow analysis is carried to the hour of the start.** It is made for 06Z. HRRR's hourly analyses melt it and add what
  fell since; HRRR's own pack is not taken, so mountain snow stays. A start over Michigan at 21Z on 22 December 2026 was
  10.3 F too cold after two hours at 41 stations and is now 2.3. Too much snow is still left in the Thumb of Michigan: seven
  stations there were 5 to 10 F too cold.
- **HRRR's sea ice has open water in it.** HRRR publishes the ice share as 0 or 1. Where it has ice, the share and the thickness come
  from the GFS analysis of the hour, or the latest within 24 hours before it (about 1.4 MB). Off New Brunswick on 15 March 2025,
  262 sea cells began with 0.89 of the cell covered and 0.48 m of ice, not 1.00 and 1.00 m; after 3 h the air over the opened ice was
  up to 0.5 K warmer. Without the analysis the cells start wholly covered, and one line says so.
- **Snow on a frozen lake starts at the source's temperature.** WRF's lake model gives every snow layer on a lake 250 K at the
  start. From an HRRR start of 22 December 2026 18Z (3 km, Alaska) the 2 m temperature over Iliamna Lake went 270.7, 264.9 and
  262.9 K at 0, 1 and 3 h; it now goes 270.7, 270.1 and 267.7 (land beside it 270.8, 271.2 and 270.6).
- **Small lakes that HRRR and RRFS hold below freezing without ice start frozen where the day's ice map shows ice.** Near
  Utqiagvik on 20 December 2026, 285 of 290 lake cells are frozen and 93 were.

### Soil

- **Soil water of 0.25 degree ECMWF files** is a mean over the ground round each point. It was read against the soil at one point of
  ECMWF's 0.1 degree map. The misfit between neighbours at soil borders falls from 50.4 to 41.4 thousandths for IFS and from 53.6 to
  31.7 for the top 28 cm of AIFS. There are fewer false wet and dry patches, not none. In an 18 h forecast over northern Florida and southern
  Georgia (55 airports, one day) 2 m temperature error went from 1.72 to 1.66 C and dew point from 1.39 to 1.31, inside the
  range of chance. Starts inside HRRR's area take HRRR's soil water and do not change.
- **ERA5's soil water** is read against ERA5's own soil map on every route; the two maps differ at 9 to 13 % of land.
- **The surface of dry ground** in RUC starts from GFS, ECMWF and ERA5 has the share of the water below it that HRRR's has. It
  began with about twice as much.

## Physics

| Part | Before | Now | Where measured |
|---|---|---|---|
| Thompson, RCON: dryness at which ice at +3 C stops melting, over the balance, 1000 / 700 / 500 hPa | 1.25 / 0.87 / 0.63 | 1.00 / 1.00 / 1.01 | built columns |
| TEMPO 3.2.5: mean density of graupel after 2, 4 and 6 h | 486, 520, 499 kg/m3 | 438, 458, 447 | 1,000 km at 3 km, 15 March 2025 18 UTC, HRRR start |
| The same: cells over 50 dBZ after 2, 4 and 6 h (radar 276, 124, 129) | 677, 662, 626 | 590, 630, 517 | the same |
| MYNN before WRF 4.8.0: height the plumes reach after 2 h | 820 m | 881 m | 900 km at 3 km, the same day, Thompson 28 |
| MYNN `wrf_480`: cloud water of a plume at 700 hPa, 14 g/kg (right: 4.18) | 3.92 g/kg | 4.18 | one parcel |
| Grell 3D (`cu_physics = 5`): water of its rain lost | 2.9 and 4.1 % | under 0.02 % | 12 km domain |
| RUC's ground: evaporation at a moist noon | 4 to 6 % too little | | columns, Iowa and Georgia |
| Dry sand over wet sand: water made in six hours | up to 4 mm in 96 of 40,876 cells | none | Georgia |
| Outermost row at outflow: share more than 1 K beyond driving data and model | 7.0 %, largest 7.2 K | 4.8 %, largest 1.1 K | 12 km Gulf case |
| CAM longwave at the ground, plain against strict | up to 0.28 W/m2 | 0.0002 | 400 real columns |
| Sea skin (`sst_skin = 1`) in 40 mm/h of rain | no cooling | 0.26 C cooler | columns |

MYNN's change adds sunshine: on that March afternoon 5 W/m2 more where no rain fell, and the 2 m error at stations rose by about
0.02 K in the two hours of the strongest sun. `WOOF_THOMPSON_CLOSED=0` leaves the melting repair out for `mp_physics` 8, 28
and 38.

**The HRRR suite's albedo and cloud sizes.** Iowa and Minnesota, 21 May 2024 18Z, 6 h at 3 km from HRRR: HRRR's sizes of liquid
cloud take 4 % of the sunlight at 19Z and 2 % at 00Z. Against 29 airports (174 reports) the mean size of the 2 m temperature
error went from 1.47 to 1.50 C with the land repairs together, dew point from 1.24 to 1.28: no gain and no real loss on that stormy
day. USGS land classes cannot be read by that albedo; the run then asks for `alb_sol = 0`.

**RAP's settings in the 4 to 15 km suite.** `radt` 20, `w_damping` 1, `epssm` 0.1 (raised on steep ground). Two pairs at 12 km from HRRR
starts drew the same maps. No RAP start was run with them.

Also repaired: a step gone unstable ends the run (3 km with a 45 s step on purpose: it stopped 117 s into the forecast); Thompson 28
takes no more droplets from a level than it has; P3 and Milbrandt-Yau give the ground all the rain the column loses; cloud sizes in the
first radiation call for fourteen more schemes; NTU keeps small hail as WRF does; open water beside ice in WRF 4.8.0's MYNN
surface layer; `radiation` on output times under strict numerics.

## WENO transport

What it is for, how to turn it on and what it costs: [dynamics-options.md](../dynamics-options.md#fifth-order-weno-everywhere).
Strict numerics gives the words of WRF 4.7.1's own routines: 0 of 7,595,328 differ in built cases and 0 of 29,767,500 in calls
taken from whole native runs. The default single-precision form is within 9e-8 of WRF in every face flux (relative rms). Beside native
WRF 4.6.1 over 2 h on the southern Plains (25 May 2024 18Z, 3 km, 150 x 150 x 49, the same start and edges), what WENO changes in
vapour is the same in both models (correlation 0.995). WRF's WENO options are in the WRF source; whether they improve a
forecast against observations was not measured.

## The 10 m gust

The gust is the lower of a turbulence gust and a surface-layer gust, for every boundary-layer scheme, on maps, in GRIB2, point
columns and ensembles. `woof export-grib2 --gust tke` or `similarity` writes one alone. Mean error in m/s at airports that
reported a gust:

| Case | Reports | Turbulence | Surface layer | The lower |
|---|---|---|---|---|
| 25 May 2024, MYNN, 3 km | 178 | 1.52 | 2.91 | 1.40 |
| 25 May 2024, YSU, 3 km | 186 | 1.79 | 2.93 | 1.59 |
| 10 Dec 2025, MYNN, 3 km | 167 | 4.59 | 2.33 | 2.30 |
| 22 Dec 2026, MYNN, 3 km | 773 | 2.81 | 1.63 | 1.62 |
| 29 Oct 2026, MYNN, 2.25 km | 70 | 2.09 | 2.05 | 1.57 |
| 28 Jul 2026, MYNN, 3 km | 34 | 1.10 | 2.61 | 1.10 |

Eight more cases read the same way.

## Ensembles

- **A lost member.** Four members on a card, one made to fail at hour 3: the run ended as finished in 192 s, its maps said "3 of 4
  members", and `woof resume` ran the lost member again in 65 s. The run still ends as failed when fewer than half of the
  members, or fewer than two, finish.
- **Stop and go on.** Two members at 3 km stopped after hour 2 and taken to hour 4: 2,864 maps and every value of the combined
  files are the same as without a stop.
- **Chance maps.** Of 2,469 separate areas with a chance in a ten-member run, 1,187 were not on the map; now all are. 99.5 % of the
  picture has the colour of its class on the key, where 93.2 % had.
- **Matched mean.** No cell gets more than its strongest member there or less than its weakest, the rule of NOAA's HREF.
- **Cycles.** A ladder ensemble planned with 3.0.19 and planned again with 3.1 gets other members, because the random
  numbers now follow the cycle.
- An ensemble's sounding says that its tables are the averaged profile's and lists the members' own range.

## Configurations, folders and long runs

- `woof import-namelist --source NAME` and `woof go CONFIG --source NAME` write the `[fetch]` table from the configuration's
  own start, length and outer domain.
- A WRF namelist with `gwd_opt = 1` runs: ELVMAX is made from the terrain, because no geography dataset holds it.
- GFS, RRFS and 13 km RAP files that an earlier version left in a folder stay there; a run fetches its own, with cloud, rain,
  sea-ice thickness and leaf water, into a folder beside them.
- With the adaptive clock, tiles, several cards and their checkpoints keep the step a radiation field was made on. A run there
  stopped for stale radiation after its step was halved.
- A WRF-input run that does not fit on the card streams through host memory. A setting given twice in a file is refused by name.
- The report and the output files name the transport (`MOIST_ADV_OPT`, `SCALAR_ADV_OPT`, `TKE_ADV_OPT`) when WENO is on.

## Everything else, by area

### Changed

- **A forecast with nothing set runs with WOOF-ArWen+ and every fast part on**, its kernels in binary32 where that was
  measured to give the same fields. The old path: `WOOF_FAST_DEFAULTS=0`, or one part by name (`ARWEN_PLUS=0`,
  `WOOF_BINARY32=0`). One 6 h 3 km forecast (300 x 300 x 49,
  HRRR start, 16 GB card) took a median 97 ms between steps against 163 ms with 3.0.19, station and radar scores within
  a few hundredths. [regional-fast.md](../regional-fast.md), [arwen-plus.md](../arwen-plus.md).
- **A first forecast downloads the land data under its own domains, not the whole world:** 73 MB instead of 2.2 GB for
  the README's; `--config FILE --tiles` fetches them ahead for an offline computer.
- **Default history files leave out eleven 3-D fields a scheme keeps for itself**, as WRF's do: `EXCH_H`, `EXCH_M`,
  `TSQ`, `QSQ`, `COV`, `SH3D`, `SM3D`, `QI_BL`, `RTHRATEN`, `RTHRATLW`, `RTHRATSW`. `[output] preset = "full"` writes
  them.
- **Nine physics suites have plain names**; the old names are still accepted. docs/public/PHYSICS.md.
- Runs from GFS, GDAS, ECMWF open data, ERA5, RAP, RRFS, GEFS, NARR, ICON-EU and ICON start with the cloud, rain and
  snow the source publishes, also through the edges. `[ingest] cloud_fields = "wrf"`, the default under strict numerics,
  gives WRF's start back. HRDPS, RDPS and GDPS bring soil ice.
- HRRR's packing loses the number of some thin rain and ice; a start sizes them from their mass, and dots of up to 102
  dBZ leave the first map. Rain and snow of pressure-level sources reach the ground, ECMWF snow is no longer lost, GFS
  starts of 2021 to February 2023 bring cloud, and the first map's 2 m temperature is on our terrain.
- **Sea ice and lake ice start with the source's own snow**; strict keeps WPS's bare ice.
- **Sea ice starts at the source's own thickness**, not 1 m (docs/public/SOURCES.md): on one day over Hudson Bay its
  surface was 1.57 K off GFS's own forecast, now 0.53 K. `GRDFLX` over it is the heat it conducts. HRRR's ice keeps its
  inner temperatures and takes GFS's share and thickness (below).
- With sea ice in the domain, the ocean options cool the open sea's surface too.
- **Leaves start with the source's own water**, up to 0.5 mm, from HRRR, RAP, RRFS, GFS, GDAS, GEFS, NAM and NARR, not dry;
  in RUC the water of leaves that are gone reaches the ground.
- **Thin sea ice keeps its brightness**: a tenth of a cell was 0.18 too dark.
- **Maps of a very large frame take less memory**: 70 million points need 6 GB, not 19.
- `woof verify-ensemble` scores 2 m temperature and dew point at the station's height, as the single forecast's scores
  do.
- **A lake under a cold skin runs as water in the surface layer too**, not with the ice class around open water (50 of
  577 lake cells near New York from HRRR). `GPUWM_WRF_EXACT=1` keeps WRF's rule.
- Small frozen lakes start as ice from every source: the daily observed analysis, unless the
  source has its own (ERA5, HRRR, RRFS). HRRR and RRFS ask it for the lakes they hold below freezing without ice.
  `[ingest] lake_ice = "wps"` keeps the source's.
- **Southern Lambert and polar grids turn their winds the right way**; up to 21.8 degrees off at Buenos
  Aires. A case prepared by 3.0.19 or older is refused there. Prepare it again: `woof go CONFIG.toml --prepare-only`.
- **The HRRR suite runs what NOAA's HRRR runs:** sunshine that follows the sun between radiation calls,
  terrain drag, aerosol, the lake model, partly frozen water, blended land types.
- **New files at 4 km and finer take longer steps**, up to 36 s at 3 km and 12 s at 1 km, with WRF's implicit vertical
  advection on: 40 to 46 % fewer on three storm days with `terrain_clock = "pinned"`; wind errors up to 0.11 m/s larger.
  Strong wind at crest height takes less: a 3 km start from HRRR keeps to the 24 s 3.0.19 allowed there. Steps with 3.0.19
  and now, with the file `woof domain` writes: 1,093 and 677 in 6 h over Iowa (33 s at most), 926 and 914 in 6 h on
  15 March 2025 in the South (slope 0.16, 48 m/s), 610 and 610 in 4 h over Washington's Cascades (slope 0.42, 45 m/s).
  A strong jet shortens it too: 29 to 32 s over the Midwest and the mid-Atlantic coast on 13 January 2024.
  `--clock fixed` and existing files keep their step.
- **The model top is open by default, as in WRF and HRRR**. A file that states `top_lid = true` keeps its lid.
- **`woof domain` chooses convection by each grid's own spacing:** Grell-Freitas at 4 km and coarser, none finer.
- New files take hourly edges from GFS (to hour 120) and ERA5.
- `--cycle latest` with no source runs from HRRR inside its area and GFS elsewhere, not a six-day-old ERA5, and `woof
  go --source NAME --center LAT,LON` runs one forecast, not 36 members.
- An HRRR start takes HRRR's own soil types inside HRRR's area (259 MB more on a new machine).
- **`woof import-namelist` takes more of WRF's own files:** moving nests, field lists, history streams and their
  window, columns beyond `max_dom`, `cldovrlp` 1, 3, 4 and 5; a setting with no counterpart warns.

### New

- **`woof run --analysis` starts runs with nests.** What an outside analysis changes on the outer domain is carried
  onto each nest's own start, or forced over its window (`--iau on`) in every nest, at a restart too.
- **`woof fire-danger RUN`** maps the Canadian, Keetch-Byram and US fire danger indices of a finished forecast at local
  noon (docs/public/FIRE-DANGER.md); **`woof surge`** its storm surge; `woof hydro demo` runs the river model over the
  Lower Colorado.
- Opt-in: `flag_sm_adj = 1`, WRF's own way from GFS's or ECMWF's soil layers to RUC's levels, runs.
- Opt-in: `mp28_aerosol_source = "analysis"` (HRRR's own aerosol, 59 MB more an hour) works from `go`, `prep` and `fetch`.
  docs/public/CONFIGURATION.md.
- The physics set for 4 to 15 km grids is back: the 3 km suite with Grell-Freitas cumulus and RAP's own filter and
  vertical advection, radiation interval, damping and off-centring. New suites: Noah-MP with Thompson under YSU or MYNN, and `tempo-mynn-mynn-ruc-rte-rrtmgp-v1`
  (RRFS v2). Pleim-Xiu land runs from every source; `fetch-tables --schemes rcon` builds RCON's table.
- `woof href`, `woof hiresw` and `woof sref` (experimental): HREF v3-style CONUS ensemble products from HRRR, RRFS v1
  and woof members, a HiresW ARW domain and the SREF ARW members, each past NCEP's hours (48, 87) when asked.
- Cards of compute capability 7.5, 8.0 and 8.6, and Windows, get ready-made kernels.
- Outside the United States maps are drawn in C, millimetres and centimetres; `--units us` or `--units metric` chooses. A
  theme file's own steps are read as inches and F and converted there, unless it says `"units": "metric"`.
- `woof resume CONFIG --hours N` runs a finished forecast longer with its own choices.
- WRF's monotonic moisture transport runs (`moist_adv_opt = 2`, `scalar_adv_opt = 2`).
- `woof sensitivity` maps what a place's rain, 2 m temperature, 10 m wind, gust or reflectivity depends on.
- Chemistry: a cumulus scheme's storms lift smoke, dust and gases (`chem_conv_tr = 1`, WRF-Chem's default and now the
  run's), and EDGAR city emissions are read. A GOCART carbon run survives a trace of negative OC2.
- Morrison microphysics runs a step in 47 ms against 99 ms (12 km, 340 x 260 x 49) for up to 120 MB more memory, and
  HAILCAST 3 to 4 times faster on compute capability 12.0.
- A 3-1 km nest (500 x 450 with 900 x 840) runs 1.6 times faster split over two 96 GB cards than on one. Small nests run
  slower on two; a run given only a card count takes the fastest number of cards up to it.

### Fixed

- **A run no longer waits for ever for a kernel compile.** Under Python 3.12.1 to 3.12.7 (Ubuntu 24.04 brings 3.12.3) and 3.13.0, a run whose
  compile process ran out of memory or crashed stood still without a word; a finished run, or one ended with Ctrl-C, could
  stay open while a large kernel was still compiling. The kernel is compiled once more and the run goes on, or ends. 3.0.19
  has the fault.
- **The columns the card runs side by side stay in step.** On cards of compute capability 7.5 to 9.0 some could fall
  behind the others after a search through the levels. Earlier versions could be affected on those cards: no crash is
  known in a published one, a rare wrong value cannot be ruled out.
- **Thompson (`mp_physics` 8, 28, 38) loses no rain on its way down**: 0.05 to 0.16 % in a step of 18 s, 0.35 to 0.59 %
  in one of 60 s before. **Its rain and snow collect each other with the snow the step has**; WRF's table made 24 % too
  much graupel between 0 and -2.5 C. TEMPO's limits make no water at long steps. `WOOF_THOMPSON_CLOSED=0` keeps WRF's.
- **Cloud schemes keep their water, heat and rain**: a column gives the ground what it loses to 0.1 %. WDM5, WDM6 and
  WDM7 made almost no rain from warm cloud (2 g/kg for 20 minutes: now 0.1 to 2.8 mm); rain fell through the wrong
  layers in Morrison, P3, Ishmael and Milbrandt-Yau; Kessler rained 21 % too little; a trace of cloud ice kept snow from
  sublimating in the WSM, WDM and UDM schemes; WDM and UDM echoes were up to 3.7 dB off; plain UDM over-rained, Deng over-clouded; RCON took more droplets
  from a level than it had. Strict keeps WRF's.
- **Clouds reach the radiation in the size its tables take.** Against GOES-16, sunshine under ice cloud was 85 W/m2 too strong and is now 45. The first call has sizes too. `WOOF_ICE_SIZE=0`, `WOOF_START_SIZES=0`: [regional-fast.md](../regional-fast.md).
- **The top of a storm's anvil is cloud to the radiation.** With MYNN it was clear air, as in WRF. Longwave to space was 17 W/m2 above GOES-16 and is now 13. `WOOF_MYNN_RESOLVED_CLOUD=0` keeps WRF's.
- **Saturation near the tropopause is right in 32 bits.** WRF's fit of it, in Thompson, MYNN, RUC, Morrison, P3 and nine
  other parts, was 0.9 % too high over ice at 193 to 200 K.
- **HRRR and RAP starts weigh their cloud and rain once**, not twice, in the pressure.
- A start from HRRR takes SNODAS snow, HRRR's soil water on its own soil and cells in their right place, up to 1.2 km
  off before; vapour from a published dew point or relative humidity over ice is right.
- **A nest that starts after the run counts hours on its own clock.** After a digital filter the adaptive clock lands on
  its output times.
- A nest's edge relaxes its vertical wind toward the table's own quantity.
- Wind barbs, streamlines and hex winds point the right way at the edges of maps and near the poles, vorticity is taken
  on pressure levels, and rain on melting snow is not drawn as freezing rain.
- **The MYNN surface layers of WRF 4.6.1 and 4.8.0 solve for z/L too** over snow-covered trees in light wind, 1 in 470
  stable land columns of a winter analysis. The heat flux was up to 14 W/m2 off. `WOOF_MYNN_ZOLRI_SOLVE=0` keeps WRF's.
- **High ground gets its whole surface heat flux.** With most land and boundary-layer schemes the air took the flux
  times (surface pressure / 1000 hPa)^0.286, as in WRF: 5% short at 840 hPa, 14% at 590 hPa; five schemes took too much
  over RUC and over high lakes.
- **The air gets the water the ground evaporates.** Most boundary-layer schemes lost or made about 1% of it, GFS v17
  land 14% over snow, and dry ground under the GFS surface layer evaporated like water. Switches: [regional-fast.md](../regional-fast.md).
- Water that drains out of RUC's soil is in `UDROFF`. `GPUWM_RUC_HEAT_BOOKS=1` (experimental, off by default) closes the
  heat of RUC's freezing soil and thin snow; 2 m temperature gets better on some nights, worse on others and by day.
- **With the Noah land surface**, rain on cold, patchy snow makes no hot spots on the 2 m map, rain and snowfall give a
  cold snow surface their heat once, not twice, and new snow no longer sets the whole pack on land ice and sea ice to
  200 kg/m3. Strict keeps WRF's.
- **Convection rains what it takes from the air, and stops in time.** Kain-Fritsch rain fell on until the scheme's next
  call: 8 % too much at 12 km, 33 % at 4 km, over real columns from the whole globe held fixed for three hours (7 % and 28 %
  in the tropics). Other schemes rained 1 to 10 % more or less than
  they took (Grell-Devenyi up to 34 % more), and UW shallow rain was divided by the time step. `mode = "exact"` keeps
  WRF's.
- **GFS v17 on hex:** the drag reads its resolution rows cell by cell on a variable mesh, and the flow round mountains
  comes from the mesh's own ground.
- The GFS v17 suite hands back exactly the water its schemes moved (1 to 2 % too much vapour in the tropics before). Its
  fast form rained 1.5 to 3 % too little at long steps, and its ice below 200 K took up 24 to 37 % too little vapour;
  rain launches NOAA's gravity-wave flux, whose diffusion no longer heats the column; SAMF convection makes no water.
- GFDL radiation (99) sees convective cloud again.
- Geopotential is advected along x beside a forced edge as along y; at an outflow edge's corners each wind follows the
  side it crosses.
- **Over terrain the sixth-order filter (`diff_6th_opt`) smooths temperature itself, as WRF's does.** Through 3.0.19 it
  smoothed the departure from a base state that follows the ground: up to 2.7 K/h different at places on a 12 km start.
- `diff_opt = 1` mixes from the base state, as WRF does; from 2.8.3 to 3.0.19 it mixed from the start's own pattern.
- Thompson (`mp_physics` 8, 28) beside a convection scheme gives convective rain one number of drops, whatever the time
  step; from 2.9.10 to 3.0.19 an hour of it got 22 times too many at 60 s.
- The horizontal mixing cap of `km_opt` 2 and 3 counts the slope of the levels; a mass the edge adds to a column brings
  its heat.
- **The ocean options keep the heat and salt the surface gives the sea**, storm surge lets a tide in and a wave out
  through the open edge, and the GFS sea skin takes rain as a rate.
- Ensembles: stochastic members each draw their own noise, new every cycle; sets with GFS edges run past HRRR's last
  hour.
- `woof import-namelist`: a list shorter than `max_dom` and the acoustic step count run as in wrf.exe; `cu_physics =
  11` with `icloud = 0` now runs `icloud = 1`, as wrf.exe does. The fast surface sun (`swint_opt = 2`) sees that
  scheme's clouds.
- With `bucket_mm` on, every reader of rain counts the emptied buckets. StormCast starts and exports sit on HRRR's own
  cells.
- The sounding's STP counts the cap.
- HRRR starts from 2014 to 23 August 2016 run.
- SASE takes from the wind what the ground takes (up to 10 % short before), and evaporation feeds the subgrid energy of
  `km_opt = 2`.
- **Wind farms hold their rated power in thin and dense air** (82 to 110 % before); their turbulence
  fields in the files were twice the source.
- **Rivers and lakes keep their water** (`woof hydro`): routing gave out up to 2.8 times the water it took in on long
  reaches, a lake got half its own runoff, and a flood in a river faster than about 2.2 m/s came late (5 h over 100 km).
- **Smoke and fire:** a day's fire smoke adds up to the mass the satellite saw the day before, plumes are recomputed
  every hour, rain washes smoke out at the rate it rains, and dust and carbon age over the whole step.
- Scores: stations colder than -40 C count, station pressure is the measured one, reflectivity errors no longer depend
  on how "no echo" is written, and the 2 m dew point moves from the model's ground to the station's at 0.0012 K a
  metre.
- Gridded radar reflectivity (`woof obs radar grid`) counts the empty gates of a cell in its mean; echo read 1.7 to 2.2
  dB too high on two radars. `rw_nexrad decode` writes the gate codes by default.
- Updraft helicity sees southern storms.
- A domain too large for card or host is refused with the memory it needs; a WRF-input domain too big for the card steps
  in tiles from host memory (`--tiles`).
- `go`, `run`, `run-plan` and `downscale` exit 69, not 0, when a run asked for maps and drew none, or none of its rain
  totals and maxima; the forecast is kept.
- Nests and cards: `woof go` takes the least busy card; storm nests hang off a fixed nest, a moving nest keeps its
  terrain drag, a 500 m nest leaves the coarser grids on their suite, and a downscale split across cards resumes.
- Opt-in: `diff_6th_form = "wrf_461_whole_step"` gives moisture the sixth-order filter's stated
  strength; the default is three times that, as in WRF 4.6.1.
- Experimental, opt-in: `WOOF_FROZEN_SOIL=repaired` brings the frozen soil of HRRR, RRFS and RAP starts nearer to 0 C;
  it is 4 to 6 C too cold at 114 stations. docs/public/SOURCES.md.
- Experimental, opt-in: `WOOF_START_AIR=on` takes the water vapour of the lowest 150 hPa of GFS and ECMWF starts from
  HRRR's analysis inside its grid.
- `woof run --analysis --iau off` lost the analysed temperature under `use_theta_m = 1`, WRF's default.
- **`woof branch` runs a `woof go` forecast on with changed settings**, from the run's own prepared bundle, into
  `OUTDIR/forecast/`.
- Starts from ICON-EU have sea ice, from the newest GFS analysis 3 to 8 hours before the start.
- **`woof go CONFIG` goes on where a late source stopped it.** The same command restores the checkpoint at the seam and
  fetches and prepares only what was missing. `--start-over` starts at hour 0; `--when-late previous-cycle` finishes on
  the cycle before.
- **Hurricane drag reaches the MYNN surface layer** (`isftcflx` 1 to 3), and `woof cyclone-setup` writes `isftcflx =
  1`.
- **Output intervals that are not a whole number of steps run**: each frame is written on the first step at or after
  it.
- **`woof downscale` sizes the child for the card in the machine**; it assumed 24 GB.
- A plain ensemble at 4 km or finer inside HRRR's grid is the storm-scale set; `--roster storm-scale-N` takes any N and
  length.
- **Every ensemble draws gusts, severe-storm fields**, pressure and height with their spread, snow, sleet, precipitation
  types, heavy rain and the chance of an event nearby. docs/public/ENSEMBLE.md.
- **`woof resume CONFIG --outdir RUN` continues a stopped ensemble**, every member from its own newest checkpoint, with
  the maps the first run asked for, 24 h snowfall included.
- **The 36-member recipe keeps each member's surface fields and column store, not its full 3-D files**;
  `--keep-member-files` keeps them.
- **A sounding of a single forecast is drawn once, on the model's own levels**, with CAPE and CIN.
- **`radt = 0` is every step**; the run used 12 minutes.
- New Tiedtke, Grell-Freitas, Tiedtke and Grell-3D run without `cudt_minutes`, on the model step.
- **A hand-written forecast file that leaves physics out runs a forecast** on what `woof domain` writes; settings
  nothing reads are named.
- **The single-layer city scheme runs on the default grids, and has a suite**,
  `thompson-mp8-ysu-mm5-noah-ucm-rte-rrtmgp-v1`.
- **Every run keeps its newest checkpoint set**, `woof run`, `resume` and `branch` included, and all take
  `--keep-checkpoints N` (0 keeps every set). docs/public/RESTARTS.md.
- **ECMWF's soil water reaches Noah and Noah-MP as published, as real.exe has it.**
- **A start no longer spreads a glacier's ice over the land round it** (ERA5 at 4 km: land cells under snow the IMS map
  lacks fell from 3,934 to 886).
- **The snow of a start has its source's own depth**; GFS, ERA5, AIFS and others laid their snow water at 200 kg/m3.
- **Snow on sea ice from GFS, GDAS and GEFS keeps its published water and depth**; it had twice the water. `[ingest]
  snow_depth = "wrf"` keeps WPS's rule.
- **The HRRR suite runs HRRR's land settings from every start** (`rdlai2d`, `usemonalb`, `ruc_irrigation`): mean 2 m
  temperature error +4.5 to +3.4 F over Iowa and Illinois in July (62 stations).
- **The 2 m dew point is never drawn or stored above the 2 m temperature**, in any product, as in NOAA's post-processor.
  The model's own `Q2` is unchanged.
- The 10 m wind gust is one formula in every product (table below).
- **Restarts that were refused work:** an HRRR forecast started while its hours were still arriving; a two-way run; a
  run with storm-following nests; a split nest that starts late; a nested run's own checkpoint in a new folder; and a
  restart between checkpoints on an adaptive step.
- Maps: isobars are smooth over hills, highs and lows are marked, southern vorticity and helicity take the north's
  colours, satellite maps count snow and graupel, a temperature has one colour everywhere, and the wind chill map is
  drawn.
- **One map of rain, freezing rain, ice pellets, mix and snow, darker where it falls harder**, drawn by default
  (`var:wrf_precip_type_rate`). `var:wrf_sst` has an ocean scale of its own.
- Maps of regional domains and nests leave out the outer rows the lateral boundary holds, which drew a false frame. The
  history file keeps every row.
- CAPE and CIN are one parcel on the map, the sounding and in the GRIB2 file: the 100 hPa mixed layer, lifted as SHARPpy
  lifts it.
- A wrfout frame draws the severe-storm, PBL depth, hot-dry-windy, DCAPE and lapse-rate maps.
- Hourly maximum reflectivity sees every microphysics step; the hourly mean updraft is a time mean.
- `gfs_v17`: dry-season savanna is no longer too hot (hottest cell 47.6 C, now 39.5, GFS 41.3); TEMPO forms rain over
  the sea with the sea's droplet number, and its limits make no water (a 60 km globe: 4.2 % less rain from resolved
  cloud); a globe's top layer under a low model top no longer warms. Coupled-ocean runs resume.
- Calm, clear nights are no longer too warm: with the RUC land surface, plants insulate the soil, also for existing
  files (`GPUWM_RUC_GROUND_COVER=0` leaves it out): 85 % of grass, crops and forest, half of shrubs and tundra, none of
  towns, bare ground and barren tundra. Measured with 85 % in every cell with some green, 2 m temperature error on a
  Midwest December night went from 1.52 to 1.11 C; a July day got 0.06 C worse, and a windy corner that was already too
  cold went from 1.22 to 1.70 C (8 to 12 kt, 42 reports).
- **RUC's plants transpire by their leaf area** (`GPUWM_RUC_LEAF_TRANSPIRATION=0` leaves it out): on two July days dew
  points err 0.2 and 0.6 C less.
- A 3 km start from a source on pressure levels no longer puts false cold air just above mountains and in valleys.
- `woof sensitivity` holds over longer windows of moist convection with Thompson. How long depends on the storm: 30
  minutes on one 3 km domain, 15 in a young storm. The command checks each gradient against the
  forecast and says when not to use it. The derivative to a trace of cloud ice is now taken at 1e-6 kg/kg;
  `--trace-ice 0` is the exact one, which `adjoint-test` and `Adjoint` in Python keep. docs/adjoint.md, "Long moist
  windows".
- TEMPO's derivative to cloud, rain, ice, snow or graupel where there is none is the one from above, no longer 0, and
  each kind is read without the others standing beside it.
- `woof fetch-tables CONFIG.toml` stages the tables that forecast reads, no others, ISHMAEL's among them.
- **The side of a domain the wind leaves by passes the model's own air out**, and no longer grows a false line of storms
  there (`lbc_outflow = "model"`, the default outside strict numerics; `"forcing"` keeps WRF's zone). A Southern Plains
  night with ECMWF edges: north-side 10 m wind 2.5-3.2 to 3.1-4.0 m/s, HRRR 3.4-4.1.
- A nest that moves keeps its turbulence, soil state and running totals at each move, and takes the parent's land, water
  or ice of the same kind: no streaks, no cold flash.
- `rw_mpas_static --native-subpixels` and `--namelist` read the land use and soil sets beside 180 degrees as stored, as
  MPAS-A does; our repair there stayed on and changed nine cells of a 60 km globe. The default keeps the repair.

### Packaging

- **The native programs are in a package of their own, `recast-woof-rda`**, which `pip install recast-woof` brings at the same
  version (x86-64 Linux and Windows). An offline folder needs its wheel too. woof hex and recast-woof-nam run beside
  it.
- The source archive of a release is on its GitHub page, with its SHA-256 in `DOWNLOAD-SHA256SUMS.txt`, and no longer at
  PyPI. `pip install recast-woof` takes a wheel on every system. docs/public/SETUP.md.
- `recast-woof-data` stays at 3.0.19.
- The GPU extras install 773 MB less: they leave out cuSPARSE, cuSOLVER and cuRAND, which no forecast loads.

## The start, edge and static programs of woof hex

Fixed, in the programs that make starts and edges for woof hex (`rw_mpas_init_v831`, `rw_mpas_init`, `rw_mpas_lbc`). They
stay NOAA's and NCAR's word for word unless a job names a repair (`"corrections"` in the job, `--corrections` on the
command line, `--capabilities` lists them); woof hex 0.8 names all of them in a plain run:
- `ground_pressure`, `level_humidity`, `ground_air`: sources with few levels near the ground (AIFS, ECMWF open data, ICON) keep the
  pressure at the ground, the vapour between two levels, and their own 2 m air and 10 m wind in the lowest layers.
- `level_updraught`: the first `w` follows the hills and not their mirror image.
- `lake_ice_share`: a lake that starts frozen has an ice share of 1, not 0.
- `tempo_graupel`: graupel that arrives by mass alone (HRRR) gets TEMPO's own number and volume in the start, as edge files had.
- `ice_number`: cloud ice that arrives by mass alone (GFS, HRRR over Alaska) gets crystals 0.028 to 0.060 mm wide by temperature, as in
  HRRR's own files. All were 0.1 mm wide, and the rain schemes made snow of them within the hour.
- `--virtual-factor consistent` of `rw_mpas_init` took a constant that is 1 too small, and its air came out 1 to 1.8 % too dense at
  10 to 18 g/kg of vapour. No woof hex recipe uses the option.

Fixed, in `rw_mpas_static` and the RRFS suites' static: a blank pixel of the satellite's plant cover and leaf area is left
out of a cell's mean. It counted as bare ground, and towns held 18 % of plants where the known pixels say 47. A file in the
new form says `rw_mpas_blank_plants = "left out"`; `--native-subpixels` writes MPAS-A's form, byte for byte as before.

Fixed, in the RRFS suites' static: on meshes much finer than 1 km a cell that no sample of the height, soil kind or soil
layers reached held no number for its height and soil shares. It takes the pixel under its centre, as `rw_mpas_static` does, and
the soil mixture does so in both programs. `--native-subpixels` keeps the old form.

Fixed, in `rw_mpas_static albedo-place`: a start on a mesh finer than about 2 km, made by gpuwm 3.0.19 or older with an RRFS suite,
had an albedo of 8 % and a snow albedo of 0 in up to half of its land cells. The tool left those cells; it now mends them.
