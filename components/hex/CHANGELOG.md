# Changelog

## 0.8.0

0.8.0 follows 0.7.13. 0.7.14 and 0.7.15 were not released, so this entry holds every change since 0.7.13. It needs gpuwm 3.1.0 or
later (`gpuwm>=3.1.0,<4`): `pip install -U recast-woof` brings it with its programs and kernels, and beside an older one a forecast
command stops and prints the line that updates it.

### In short

Each line has its measurements and its switches in the entries below.

- Forecast values change in every suite. A plain forecast computes in binary32 on the fast path throughout, and the physics
  carries the repairs listed below on by default. `--physics-mode exact` keeps MPAS-A's own answers and `--numerics strict` its
  arithmetic.
- Starts: the cloud, rain, snow and sea ice of the source from hour 0 and through the edges; valleys, ridges, towns, lakes and
  coasts at their own temperature; soils that hold the source's water; over the US the mountain snow of the national analysis.
- Heat and water add up: the ground's evaporation reaches the air whole, rain no longer shrinks as it falls, melting takes its
  whole heat, and the cumulus schemes give the rain they take from the air.
- Regions: weather comes in whole at the edge, a region uses the idle cards of the machine by itself, and `hrrrv5` regions take a
  third to nearly half less time.
- Ensembles: maps show the storms the members made, with chance, snow, gust, CAPE and hail maps; random physics has the strength of
  NOAA's settings; one folder holds one order; lost members come back when the command is given again.
- Moving regions: a move keeps the air near the ground, the rain totals, the sea and the ice as they are.
- The default global run feels the whole mountains again, and past 24 hours it follows its source's sea temperature and ice.
- A new install loads the prebuilt kernels again, with any release of CuPy and NVRTC. On 0.7.12 and 0.7.13 a first run compiles
  every kernel since 19 December 2026.
- Every forecast keeps a checkpoint, and a run that loses stability goes back to it and on with a shorter step.
- A finished run leaves nothing running in the background; a forecast is scored only when asked.
- A run no longer waits for ever when a kernel compile process dies, or is still at work as the run ends. 0.7.13 can, on Python
  3.12.1 to 3.12.7 (Ubuntu 24.04 has 3.12.3) and 3.13.0.
- Maps: 86 on a global view in place of 15, in full words and one unit system a view, with a map of the line between rain and
  snow and snowfall totals.
- New commands and options: `zoom --storms`, `moving follow`, `--host-memory on` for runs larger than the card, `export --grib2`,
  `--smoke`, `sounding`, `noaa-mesh`, a 240 km globe, regions from the Alaska HRRR and the archived NAM.

### Known limits

- Moving water in parts costs time on storm days. A region of 86,380 cells at 3 km took 11 % longer over 3 hours (`hrrrv5`, 20 s
  steps, more than 500 of 540 steps in parts); a calm day takes no parts. `WOOF_HEX_SCALAR_SUBSTEP=0` turns it off, and a storm
  core may then again make a little ice from nothing. With it on, ice, snow, rain and graupel gain nothing, and cloud water still
  gains a little: 0.05 % of it over the same three hours.
- Four speed switches are off by default: `GPUWM_HEX_HAILCAST_ONE_STONE`, `GPUWM_HEX_FAST_B_OVERLAP`,
  `WOOF_HEX_FAST_TR_OVERLAP` and `WOOF_HEX_HALO_HOT_STAGING`. They were tried on `hrrrv5` regions alone: 3 km, 86,380 cells,
  one hour on two and on four cards, with the same forecast in all 618 fields, and 1.25 km on four cards. A globe, another suite
  and several machines were not tried.
- Some places come out worse than in 0.7.13, and the entries say where: `hrrrv5` over France, Spain and Arkansas on single
  summer days, Chicago on one August night, ice coasts of Hudson Bay on one December day. Over Iowa on the afternoon of 21 May
  2024 the air at 2 m is 0.9 C colder than the airports report 6 hours in, for 0.35 C with 0.7.13, as plants and wet ground give
  more vapour. A winter night over Kansas and a December day in the West come out nearer to the airports in temperature.
- `hrrrv5` makes too many of its storms strong, and edges that come every six hours bring false storms (docs/known-issues.md).
- A forecast that goes unstable can hold the card without end inside its microphysics: no new step is printed and the card stays at
  full load. End the run and start it again with a smaller `--dt`. gpuwm did so before 3.1.0, at 3 km with a step of 45 s taken on purpose; no hex run has
  shown it (docs/known-issues.md).
- No hex forecast has run yet from the prebuilt kernels for cards of compute capability 7.5, 8.0 and 8.6.
- A first run with `--numerics strict` compiles its boundary-layer kernel on the machine, as it is not among the prebuilt ones:
  MYNN-EDMF (`hrrrv5`) about 13 minutes and 40 GB of main memory, MYNN (`convection_permitting`) 7 to 14 minutes and 9 GB. A
  default run needs neither.
- `moving follow` with its defaults (290,562 cells) needs a card of more than 32 GB. On a 32 GB card it put the rest into the
  computer's main memory, reached 90 GB of it and was ended by the system before its first hour. Take a smaller region there
  (`--fine-radius-km`).
- A region that follows a storm with WOOF-ArWen's physics (`--physics-suite arwen_mpas_column`) needs more card memory than the
  command asks for. One of 102,914 cells at 3 km was let on with 11.1 GB free and stopped, out of card memory, before its first
  map. On a whole 32 GB card such runs held 25 to 32 GB, and one of four segments stopped at a move. Give it a 32 GB card to
  itself, or take a smaller region or another suite. If it stops, the same command goes on from the last saved state, every 12
  hours unless `--seal-every-hours` says otherwise.
- A restart on an analysis takes the analysis's ground. The analysis files of recast-woof-rda 1.2.11 and older hold no ground colder
  than -33 C, so in such cold use the recast-woof-rda released beside this version.

### Starts: the air, its cloud and rain, the edges

The repairs of the start and its edges have names, on one page: docs/start-corrections.md. `WOOF_HEX_START_REPAIRS=none`,
`--physics-mode exact` and `--numerics strict` leave them out.

- Ridges are no longer too cold at the start, from sources on pressure levels (GFS, GEFS, IFS, AIFS, ERA5). Ground above the
  source's own took the source's skin, soil and 2 m temperature by a fixed 6.5 K per km; it now takes the fall of the source's own
  air, 6.5 K per km at most, so it starts warmer than before or the same, never colder. Western airports and slope stations 50 m
  and more above the source's ground, 19 December 2026 12Z: -3.8 K (5.5 rms) to -2.5 K (4.1) with AIFS, 420 stations; -2.4 K (4.0)
  to -1.5 K (3.1) with GFS, 413. On the hot afternoon of 26 July 2026 00Z they stay level: 2.4 to 2.3 K and 2.8 to 2.7 K rms.
  Eastern hills, 22 December 2026 12Z, 17 stations: -5.2 to -1.2 K. After one hour of forecast little of it is left: 3.55 to 3.44
  K rms over Oregon and northern California, 3.67 to 3.54 K over Colorado (19 December, AIFS). Ground below the source's keeps 6.5
  K per km. `WOOF_HEX_RIDGE_TEMPERATURE=fixed` or strict numerics leaves it out.
- Starts and edges from AIFS, ECMWF open data and ICON (four to seven levels in the lowest 3 km): the pressure at the ground is no
  longer 0.3 to 0.7 hPa too low on high ground, the air between two levels no longer 7 % too moist, and the lowest layers begin
  with the source's own 2 m temperature, dew point and 10 m wind. Starts from GFS, GEFS, ERA5, ICON-EU and HRRR keep these fields
  bit for bit.
- A start over hills begins at rest with its ground. The first vertical wind had the sign of the wind along the levels reversed: the
  first map showed air sinking where the wind climbs a hill, by up to 1 m/s. The forecast puts it right within minutes. All sources.
- A start has the water vapour of its source. Sources that give relative humidity were read through another saturation curve than
  the one that made it: a GFS start held 0.15 kg/m2 more than GFS on the global mean and 11 % more at 100 hPa; now 0.004 and 0.02
  %. An AIFS start has vapour above 50 hPa, where it had none. Heights that a source gives as geopotential are divided by that
  centre's gravity (10 m at 10 hPa). A level that is part the source's and part GFS's holds the two sources' own vapour in those
  parts (ICON-D2's 250 hPa held 23 to 33 % too much). Strict starts keep MPAS's own recipe. tests/test_start_vapour.py,
  docs/init-sources.md.
- A start carries the weight of its cloud and rain once. The surface pressure of HRRR and the other sources already holds it,
  and it was added again: 47 Pa too much on average in a 3 km Iowa start from HRRR, and 166 Pa under heavy cloud; it is now
  within 3 Pa. HRRR's level heights come from its own pressure, not from the published heights, which leave cloud out.
- Boundary files carry the weight of their cloud and rain as the start does; the edge pressure was up to 215 Pa off in storms.
- `hrrrv5` boundaries bring graupel with its volume. It came over the edge without one and was read as the densest class.
- RUC's nine soil levels are read from a four-layer source with each layer at its middle: soil temperature 0.6 to 1.6 m down
  is within 0.4 K where it was 1.6 to 2.8 K off, and 18 mm of soil water is no longer lost.
- A region starts with the cloud and rain its source publishes, on every physics, and its edges bring them in for the whole
  forecast. The edges carried water vapour alone from every source, and a start from the IFS, ICON or ERA5 had a clear sky. GFS,
  HRRR, RRFS and RAP give cloud water, ice, rain, snow and graupel by level, ERA5 cloud water and ice; the IFS and ICON give
  column totals, which go into the moistest layers under the source's own cloud cover. The bundled `rw_mpas_lbc` writes them into
  every boundary time; `WOOF_HEX_SOURCE_CLOUD=off` brings back the clear edges, and edges made in exact mode are the same byte
  for byte as with 0.7.13 (two regions, from GFS and from ECMWF's AIFS, 184,111,334 values). For this change alone, 3 km from the
  IFS, 47.5N 123W, 18 December 2026 18Z, against the IFS: cloud cover error at hour 3 18.1 to 6.7 %, sunshine error over hours 0
  to 3 59.8 to 30.2 W/m2, 6 h rain in the inflow rim 0.38 to 1.10 mm (IFS 2.05). 3 km from GFS, Great Lakes, 20 July 2026 18Z:
  cover error at hour 3 13.7 to 12.1 %, 6 h rain in the inflow rim 0.18 to 0.31 mm (GFS 2.94). With the IFS's cloud in the start
  alone, as the mean absolute error of 2 m temperature in 3 km `hrrrv5` forecasts: over Iowa on 28 July 2026, 15Z to 00Z, about 62
  stations, 4.17 to 3.43 C (dew point 4.14 to 3.76 C); over eastern France on 7 July 2026, 09Z to 18Z, 38 stations, 1.64 to 1.74
  C, with `--ruc-soil-step top-kept` in both runs, which is not the default; there on 18 December 2026, 03Z to 12Z, up to 38
  stations, with the default soil step, 1.27 to 1.17 C (dew point 0.71 to 0.69 C). `WOOF_HEX_SOURCE_CLOUD=off`,
  `--first-guess-hydrometeors no` and strict numerics leave them out. tests/test_column_cloud.py, docs/init-sources.md.
- Cloud of a source that gives a column total and no levels, GFS among them, is laid at the height it has there: a cold layer
  takes less of it than a warm one. The cloud of a GFS start stood 60 hPa too high, with twice the ice above 400 hPa.
  tests/test_column_cloud.py, docs/init-sources.md.
- Regions from ECMWF's 0.1 degree files start with ECMWF's cloud and rain, as the 0.25 degree ones do; they started clear. On
  a 3 km region round 47.5N 123W from 20 December 2026 12Z the start holds column cloud in 27,414 of 27,711 cells, a mean
  of 247.0 g/m2 against ECMWF's 252.1. tests/test_column_cloud.py.
- A start from HRRR keeps its cloud at the edges. It had 6 % less cloud water and 13 % fewer droplets than HRRR.
  tests/test_projected_intermediate_native.py.
- The thin high cloud of a start from GFS, or from HRRR over Alaska, stays. These sources give cloud ice by mass alone and every
  crystal was taken as 0.1 mm wide, which the rain schemes make snow of: over the sea ice near Nome (3 km, 20 December 2026) 0.5
  g/m2 were left after an hour, where HRRR has 8.2; now 4.9. A crystal is now as wide as HRRR's own are at that temperature, 0.028
  to 0.060 mm.
- Storms from HRRR no longer jump up in the first seconds. HRRR gives graupel by mass alone, and the first step made all of it 5
  mm across: the area over 35 dBZ within 150 km of 41.5 N 94.5 W on 21 May 2024 12Z went from 16 to 30 % in 20 s. The start now
  gives it the number and volume TEMPO itself takes for that mass, as the edge files do, and the area goes from 25 to 23 %, where
  HRRR's own echo has 17. The first map shows somewhat more strong echo than HRRR's; after ten minutes both forecasts are equal,
  and so is the rain of the first hour (`hrrrv5` and the TEMPO suites, 3 km).
- A region or zoom globe started from a REFS member has clouds and rain at hour 0. The member files carry none, and the
  deterministic RRFS that has them was used only with `--start-condensate companion`; it is the default now. One valid time
  is priced at 27.0 GB of host memory in place of 11: on a machine without it the member is built dry, as before, and one
  `START` line gives the reason. `--start-condensate source` keeps the dry start. The same on the Alaska, Hawaii and
  Puerto Rico maps. tests/test_refs_member_start.py, docs/refs-members.md.
- A start from a REFS member has the cloud, rain and snow of the RRFS of the same map again.
- A start from HRRR has the 2 m dew point HRRR publishes. HRRR's relative humidity at 2 m is not that of its vapour, dew point
  and temperature, and the start made its 2 m vapour from it, so hour 0 on the map, the meteogram and in the scores was up to
  1.2 C off in the mean (0.9 C too dry on a winter night, 1.0 to 1.2 C too moist on warm days). The start now forms the
  relative humidity from the published vapour. Strict numerics keeps the published record. tests/test_hrrr_intermediate.py.
- Hour 0 holds the start's own 2 m temperature, moved to the model's ground at 6.5 C per km. It was the value of the first
  physics call. Mean absolute error of hour 0 against stations: northern New York from HRRR, 3 February 2026 00Z, 3.33 to
  1.75 C; northern Borneo from GFS, 19 December 2026 12Z, 1.98 to 1.35 C; Colorado from GFS, the same hour, 3.93 to 3.80
  C; Arkansas from the IFS, 12 August 2026 12Z, 0.86 to 0.94 C. Hour 1 and every later hour are as before. Over calm snow
  the step from hour 0 to hour 1 is larger than it was. A start without the record, or changed after it was made, keeps
  the first call's value, and the file and the log say why. Exact mode writes native's hour 0.
  tests/test_hour0_two_metre.py, docs/declared-divergences.md.
- Hour 0 of a region cut out of a larger start (`woof hex country`, `cull`) has the start's own 2 m temperature, as globes
  and `regional` have. The record of it stayed with the larger start, so the region's hour 0 took the first physics call's
  and its log said the start was made before the record existed. 12 km region off the Carolinas, 20 Dec 2026 00Z: 0.5 C too
  cold on average over land, 4.5 C at worst. A blended start of `country` and `regional` has the blend's own. Later hours
  are unchanged. tests/test_hour0_two_metre.py.
- A region on aerosol-aware Thompson or TEMPO takes its start's aerosol in through the edges. The boundary files carry
  none, so air that came in carried none and its cloud rained at once: north-south bands of 20 to 40 dBZ were drawn in
  from the southern edge over the Gulf on a Louisiana region on the default suite (HRRR, 28 Dec 2024 18Z), where radar
  had none. At hour 4 the area above 20 dBZ there halves (7,487 to 3,780 km2), and the storms inland change by under 2
  %. Exact mode is unchanged. tests/test_edge_aerosol_held.py.
- A start blended from HRRR or REFS inside GEFS keeps the inside's snow, graupel, ice and drop numbers. They were left out
  because a GEFS start has none: the squall line over Oklahoma and Arkansas of 23 December 2026 06 UTC started with 1.7 of
  its 11.9 mm of cloud and rain, and with 28 instead of 62 thousand km2 of echo over 20 dBZ. Blends with GFS outside were
  whole; with IFS outside they lacked snow, graupel and drop numbers. docs/init-sources.md,
  tests/test_blend_cloud_only_inside.py.
- A blended start no longer sends a pressure wave out of its seam. The two winds, mixed over the taper, blew air together
  where neither source does: 1.3 hPa in the seam after 10 minutes and 1.0 hPa in the fine area after 15, gone within the
  hour. This holds for every blend (`hrrr-gfs`, `rrfs-gfs`, ...); the wind of the fine area and the taper changes by
  about 0.6 m/s in the mean and 2.3 at most (HRRR in GEFS, 23 December 2026), the outside not at all. docs/init-sources.md,
  tests/test_blend_seam_wind.py.
- A blended start whose two sources disagree on ice over a lake or a coast runs. The blend averaged the ice fraction but
  kept the water flag of the source that weighed more, and the forecast refused the start ("sea-ice column(s) carry xland
  2 instead of native's 1"). Such a cell now takes its whole ground (ice, skin, soil column, snow, vegetation and soil
  type) from the source that weighs more there. 12 km region round 42.5 N 88 W, `--source hrrr-gfs`, 20 Dec 2026 18Z:
  HRRR had ice on Lake Winnebago and GFS had none. The start's receipt counts these cells (`ice_from_one_half`). Ice in
  both sources keeps the thickness that one of them knows (GFS): HRRR's "none" was averaged in as 0 m.
  tests/test_blend_water_from_outside.py.
- `regional` and `country` with a blend (`--source hrrr-gfs`, `hrrr-gefs`) and `--boundary-cycle` start the outside half from that
  run too, as the globe doors do. They took only the edges from it and asked GFS or GEFS for a run at the start's own hour, so
  HRRR at 21Z inside the 18Z GFS was planned and stopped with HTTP 404 once its mesh was built. Where the outside source has run
  at the start's hour as well, its half of the start now also comes from the named cycle. An hour it does not run, with no
  cycle named, is refused in the plan with the word to add. tests/test_regional_blend_source.py, tests/test_country_door.py.
- A region from a blended start (`country` and `regional`, `--source hrrr-gfs` and the other blends) takes `--geog` on every
  suite. The doors handed the folder on to the blend, which refuses a geography its start does not read, so with
  `--geog` named the suites without a start program of their own (`rrfs_v2_dev`, `mesoscale_reference` and others)
  stopped after the outside start was made. A `country` region on `rrfs_v2_dev` or `rrfs_v2_tempo_candidate` takes a blended start:
  its inside half is made for the suite, with RUC's nine soil levels as the outside half has; it had four, and the two could
  not be joined. tests/test_regional_blend_source.py.
- A region whose start and edges come from different runs (an HRRR start with GFS edges, a GEFS or AIFS member at the edges)
  takes the air of its two outermost rows from the edge files at the start too. Their density stayed the start's for the
  whole forecast while temperature and wind followed the edges. In an HRRR member with GFS ensemble edges the weight of that
  air was off by about 0.65 hPa along the rim, 1.6 at most. In a Florida forecast from HRRR with AIFS edges the pressure
  stood 0.47 hPa too high in the row beside it and 0.18 hPa over the whole region after two hours; both are gone. A start
  and edges from one run are bit for bit as before.
- Starts and edges from ICON, ICON-EU, ICON-D2, HRDPS, IFS with GFS above it, WeatherNext 2 and REFS members have no step in
  height any more where the second model's air begins.
- A forecast whose suite has other soil levels than its start keeps the source's clouds, rain and snow. The plain start has
  Noah's four levels and RUC (`rrfs_v2_dev`, `rrfs_v2_tempo_candidate`, `--physics config_lsm_scheme=sf_ruc`) steps nine, so
  the forecast made the start again, without the options the start program had since learned: from 0.4.10 on it began with
  no cloud water, rain, ice, snow or graupel at all, from 0.4.12 on with land's skin temperature on coastal water and the
  reverse, and without the later steps of a start (lakes, snow depth, the source's own soil water). 60 km globe from GFS 20 Dec
  2026 00Z: cloud water in 78,824 cells of the start and in none of the forecast's, skin temperature different in 12,102
  cells, by 25 K at most. `global`, a `country` region and a start made by `init` or `init-source` without
  `--physics-suite` reached it; `hrrrv5`, the zoom globe, `regional` and every suite on four levels did not. `woof hex init`
  now makes the start again, with the files and choices of its record, and all its fields are those of a start made for the
  suite directly, byte for byte. One line on the screen says that it is done. A start that cannot be made again whole (a file
  gone or changed, the start changed after it was made, no network for the lake analysis the first start has, a blend of two
  sources, whose record names one) stops the forecast with one line that names the command to make it directly.
  tests/test_start_again.py, docs/physics-suites.md.
- `global` and `country` name such a suite to the start they make, so nothing is made twice.
- A `country` region on `rrfs_v2_dev` or `rrfs_v2_tempo_candidate` runs. It was prepared and then refused ("requires 9 RUC
  soil levels; limited-area mesh row ... declares 4"): the door wrote four into the region's row whatever its start held.
  tests/test_country_door.py.
- Aerosol Thompson (the WOOF-ArWen route's, and the scheme chosen over another suite) fetches its monthly aerosol climatology,
  as TEMPO does, and stops with the reason when it cannot. Where the file was not already on the machine it started from
  a made-up height profile without saying so, so two machines could give two forecasts of one command.
  tests/test_init_physics.py.
- A region on the WOOF-ArWen route sets the ice, snow and graupel its boundary files lack to zero at the rim, as native WRF does.
  A region started from REFS member 3 (7 December 2026 00Z, 3 km) showed a straight 35-40 dBZ strip along its west rim,
  with 6.0 mm of rain by hour 2; now 1.6 mm. tests/test_lbc_zero_inflow.py, docs/refs-members.md.

### Starts: sources and choice of region

- `woof hex regional` with no `--source` starts a region anywhere. HRRR covers the contiguous United States and stays the
  start there; a region that reaches past HRRR's grid starts from GFS, and one line says so. Every region outside HRRR
  stopped before. A `--source hrrr` that does not cover the region names `--source gfs` in one sentence.
  tests/test_region_source_choice.py, docs/init-sources.md.
- A region from HRRR runs past HRRR's own last hour. HRRR ends at 18 hours for most cycles (48 hours at 00, 06, 12 and 18
  UTC); a longer run stopped at the plan. Its edges now come from GFS, whose cycle the plan prints. The start stays HRRR,
  and `--boundary-source hrrr` keeps HRRR's edges. A region from RRFS does the same past RRFS's last hour, and takes its
  edges from GFS when asked with `--boundary-source gfs`. tests/test_region_source_choice.py, docs/init-sources.md.
- `woof hex regional` starts from the 3 km Alaska HRRR (`--source hrrr-ak`, cycles since 11 July 2018) and from the archived 12
  km NAM (`--source nam`, 16 September 2021 to 3 November 2026 06Z); both were unknown names. Prepared for real, start and edges,
  at 3 km: a 150 km region round Anchorage from HRRR of 20 December 2026 12Z, and one in eastern Kansas from NAM of 15 April 2026
  12Z. Both end at 50 hPa, so `hrrrv5` and the RRFS suites take the air above from GFS at the same hour (Alaska: cycles from 22
  March 2021, 12 UTC on). An unknown source name is answered with the nearest names instead of the whole table.
  tests/test_regional_sources_alaska_nam.py, docs/init-sources.md, docs/source-matrix.md.
- `woof hex country` takes a blended start (`--source hrrr-gfs`, `rrfs-gfs`, `hrrr-ifs`): the region runs from the
  outside source and the inside one is laid over its start, as `regional` does. It refused and named two steps to run by
  hand. Both commands take the blends with a REFS member inside too: `--member 3` names it, and `--outside-member` names
  the GEFS member of `refs-gefs`. tests/test_country_door.py, docs/init-sources.md.
- `region --source hrrr` with `--boundary-source` of another model starts. It was refused after the whole download,
  because its start asked HRRR's decoder for one hour and the decoder takes no fewer than two.
  tests/test_refs_member_start.py.
- A region from `hafs-a` or `hafs-b` starts again. The storm's name was not passed on, and each start stopped at its
  download with "--source-parameters requires STORM=VALUE". tests/test_mapped_intermediate_grid.py.
- Regions from `cfs` start again. The forecast hours are read from NOAA's bucket first, because NCEI no longer answers for
  the 2025 and 2026 cycles tried.
- `hrrrv5` and the RRFS suites refuse an ECMWF cycle before 12 May 2026 06Z by name, before the mesh and any download.
  ECMWF's open data ended at 50 hPa then, about 20 km, below these suites' model top, and the start failed after the
  whole download. For the IFS the refusal names `ifs-gfs-top`, which takes the air above from GFS.
  tests/test_init_first_guess_check.py.
- A start of `hrrrv5` or an RRFS suite from an AI model that ends at 50 hPa (`earth2-fcn3`, `earth2-sfno`, `earth2-aurora`), and
  edges from a source that ends there (`--boundary-source ifs` with a cycle before 12 May 2026, 06 UTC), are refused at the plan
  with a source that works. Both stopped in the start or edge program, after mesh, download and, for the AI models, their own run.
- A packaged source that cannot be prepared gives its reason. When GFS could not be reached for the air above, woof's version
  line stood there.
- A start from the keyless ERA5 made again in the same folder no longer stops on "rw_zarr: output already exists".
  tests/test_gfs_v17_row_era5.py.
- A start from RRFS on `hrrrv5` over the Great Lakes starts. It stopped at cells of open water for which RRFS publishes a
  soil temperature and no soil water. tests/test_soil_handover_open_water.py.
- A source's other names pick the same physics as its own: `--source ecmwf` ran another set than `--source ifs`.
- A forecast prints what its start was made with, and who chose it: the soils the water was read on, the snow's depth, the
  source's cloud (lines that begin `START SETTING`). docs/init-sources.md.
- A region whose edges leave HRRR's grid starts from HRRR inside it and GFS outside it, when its centre is on the grid and the
  start is a GFS cycle hour; one line says so. A 300 km region at Miami or Seattle started from GFS alone, or was refused with
  `--source hrrr`. tests/test_region_source_choice.py.
- A region started from HRRR keeps each downloaded file once. Every hour was kept three times; a boundary hour's download (about
  0.5 GB) now goes as soon as its intermediate file is written. tests/test_regional_source_prefetch.py, docs/hex-point-hrrr.md.
- `woof hex regional` runs any length: `--hours 6.5` was refused, and so was a nowcast of 30 or 90 minutes.
  tests/test_regional_door.py.
- `woof hex regional` runs on Windows. Every regional forecast stopped there before its start was made, on a colon in the name
  of an intermediate file. tests/test_met_names.py.
- The plan of a region opens with one sentence that gives the spacing, radius, hours and physics that will run. Its first lines
  were those of the template the run began from. tests/test_regional_door.py.

### Water, lakes and sea ice

- A named sea stays along the coast. A start with `--sfc-met` keeps that file's sea temperature in every water cell with a water
  point of the file near it, and the `SST` a first-guess file holds beside its skin is read; it was ignored. A coastal cell that
  takes the source's skin instead begins with part of the land's temperature: on a 3 km start over Florida from AIFS (20 August
  2026 16Z), given the satellite's sea of the day before, 1,405 sea cells within 10 km of land stood 1.9 K too warm that way (2.2
  K rms, 40 % off by more than 2 K) and are now 0.2 K rms off. All suites. Without a sea temperature in either file nothing
  changes.
- Water beside land no longer starts with the land's afternoon heat on `hrrrv5` and the RRFS suites. Their start program
  averages the skin temperature over land and water alike, and the sea temperature it writes is held for the whole run.
  Each such cell now takes the source's water alone, as the other suites do. In a 3 km zoom globe from HRRR and GFS, 10
  December 2026 18Z, 342 open-water cells began above 306 K, the hottest at 321.6 K; now 1 does, at 306.9 K. On every
  suite a water point of the source file that itself holds the land's heat (GFS has some beside islands) is left out.
  tests/test_water_start.py.
- A small lake of a region started from HRRR follows that rule on every suite. Only the RRFS suites did it: Red Rock Lake, Iowa,
  on 21 May 2024 12Z began at 284.4 K on the default suite and at 290.3 K on `hrrrv5`.
- Small lakes start with a lake's temperature and a lake's ice, from HRRR and RRFS by the same rule as in WOOF-ArWen. A lake under
  1,000 km2 kept that model's own temperature for the whole run; open water now starts half way between that and the shallow soil
  round it. Against 41 USGS lake gauges, at five hours from April to December 2026, the mean absolute error is 2.1 C for HRRR's
  own lakes and 1.3 C now. The lake keeps HRRR's ice or open water; one that HRRR has below freezing without ice, under a skin or
  air colder than 271.4 K, begins as NOAA's daily ice map at 1 km sees it, and without the map (one line says so) it is frozen
  where its own skin is under 271.4 K. From ICON the rule for small lakes was skipped, so a reservoir could take the temperature
  of a sea far away. The sea and larger lakes keep the source's. A first guess made by an older version lacks the lake's own skin
  and gives a mean with the shore's. tests/test_water_start.py, docs/start-corrections.md.
- Small lakes freeze by the calendar and not by the hour. Ice was decided by the ground beside the lake at the start's hour: a cold
  night froze 5,035 of 7,233 lake cells of a 3 km winter region where HRRR has 957. A start now asks NOAA's daily snow and ice map
  (0.4 MB), and without it the source's soil. AIFS publishes no ice, so the lakes it holds itself take the map's word too.
- Frozen lakes have ice: the ice share of every lake cell that started frozen was 0, so its skin stayed at the first hour's
  temperature for the whole run and its snow was dropped.
- The Great Lakes start with the day's observed ice and water temperature (NOAA's GLSEA analysis), as woof's starts do;
  they kept the driving model's. A 3 km start over Lake Erie from GFS of 10 February 2026 12Z: mean ice on its 4,020 lake
  cells 0.70 before and 0.91 now. The analysis is fetched when a region or globe holds a cell of the lakes; if it cannot
  be read the start says so and keeps the driving model's lakes. `WOOF_HEX_LAKE_ANALYSIS=off` and strict numerics leave
  it out. tests/test_lake_analysis.py, docs/init-sources.md.
- HRRR's sea ice, which it publishes as yes or no, takes how much of each cell is covered from the newest GFS analysis (1 MB;
  `WOOF_HEX_SEA_ICE_SHARE=off` keeps closed ice).
- Sea ice starts at the source's own thickness on the suites that run woof's prognostic sea ice; it started 1 m thick
  everywhere. GFS, GEFS, CFS, both ICONs, and the ECMWF and AI-model rows that borrow GFS's ice carry it (22 December 2025
  12Z over Hudson Bay: 0.26 m in the middle of the range). NOAA's suites and MPAS's sea ice keep their fixed 3 m, strict
  numerics keeps 1 m. The run's line on its sea ice names the thickness it uses. tests/test_ice_thickness.py,
  docs/init-door.md.
- Ice from an HRRR start keeps the HRRR's own temperatures below its surface. The start program laid a line from the skin
  to 271.4 K by the level's number, about 1.5 to 3 K too warm from 1 cm to 1 m on 1,825 cells of ice round Lake Ontario
  (3 Feb 2026 00Z). Strict numerics keeps the line. tests/test_ice_column.py, docs/init-door.md.
- Sea ice that covers a cell only in part keeps its own temperature, on the suites with the Noah land models (the
  default suite among them). Each physics step took the mean surface temperature of ice and water as that of the ice, as
  MPAS-A v8.4.2 does: with half the cell under ice of 250 K the next step started from 260.7 K. The ice's temperature is
  now taken back out of the mean, with the water at its own. The surface layer already held its half, which was not
  applied without the sea-ice step's; the two now run together, and the lines "RP3 on seaice: slot does not implement
  it" at the start of a run are gone. The step leaves cells wholly under ice, open water and land as they were. Western
  Hudson Bay from GFS, 10 December 2025 12Z, 12 h at 3 km on the default suite: on the 14,462 cells partly under ice the
  skin is 0.12 to 0.21 K colder on average than with MPAS-A's own step, and the 2 m air 0.40 to 0.54 K colder (in one
  cell of twenty by more than 1.2 to 1.8 K); cells wholly under ice, open water and land move by under 0.06 K on
  average, through the air. At the three stations within reach (Chesterfield Inlet, Coral Harbour, Rankin Inlet), all on
  the coast, the mean absolute error of 2 m temperature goes from 1.71 to 1.78 C, with both runs about 1.5 C too cold;
  one case. `--physics-mode exact`, or `--physics-correct-skip RP3`, runs MPAS-A's own step.
  tests/test_seaice_correct_mode_v842.py, docs/manual/mpas-physics-seam.md.
- Ice that covers part of a cell keeps its own temperature in every RRFS suite too, `hrrrv5` among them: their sea ice,
  Noah's and RUC's, stepped from the mean of ice and water, as `mesoscale_reference` did. And
  `rrfs_convection_permitting` and `rrfs_mesoscale_reference` get the corrections their namesakes have on land: snow that
  holds heat (RP12), city ground (RP10), and NOAA's limit on stable air in the MYNN surface layer (RP11, the first of the
  two).
  `--physics-mode exact` keeps the fork's own words, and `--physics-correct-skip` takes any of the four out.
  tests/test_rrfs_shared_surface_corrections.py.
- The open water of a cell that sea or lake ice covers in part gets the exchange of open water (correction SF2, MYNN's surface
  layer). It got that of ice: at -15 C 5 % more heat, 7 % more vapour, and a seventh of the latent heat in the fields.
  Exact mode keeps NOAA's. tests/test_part_ice_open_water.py.
- New snow no longer sets the whole pack on land ice (SD1) and sea ice (SD2) to 200 kg/m3 with the Noah land surface: 0.1 mm of
  snowfall made a pack of 330 kg/m3 1.65 times deeper in one step, and the pack held back 3.2 times more of the heat from
  below. It keeps the density its mass gives, in every suite with Noah's ice and under WOOF-ArWen's Noah-MP.
  tests/test_ice_snow_keeps_its_density.py.
- A `gfs_v17` globe longer than 24 hours follows its source's forecast of sea temperature and sea ice, every six hours:
  GFS's own, or GFS's then CFS's for a source without one. The door says which, and the receipt lists every record taken
  (`gfs_sea_records`). In 0.7.13 such a run kept the start's sea to its last hour without saying so. `--sea start` keeps
  that; strict numerics and runs of 24 hours or less keep it and say why. Five-day 60 km runs of 19 January and 8 February
  2025 took 17 records each and formed and melted sea ice. docs/global-door.md, tests/test_gfs_v17_sea_records.py.
- The slab ocean (`config_oml1d`) stores the heat its surface gives it. In a default run at an 18 s step it warmed by
  0.28 C in two days of 50 W/m2, where 0.04 C is right. Snow falling on open water takes its melting heat from the coupled
  ocean. tests/test_oml_heat_budget.py, tests/test_ocean_coupled_snow_on_open_water.py.
- The mixed-layer and column oceans (options) keep the heat they are given. In 32 bits a step's change was smaller than the last
  place of the temperature: two days of +25 W/m2 stored nothing, or a quarter too much, depending on the step. Snow falling into
  open water now takes its melting heat from it, on both physics routes. tests/test_mixed_layer_books.py.

### Snow

- A start takes the snow depth of its source. Every land model got the source's snow water laid at 200 kg/m3, about
  twice as dense as fresh snow. Mean depth of the cells with snow in one start each: HRRR, 10 December 2025 14Z, 300 km
  round 41.5N 84.5W, 8.8 to 15.2 cm; GFS, the same day 12Z and region, 13.3 to 9.8 cm; IFS, 19 December 2026 12Z, 45N
  85W, 3.6 to 3.9 cm; RRFS, the same day 06Z, 44.5N 87W, 0.8 to 0.6 cm; ERA5, 10 December 2025 12Z, 41.5N 84.5W, 6.3 to
  8.0 cm. The AIFS rows, and IFS cycles before 20 November 2025 12Z, take GFS's snow; its water is now doubled there, as
  in a start from GFS. Where a source gives water only, the snow stays at 200 kg/m3. Two forecasts from HRRR have
  been scored, at 3 km, as the mean absolute error of 2 m temperature with the depth of before and with the new one.
  Northern New York, 3 February 2026 00Z, 03Z to 12Z of that one night, about 60 stations, all on snow: 4.08 to 3.48 C
  with `hrrrv5`, and 3.06 to 3.36 C with `convection_permitting`. The new depth makes the night colder over the snow, by
  2.7 to 3.3 C with `hrrrv5` and by 1.1 to 1.3 C with `convection_permitting`, whose error rises at 03Z and 06Z (2.79 to
  3.45 C) and falls at 09Z and 12Z (3.33 to 3.26 C). Ohio and Michigan, 10 December 2025 14Z, 3 h, 112 stations: 0.60 to
  0.61 C with RUC and 0.74 to 0.75 C with Noah. `WOOF_HEX_SNOW_DEPTH=mpas` and strict numerics lay the
  water at 200 kg/m3 as before. tests/test_snow_depth.py, docs/init-sources.md (a table by source).
- A start over the US takes the snow on the ground from the national snow analysis (SNODAS, 06Z each day), carried to the hour of
  the start with HRRR's hourly analyses. It kept its source's snow, which is far too light in the western mountains. A 3 km
  Colorado start from HRRR of 22 December 2026 21Z on `hrrrv5`, at 223 stations that measured 518 mm of depth: 100 mm before and
  322 now, with a mean absolute error of 426 and 219 mm. Within 200 km beyond the edge of the analysis the correction fades to
  none; water, sea ice and all other land keep the source's snow. A start that cannot read the analysis keeps its source's snow
  and says so. In one 12 h forecast from that start the 2 m temperature error at 34 to 38 stations with snow was 3.7 F at hour 12,
  against 4.0 F with the old snow; at 26 to 30 stations on bare ground 4.6 and 4.8 F. One night; a start blended from two sources
  has not been run on. `WOOF_HEX_SNOW_ANALYSIS=off`, `--noaa-settings` and strict numerics leave it out.
  tests/test_snow_analysis.py, docs/init-sources.md.
- A start on GFS's snow keeps GFS's snow water and depth on sea ice. It had twice the water, because WPS's doubling, which
  brings the water on land nearer to observations, was also taken over the ice, where GFS's files give water and depth at
  its ice model's own 330 kg/m3. On the 120 km globe of 21 May 2024 12Z the Arctic ice had 181 mm of snow water for GFS's
  90.5, and 0.82 m of snow one hour into the forecast for GFS's 0.30. GFS v17 starts were right, and land is unchanged.
  `WOOF_HEX_SNOW_DEPTH=mpas` and strict numerics keep WPS's doubling. tests/test_snow_depth.py, docs/init-sources.md.
- Starts from `hafs-a` and `hafs-b`, from `gfs` with `--storm-merge` or `--source-parameters`, and from the AI models on
  GFS's or GDAS's land had half of GFS's snow water. They now have it doubled, as plain GFS starts do. Read as far as
  the first guess: HAFS-A over Tibet, 27 November 2025 12Z, 3.75 to 7.50 mm on average over snow; FourCastNet 3's row on
  GDAS land, doubled at all 223,439 points with snow. `WOOF_HEX_GFS_SNOW_CONVENTION=raw` keeps the published water on
  every start that takes GFS's or GEFS's snow; GFS v17 starts do not read it. tests/test_snow_depth.py.
- A start from ECMWF fields, ERA5 included, places its snow by height where the source's four points round a cell
  disagree. ECMWF's analyses hold a glacier in single grid points, and the average put their snow and cold ground on
  every cell within 25 km, valleys included. Against the snow cover map of the US National Ice Center over the Alps,
  50,100 land cells at 3 km, starts from the IFS: cells with snow where the map has none fall from 525 to 254 on 7 July
  2026, from 1,528 to 1,464 on 15 April and from 601 to 600 on 15 January. Cells with snow where the map has it go from
  122 to 116 in July and stay the same on the other two days. What remains: some false snow near small glaciers, and
  ERA5 starts near large ice caps, where the rule helps little (Iceland, 7 July 2026: 2,816 to 2,801 cells of 11,838).
  Land ice keeps its snow. `WOOF_HEX_SNOW_BY_HEIGHT=off` keeps the averaged snow. tests/test_snow_by_height.py,
  tests/test_snow_placement.py, docs/init-sources.md.
- A start from ERA5, or from ECMWF's open data before May 2026, gives a glacier's ice to the glacier only, in winter
  too. Cells within 25 km of one began under metres of ice, and the placement by height above took the snow of the
  nearest clear points only where the ground was warm. Cells off land ice under more than 3 m of snow, without and with
  the rule for cold ground: Iceland from ERA5, 15 January 2026 00Z, 1,737 to 153; the Karakoram from the IFS, 15 March
  2026 00Z, 7,488 to 1,196. On cold ground a cell keeps at least 20 mm of its snow and its own ground temperature. A
  point of 0.3 to 1 m beside a glacier counts as one where it holds more than five times the snow of every clear point
  round it that is as high, and in winter a cell as high as a mark keeps its ice only if no bare ground as high stands
  next to the mark: from the IFS over the Karakoram, 15 March 2026 00Z, at 3 km, cells off land ice with more than 1 m
  of snow water go from 651 to 490. tests/test_snow_by_height.py, docs/init-sources.md.
- A start from ERA5 no longer covers high plateaus with thin snow that is not there. ECMWF's analysis takes the satellite
  snow map below 1,500 m only; above it, ERA5's snow under 50 mm now stays only as far as NOAA's daily snow map (IMS) sees
  snow. 120 km globe, 27 November 2026 00Z, Tibet above 3,000 m: 90 % of the land under 1 mm of snow water or more before,
  66 % now; there the map sees 34 % covered, and the cover that land model Noah makes of ERA5's water falls from 49 % to
  35 %. No forecast has been scored with it yet. The map is fetched (0.5 MB, from 2004 on); without it the start says so
  and keeps ERA5's snow, as `WOOF_HEX_SNOW_MAP=off` and strict numerics do. tests/test_seen_snow.py, docs/init-sources.md.
- `hrrrv5` and the RRFS suites melt thin snow as the operational HRRR does. Their RUC land model had the snow of WRF 4.6.1, which
  holds the skin of the whole snow tile at freezing while any of it melts: 3 mm of snow under air of 1.4 C left the skin at 0.3 C
  after an hour, beside bare ground at 1.2 C; with the HRRR's form it is at 1.0 C. Norway and Sweden from the IFS of 19 December
  2026 12Z, 12 h at 3 km, 11 stations: mean absolute error of 2 m temperature 1.33 to 1.15 C, dew point 1.11 to 0.94 C. One night;
  no other has been scored with this release's starts. `WOOF_HEX_RUC_SNOW=ruclsm` brings the former snow back, and strict
  numerics keep it. tests/test_ruc_snow_forms.py, docs/physics-suites.md.
- Rain and snowfall give a snow surface their heat once (LB1), and the surface of sea ice (LB2), in every default run with
  Noah. MPAS-A counts it twice: 6 mm/h of snowfall 9 C warmer than the surface gave it 32 W/m2 too much.
  `--physics-correct-skip=LB1,LB2` leaves both out; exact mode keeps MPAS-A's.
  tests/test_snow_takes_precipitation_heat_once.py, docs/physics-suites.md, "Calm, cold ground".
- Calm, cold ground: snow holds heat, and the air and the ground stay coupled (RP11, RP12), in every default run of the
  suites with Noah. The first step no longer drops the surface of a snow cover to the balance of one step's fluxes, and
  `convection_permitting` keeps z/L in stable air under the limit of NOAA's GFS (`sfc_diff.f`, Zheng et al. 2017).
  Northern New York, 3 February 2026 00Z, 3 km, 60 stations: the 2 m temperature error at hour 1 goes from -3.70 to
  -1.65 C and the night's mean absolute error from 3.29 to 2.98 C. `--physics-correct-skip=RP11,RP12` leaves both out;
  exact mode keeps MPAS-A's. `WOOF_HEX_STABLE_SURFACE=gfs` gives the limit to `hrrrv5` and the `rrfs_v2` suites too,
  where it is off by default: there it made New York's temperature worse (3.48 to 3.71 C).
  tests/test_noah_ground_v842.py, tests/test_stable_surface.py, docs/physics-suites.md, "Calm, cold ground".
- Rain on cold, patchy snow no longer makes hot spots on the 2 m map (the Noah land surface: `convection_permitting`,
  `mesoscale_reference` and the other MPAS suites). Noah froze all the rain that fell on ground below freezing, however
  much, and gave the heat of freezing to the ground. Now no more rain freezes than brings the ground to 0 C, and the rest
  runs through the snow into the soil. One column under 10 mm of rain an hour, air at 0.5 C, 1 mm of snow on a twentieth
  of the ground: 21.5 C at the ground in one step before, 0.0 C now. Exact mode keeps MPAS-A's own.
  tests/test_noah_rain_on_snow.py.
- A start from HRRR on a RUC suite (`hrrrv5`, the RRFS suites), region or country, takes HRRR's own green cover, canopy
  water, snow water and snow depth of that hour, as the blend rows do. It kept the monthly table's green cover (72 %
  over Iowa on 28 July 2026, where HRRR's live cover had 95 %) and a dry canopy. hrrrv5, 3 km, 12 h from HRRR at 12Z,
  mean absolute error of the daytime station reports, table against HRRR's land: Ohio 22 April 2026 (100 stations) 2 m
  temperature 1.33 / 1.30 C, dew point 2.02 / 1.93 C, wind 1.33 / 1.32 m/s; Iowa 28 July 2026 (74 stations) 1.28 / 1.24
  C, 2.13 / 2.12 C, 1.11 / 1.10 m/s. `WOOF_HEX_HRRR_SURFACE=table` keeps the table and a dry canopy, and
  `WOOF_HEX_SNOW_DEPTH=mpas` holds in this step too. tests/test_hrrr_surface_carry.py, docs/init-sources.md.

### Soil, plants and towns

- `hrrrv5` and the RRFS suites start from GFS and GEFS with the water moved to the soils RUC runs on, whose wilting points lie
  above Noah's, as their starts from ECMWF fields do since 0.7.13. At 3 km over Iowa on 28 July 2026 12Z the top metre holds 199
  mm, where 0.7.13 held 173. Measured there for this change alone, against about 62 stations, 15Z to 00Z on that one day, as the
  mean absolute error of 3 km `hrrrv5` forecasts: 1.86 to 1.34 C in 2 m temperature and 5.11 to 4.12 C in dew point. What remains:
  that forecast is still 4 C too dry in dew point, and no other region has been scored. `--soil-remap off` on `init` keeps the
  water as published, as NOAA's code does. Noah, the WOOF-ArWen route and `gfs_v17` hold GFS's water as before. tests/test_ruc_soil.py,
  docs/init-sources.md, docs/rrfs-init.md.
- A start from four soil layers (GFS, GEFS, ECMWF) no longer dries 45 cm of soil where the soil is drier upward. NOAA's code
  takes 25 to 5 % off the top five levels; against HRRR's own columns this left 20 to 4 % too little water from 1 to 30 cm, by
  day and by night, and a fifth too much at the surface. The levels below the surface now keep the source's water, and the
  surface holds HRRR's own share of the water 1 cm down: half in dry soil, all of it near field capacity.
  Starts from HRRR and RRFS files, whose nine levels are read as they are, do not change. tests/test_ruc_soil.py, docs/rrfs-init.md.
- `hrrrv5` and the RRFS suites start their soil water on all the soils of a cell. The land model mixes the soils in each cell
  and the start looked at the most common one alone, so the ground began too wet or too dry where soils meet: the place between
  wilting point and field capacity was off by 0.04 to 0.05 (rms) in Iowa, 0.06 to 0.07 in the Virginias and 0.11 to 0.14 in
  Florida, with no lean to either side. It is now right at every cell. HRRR's own soil levels are taken as they are.
  tests/test_ruc_soil.py.
- Soil water from ICON is moved onto RUC's soils, as the IFS's is; it was copied. Soil water of a land model the table does
  not know is copied with a printed warning.
- ECMWF's soil water reaches Noah, and the WOOF-ArWen route's Noah-MP, as published, as real.exe and native MPAS-A have it.
  Since 0.7.13 a start from the IFS, ERA5 or the AIFS on these land models moved it by the soil-moisture index remap,
  which dries it: ECMWF's wilting point lies well above Noah's (0.151 against 0.066 for a loam). IFS starts on
  `convection_permitting`, 3 km, 12 h, mean absolute error of 2 m temperature against stations with the water moved and
  as published: Spain, 24 June 2026 06Z, 11 stations, 1.67 to 1.21 C (dew point 2.99 to 2.43 C); Arkansas, 12 August
  2026 12Z, 58 stations, 1.43 to 1.43 C (dew point 1.89 to 1.84 C). Water into RUC is still moved, and `hrrrv5` is as
  before. tests/test_source_soil_water.py, docs/init-sources.md.
- A start from the IFS, ERA5 or AIFS on Noah gives no soil layer more water than Noah's soil has room for. ECMWF's soils
  have larger pores, and its water is copied as published: over the eastern Alps, 20 December 2026 12Z at 3 km, 1,946 of
  13,318 snow-free land cells began over saturation in the top 10 cm and shed the excess in the first hour. They begin at
  saturation. tests/test_source_soil_water.py.
- RUC's water on land closes. Of 5 mm of patchy snow that melted in the sun, 0.4 mm reached the soil, the runoff or the air
  and the rest was lost; it all arrives now, so the ground under a melting patch ends wetter and the skin up to 2 C cooler
  once the snow is gone. A pack under plants gave up 1.7 kg of water for each kg the air received, and the soil took a
  night's dew up to 1.7 times. Bare soil wetter than field capacity gave up to 1.6 times the vapour the air receives, and
  what drains from the soil at the bottom, some 10 mm an hour from wet sand, was in no output: it is in `udrunoff`.
  `sfcevp` held the evaporation twice. The pinned RUC and WRF 4.6.1 have all six. Strict numerics and `--noaa-settings`
  keep the pinned form; `WOOF_HEX_RUC_WATER=ruclsm` brings it back. tests/test_ruc_water.py.
- Wet ground gives the vapour it should, in every suite with RUC's land (`hrrrv5` and the RRFS suites). RUC took 0.622 e/p for
  saturated air at the skin, which is 2 % short at 15 C, 4 % at 30 C and 8 % at 40 C on high ground, so wet ground in the sun
  gave 5 to 10 % too little vapour. WRF 4.6.1 and the HRRR have the same line. Two more statements of RUC's ground are put
  right with it: heat that crosses from dry into wet soil, or back, is no longer made or lost on the way (8 to 23 W/m2 in a
  column of sand; ground with frost in it is as before), and dew gives the skin all of its heat, as does frost on snow with
  plants above it (the skin was 0.2 C too cold at 30 % green and 0.5 C at 80 %). `WOOF_HEX_RUC_GROUND_STEP=ruclsm`, strict
  numerics and `--noaa-settings` keep the pinned code's. tests/test_ruc_ground_step.py, docs/physics-suites.md.
- Deep soil no longer drifts by rounding under RUC's land (`hrrrv5` and the RRFS suites). At 1.6 m a time step changes the soil by
  a millionth of a degree and a 32-bit kelvin holds steps of 3e-5 C, so the level moved by up to 0.1 C a day on its own, 0.2 to
  0.6 C in ten days: nothing for a two-day forecast, much for runs of weeks and for soil handed from run to run. Each level now
  takes its change and keeps what a kelvin drops with its freezing flag (`keepfr3d` in the files: 0 or 1, and that rest). Strict
  numerics, `--noaa-settings` and `WOOF_HEX_RUC_GROUND_STEP=ruclsm` keep the pinned form. tests/test_ruc_ground_step.py.
- Plants insulate the soil from RUC's skin, as in woof. RUC joins its skin to the soil 1 cm down with the bare soil's
  conductivity under any plants, so on calm, clear nights the soil held the 2 m temperature up. The part of a cell that its plants
  cover now has a conductance of 10 W/m2/K in series with the soil's, ECMWF's values for low vegetation: 85 % of grassland, crops
  and forest, 50 % of shrubs and tundra, and none of towns, deserts and ice. Bare ground and snow keep RUC's path.
  `WOOF_HEX_RUC_GROUND_COVER=0`, strict numerics and `--noaa-settings` leave it out. tests/test_ruc_ground_cover.py,
  docs/physics-suites.md.
- RUC's crops, grass and forest transpire by their leaf area. The pinned RUC lets a well-watered canopy transpire at 0.8 of
  the potential rate only past a leaf area of 4, and below that at its land class's coefficient, 0.40 for crops and grass,
  so summer maize and soybeans transpired as if they had just come up. The coefficient times the leaf area, between the
  coefficient and 0.8, is the alternative RUC's authors left in its source. 3 km `hrrrv5`, 12 h, mean absolute error of 2 m
  temperature and dew point, before and after:
  - Georgia, 10 July 2025, 97 stations by day: 2.02 to 1.92 C, 2.18 to 1.96 C.
  - Iowa, 28 July 2026, 43 stations: from HRRR 2.14 to 1.65 C, 2.86 to 2.02 C; from IFS 3.26 to 2.58 C, 3.33 to 2.60 C; from GFS
    1.45 to 1.22 C, 3.80 to 2.88 C.
  - Eastern France, 7 July 2026, from IFS, 21 stations, worse: 1.28 to 1.55 C, 1.73 to 1.85 C.
  - Arkansas, 12 August 2026, from GFS, 29 stations, temperature worse: 1.25 to 1.56 C; dew point 2.07 to 2.06 C.
  - Spain, 24 June 2026, from GFS, 7 stations, worse: 1.31 to 1.39 C, 2.10 to 2.34 C.
  Strict numerics and `--noaa-settings` keep the pinned form; `WOOF_HEX_RUC_TRANSPIRATION=ruclsm`
  brings it back. tests/test_ruc_transpiration.py.
- A region or country started from HRRR on `hrrrv5` or an RRFS suite takes vegetation cover, canopy water and snow from
  the HRRR cell each point lies in. HRRR is laid out on a sphere of 6,370 km, not the 6,371.229 km its files state, so
  they came from 0.6 km away on average and 1.2 km at most, and 27 % of the land cells of a 3 km Iowa region had a
  neighbour's vegetation cover. The atmosphere needs gpuwm 3.1.0 for the same fix. tests/test_hrrr_surface_carry.py.
- Towns have their plants. The satellite's blank pixels over built-up ground counted as bare ground: 18 % of plant cover where the
  known pixels say 47, and town afternoons 0.5 to 0.9 K too warm. Every static built here has it, and starts on the published 240,
  120, 60 and 30 km globes are mended from the package. A 15 or 10 km globe's static from an older version is built again once.
- Cities no longer stay too warm on clear nights. With the Noah land surface a city's ground conducts heat as its own soil
  does, the city keeps the green cover of its map and gives off its own heat (RP10, on by default in correct mode, which
  every plain run uses; exact mode keeps MPAS-A's, `--physics-correct-skip=RP10` leaves it out). At 10 city stations in
  Dallas and Oklahoma City on the night of 8 December 2026 (3 km, 24 h, 139 reports) the mean 2 m temperature error went
  from +3.11 to +0.37 C and the mean absolute error from 3.21 to 1.05 C; by day (100 reports) from 1.60 to 1.27 C. Where the
  model already had a city too cold it comes out colder: at 8 stations of Chicago on the night of 6 August 2026 the mean
  absolute error went from 0.85 to 1.04 C (84 reports). tests/test_noah_ground_v842.py, docs/physics-suites.md.
- `rrfs_v2_dev` and `rrfs_v2_tempo_candidate` start from the land the start file carries: albedo, snow albedo, emissivity, green
  range and leaf area. They had one albedo for the whole mesh and 5.1 of leaf area over Iowa in May where the start has 0.9. Over
  the Antarctic ice the albedo is 0.82 instead of 0.64. tests/test_arwen_land_statics.py.
- Surface humidity no longer goes below zero over cold snow and sea ice on MPAS-A's own physics with Noah or Noah-MP
  land. Frost over nearly calm air carried the history's `q2` and `qsfc` negative, as in native MPAS-A (120 km globe,
  hours 1 and 2: `q2` in up to 58 of 40,962 cells, `qsfc` in up to 423). Such a value becomes saturation over ice at
  the skin, or the lowest level's vapour where that is less. Exact mode keeps the native values.
  tests/test_mpas_q2_mynn_bound.py.
- A forecast says in its first lines which soil map and which deep soil temperature its mesh was made from. A mesh made
  here starts with ground about 2 C warmer over land than the same mesh with NCAR's file, and only the `hrrrv5` page said
  so; the region page and the mesh chapter have both differences now. tests/test_hour0_two_metre.py,
  docs/manual/04-meshes-and-static.md.
- Every history of the WOOF-physics route holds the water that has left the land since the start, over the ground and at
  the bottom of the soil (`sfcrunoff`, `udrunoff`), as the MPAS suites' does; `gfs_v17` writes them into `gfs-sfcf` too
  (`ssrun_acc`, `watr_acc`). None of these runs had either, so rain could not be compared with evaporation, runoff and what
  the ground kept. A coupled ocean under `gfs_v17` gets both; the water that drains from the soil was left out.
- The water table of a `gfs_v17` start, the default global run's, is in balance with the soil above it. It stood at 2.5 m under
  all land, and the soil between 1 and 2 m took up 0.053 of water in six hours without rain; now 0.011 (60 km globe, GFS of 8
  December 2026 12Z). Evergreen forest keeps 2.5 m where the balance is deeper. The 2 m temperature at 2,283 stations in
  daylight is as good as before (mean absolute error 1.38 K for 1.37), at 165 in South America a little worse (2.82 K for 2.75).
  Strict numerics and `WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE=0` keep 2.5 m. tests/test_gfs_v17_water_table.py, docs/gfs-v17.md.

### Surface layer and boundary layer

- MPAS suites, heat: over land the air gets the whole surface heat flux. YSU and MYNN diffuse potential temperature and Noah
  gives its flux as energy, so MPAS-A warms the column by the flux times (surface pressure / 1000 hPa)^0.286: 5 % short at
  840 hPa, 14 % at 590 hPa. Correct mode's `PB1`, on by default, on the RRFS suites with Noah land and MYNN-EDMF too,
  and in a large-eddy run with varying surface fluxes. tests/test_pbl_budget_correct_mode_v842.py.
- MPAS suites, water: what evaporates reaches the column. YSU's moisture rates were 0.7 to 0.9 % short by day and MYNN's 1 %
  over, because the moist and the dry mass of a layer were taken for one another. `PB2`.
- MPAS suites, MYNN: dew and frost take their water from the air. Every downward vapour flux was deleted, up to half a
  millimetre in a night. `PB3`. And the column gets the flux the surface gave, not 1.0 to 1.3 % more. `PB4`.
- MYNN-EDMF of the RRFS suites (`hrrrv5`) gives the column the water the surface gave it, not 1.4 % more. `MY6`.
- MYNN's heat adds up (`MY9` for MYNN-EDMF, `PB6` for the MPAS suites' MYNN). The heat of friction arrived 19 to 24 % short, 1.2 to
  1.9 W/m2, because a factor meant for the air above 100 hPa cut it at every height and it was added to potential temperature
  as if it were temperature; and the heat solve made 1.8 to 2.0 W/m2 from rounding in the first half hour, up to 0.45 after
  it. The two partly hid each other, so they are repaired together: the solve now asks for the change of temperature.
  tests/test_mynn_heat_solve.py.
- A cloudy plume of MYNN in `convection_permitting` and `rrfs_convection_permitting` has its right weight (`PB7`). It was too
  heavy, by 0.22 K with 1.9 g/kg of cloud at 850 hPa and 0.72 K with 2.7 g/kg at 700 hPa, so it stopped rising too low. `hrrrv5`
  and the other suites with MYNN-EDMF had it right. After 3 h over north Florida (29 October 2026 16Z, HRRR, 3 km) 7.2 % of the
  columns hold cloud water, for 8.5 % before; the mean 2 m temperature moves by 0.01 K. tests/test_mynn_plume_weight.py.
- The plumes of MYNN-EDMF hold the cloud water they condense (`MY7`), and sea air keeps its aerosol (`MY8`). The heat
  of condensation in a plume was divided by the Exner function: 3.8 g/kg of cloud for 4.1 at 700 hPa, a fifth less in real
  storm-day columns, and plume tops 40 to 70 m low. Over the sea the water-friendly aerosol was cut to 6e8 per kg in the lowest
  100 m at every step, and 29 % of it in the lowest kilometre was gone after an hour off Florida, against 8 % over land.
  Both are NCAR's repairs of November 2026. tests/test_scheme_trials.py. The downdrafts of these plumes
  (`config_mynn_edmf_dd`, off in every suite) had the first fault too, and have the same repair.
- MYNN heats the cloud it fills in once. Where mixing left negative cloud water or ice, the vapour used to fill it gave its
  heat twice: 68 W/m2 too much over a 3 km region of Iowa at 18:30Z on 21 May 2024, a cumulus afternoon, and
  nothing in its early morning. RRFS suites and the MPAS suites with MYNN.
- The MYNN surface layers find z/L, the stability of their lowest layer, wherever their search for it gives up. Over snow-covered
  trees in light wind 19 steps were not enough and the scheme took its first guess, 5 to 9 times too large: 1,801 of the 846,671
  stable land columns of the HRRR's analysis of 24 January 2026 09 UTC, whose downward heat flux was 23 W/m2 too small on average
  and 146 at most. Strict numerics keep the schemes' own. tests/test_surface_layer_root.py.
- 2 m humidity over open sea is MPAS's own again on the MPAS suites with the MYNN surface layer. Since 0.7.6 it was held
  to 1.05 times the lowest model level's, a bound made for hot wet land. Dry air over warm sea has more vapour than that
  at 2 m: on the 120 km globe of 21 May 2024 12Z, one hour in, 170 sea cells (Persian Gulf, Red Sea, Gulf of California)
  had 6.3 g/kg for 8.0 by MPAS and by similarity theory and 7.9 in GFS's analysis, a dew point 3.4 C too low on average and
  10 C at worst. Land and sea ice keep the bound. The forecast itself does not change. tests/test_mpas_q2_mynn_bound.py.
- The 2 m dew point is never above the 2 m temperature. Over cold snow on a calm night the model's 2 m temperature falls with the
  snow while its 2 m moisture stays the air's, and maps showed a dew point above the temperature: in a 3 km run over western
  Hudson Bay (GFS, 10 December 2025 12Z, the default suite) at 280 to 453 of 43,116 cells from hour 3 on, by 1.5 to 1.8 K on
  average and up to 7.2 K. Maps, station scores and boundary searches hold it at the temperature; `q2` in the history files is as
  the model has it (engine patch 0069 of the bundled renderer). tests/test_storm_tracker.py, tests/test_history_refl_q2.py,
  docs/obs-referee.md.
- Strict `hrrrv5` keeps the stability of its surface layer over snow and sea ice. On cards of compute capability 12.0 the
  compiler built the pinned MYNN 6.0 kernel wrongly, and where snow lay under unstable air a column could come back with no
  stability correction, so the strict forecast left NOAA's MPAS from the first step there. The default run's kernel
  (MYNN 6.1) did not have it. tests/test_mynnsfc_neighbours.py.
- The plain MYNN 6.1.1 (`hrrrv5`) forms its tendencies with correctly rounded divisions. The card's approximate division took
  0.003 mm of water a day out of every column and cooled it by 0.001 K a day, always the same way; what is left is 0.0004 K a
  day. 0.2 ms a step. tests/test_mynn_v611_tendency_divisions.py.
- An RRFS suite refuses a `config_pbl_interval` longer than its step, naming it: these suites run their land and boundary
  layer at every step, and each then stepped by the whole interval, 15 times too far at 5 minutes over 20 s. Exact mode
  runs it as given.

### Rain, snow, hail and convection

- Rain of the default Thompson microphysics no longer shrinks on its way down (`WB10`). MPAS-A lets it fall by a density of the air
  recomputed from the new temperature while the model keeps the layer's air: 0.1 per cent of the rain of a 3 km region was lost, up
  to 3.5 per cent in a column under a strong updraft. Exact mode keeps MPAS-A's answer. tests/test_thompson_fallout_mass.py.
- What falls out of Thompson is weighed with the model's own gas constants (`WB10`): every raining column still lost 0.014 % of
  its rain.
- Rain of TEMPO microphysics no longer shrinks on its way down (`TP13`, on by default; `hrrrv5` and the `rrfs` suites). TEMPO
  lets it fall by a density of the air worked out from the step's new temperature while the model keeps the layer's air: 0.06 % of
  the rain was lost in every step.
- Thompson microphysics makes no water or heat. Where rain, snow and graupel compete for the same drops, its limiters cut one
  part of a collection and left the parts it feeds, up to 13 g/kg and 1.7 K in one 20 s step on built columns with every
  species present; and cloud water collected at or above 0 C gives its heat of fusion. Correct mode's `WB8`, on by default.
- Thompson microphysics no longer loses ice crystals where it freezes the last of a cloud below -38 C (`WB9`, on by default).
  With a fixed droplet number the number left over could be minus 100 to 300 per cm3 and was handed to the ice.
- Thompson's rain and snow collect each other at the right speed (`WB12`, on by default). MPAS builds the lookup table of that
  process with another second moment of snow than its own steps use: between 0 and -2.5 C rain and snow collected each other
  14 % too fast and made 24 % too much graupel, 5 % and 7 % at -10 C. The table is made on the card when the run starts and
  checked against its SHA-256. Exact runs read MPAS's own file.
- TEMPO and Thompson microphysics make no water at long time steps (`TP12`, `WB11`, on by default). In dry air just above
  0 C the limit on rain counted melting graupel that graupel's own limit took back a moment later: at steps of 60 s and
  more, coarse meshes, up to 1.5 g/kg in a layer of a built column. Graupel is now limited first there, below 0 C rain, and
  a cut in a process takes its particles with its mass. `gfs_v17` gets the same from gpuwm 3.1.0, which also stops its
  TEMPO from making 2 % of its rain in the fall; exact mode keeps each scheme's own words.
  tests/test_tempo_limit_order.py, tests/test_thompson_limit_order.py.
- TEMPO microphysics (`hrrrv5`, `rrfs` suites) gives the heat of fusion of cloud water collected at or above 0 C (`TP10`):
  a layer could be 0.9 K too cold after one step just under the melting level. Hail returns to graupel with its particles as
  well as its mass (`TP11`).
- TEMPO's corrected snow moments (`hrrrv5`) run with the rain-snow collection table built for them; the two together were up to 83 %
  apart in single entries. tests/test_tempo_rain_snow_table.py.
- Hail and graupel keep the density they should have in TEMPO (`TP14`, `TP15`; `hrrrv5` and the TEMPO suites). Drops that froze
  onto graupel brought their mass and a thousandth of their volume, so graupel turned denser with each of them; graupel
  that dried out gave up its volume at 50 kg/m3 whatever it weighed, and stood at 632 kg/m3 after 20 minutes where 373 is
  right. NCAR has the first repair in TEMPO after v3.2.5. tests/test_tempo_graupel_volume.py.
- Melting snow, graupel, hail and cloud ice take their whole heat from the air in TEMPO (`TP18`; `hrrrv5` and the TEMPO suites).
  They melted with the heat of fusion of 0 C while water froze with that of its own temperature, so melting cooled the air 3.6 %
  too little: 2.9 W/m2 on average over 8,000 storm columns of the Iowa case, 21 May 2024. tests/test_melting_takes_its_heat.py.
- Ice that melts in dry air melts at the right speed (`TP16`, TEMPO v3.2.5, NCAR's repair of 24 November 2026): one term had
  the wrong unit, which made graupel melt 4 % and snow 8 % too slowly in storms.
- TEMPO makes no water from fog and low cloud at long steps (`TP17`): at 300 s a thin layer near the ground passed on more cloud
  water than it held, up to 0.004 mm in a step in one real column of ten thousand. Steps of 120 s and less do not change.
  tests/test_tempo_fallout_mass.py.
- A plain `hrrrv5` run, or any suite on TEMPO microphysics, keeps graupel down to TEMPO's own limit, 1e-12 kg/kg; fast
  numerics dropped it below 1e-9 kg/kg. TEMPO slows the evaporation of rain beside melting graupel, so without the traces
  rain evaporated about half again too fast at the warm points that held one, on two steps of a real 3 km region.
  `WOOF_HEX_TEMPO_TINY_MASS=graupel` keeps the old limit. tests/test_tempo_tinymass_v303.py,
  tests/test_tempo_fast_thresholds.py.
- TEMPO microphysics in fast numerics (`hrrrv5` and the other suites on it) empties a cloud that freezes or melts whole, as
  exact mode does. In 11 % of such clouds about 1e-8 of the water was left; no map showed it.
  tests/test_tempo_step_products.py.
- Snow and graupel melt at the right speed in dry air in Thompson too (`WB14`; every suite with Thompson). The heat that
  drying takes from melting ice was worked with a mixing ratio where the balance needs vapour per volume: a third too much
  at 600 hPa, where nothing melted at 2 C in air just moister than the point of balance, and a fifth too little at sea level.
  NCAR has made the same repair in TEMPO (`TP16` above), not in Thompson. tests/test_thompson_melting_and_fog.py.
- Thompson makes no water from fog at long steps (`WB15`; every suite with Thompson). Cloud water falls in one pass, and a thin
  layer near the ground passed on more than it held: 0.09 mm of water from nothing in one 300 s step of a built fog of 0.5 g/kg,
  40 m deep. Steps in which no layer empties give the same words. tests/test_thompson_melting_and_fog.py.
- WSM6 lets snow and graupel sublimate where only a trace of cloud ice is left. In a 3 km region 106 of 590,645 points of a
  step skipped it, keeping up to 0.04 g/kg of snow and up to 0.15 K of cooling.
- WSM6 no longer loses ice at the top of the model (`WB13`; `mesoscale_reference` and every MPAS suite with WSM6). Ice in the
  highest layer fell into nothing: 0.09 to 0.12 mm of water a 120 s step in a built column with 1 g/kg there. Columns without
  ice in that layer do not change. tests/test_wsm6_lid.py.
- WSM6 runs with its own gamma constants in a default run; rain at the ground was 0.012 % too low.
  tests/test_wsm6_gamma_constants.py.
- Kessler microphysics on the MPAS 8.4.2 suites lets rain fall through layers of their own depth (`KS1`); on stretched
  levels the water the column gave up was not the rain at the ground.
- NSSL two-moment microphysics of the RRFS suites freezes rain at the right rate where it meets cloud ice (`NS1` to `NS3`).
- Kessler, Thompson and WSM6 on the RRFS suites and `hrrrv5` carry the same corrections as on the MPAS suites. Both routes
  run the same scheme, and a namelist that named one of them on an RRFS suite ran it uncorrected.
- Saturation below 210 K keeps its digits in 32 bits in the default run's microphysics and boundary layer. MPAS's polynomial lost
  them: over ice it was 0.95 % too high on average between 193 and 200 K. Strict numerics keep MPAS's text.
  tests/test_cold_saturation.py.
- HAILCAST stays on when the run carries no species of its own: an absent one reads as zero. With no physics it switched
  itself off at the first step, and on Kessler it read other species' values as its ice, snow and graupel.
  tests/test_hailcast_wiring.py.
- The convection scheme stays out of cells finer than 4 km in the storm physics, and off a region finer than 4 km on
  WOOF-ArWen's physics, so a 3 km region runs without one, as HRRR does; an 800 m region ran it in every cell. Over six 3 km
  radar cases the skill of the 20 dBZ area is 0.617 without the scheme and 0.591 with it (HRRR 0.586), and of the 35 dBZ
  area 0.410 and 0.383 (HRRR 0.419). `--convection gf` brings it back. docs/declared-divergences.md.
- Grell-Freitas convection gives the rain it takes from the air. Its plumes did not book the rain that falls and evaporates
  through each layer's faces, so at 10 km and coarser it made rain and heat from nothing: 31 W/m2 on average where deep
  convection ran on a 120 km globe.
- Grell-Freitas and GF-Li convection take from under a cloud the vapour the boundary layer brought there (`WB6`): the supply was
  counted per kilogram of dry air and used per kilogram of moist air, 0.2 to 1.8 % too much.
  tests/test_grell_freitas_supply.py.
- GF-Li (`cu_grell_freitas_li`) keeps the heat of its column. It took the heat that melts its frozen rain and never gave
  the heat that froze it, and a raining column of a 120 km globe lost 28 W/m2 on average, 436 W/m2 at worst.
  `--physics-correct-skip GL2` brings the old column back. tests/test_gfl_closed_column.py.
- Every cumulus scheme (New Tiedtke, Grell-Freitas, GF-Li, Kain-Fritsch, the older Tiedtke) hands its water to the dynamics
  on the dry air it is kept on. The column and the rain gauge parted by 1 to 2 % of the convective rain, most in warm air.
- The shallow convection of New Tiedtke and of the older Tiedtke is supplied with vapour on its own layer mass; it was about
  1 % too strong.
- Kain-Fritsch (`cu_kain_fritsch`) with a convection interval of three steps or more (`config_conv_interval`) goes on
  working. MPAS's own ran it at the first step only, and its rain ended within the first hour.
- Kain-Fritsch keeps the heat of its column. It lost 5 W/m2 on average where it rained and 29 W/m2 or more in one raining
  column of twenty, all in the cold air its downdrafts leave near the ground. `--physics-correct-skip KF2` brings the old
  column back. tests/test_older_cumulus_budgets.py.
- The older Tiedtke (`cu_tiedtke`) and GF-Li (`cu_grell_freitas_li`) are given the vapour and heat the winds bring, which
  they read and MPAS leaves at zero. The older Tiedtke hardly ever started deep convection without them.
- The older Tiedtke rains what it takes from the air. Its downdrafts evaporated more rain than its clouds made, 3 to 4 %
  of its rain made from nothing, and the freezing of its lifted cloud water cooled the air by 2 W/m2 where deep convection
  runs, where it should have warmed it.
- The ice that the default suite's storms (`convection_permitting`, Grell-Freitas) leave in air colder than 258 K brings its heat of
  fusion (`CU2`): MPAS-A hands it over without, and the air pays for it when it melts, 0.2 to 0.3 W/m2 over the globe.
  Exact mode keeps MPAS-A's answer. tests/test_gf_ice_fusion.py.
- ArWen physics on a zoom globe finer than 3 km runs convection in its coarse cells. Any cell under 3 km switched the
  scheme off over the whole planet, so cells of 48 to 96 km made no convective rain; Grell-Freitas runs now in every
  cell of 3 km and coarser with that cell's own spacing, and no scheme runs in the finer ones. Regions whose cells all
  resolve storms (under 6 km) and P3 or ISHMAEL on a region still run without one.
  tests/test_convection_admission_variable_mesh.py, tests/test_ntiedtke_column_row.py, docs/declared-divergences.md.
- `woof hex s2s` runs New Tiedtke convection on its 120 km globe in place of Grell-Freitas, which chills the upper
  tropics on a coarse globe: against radiosondes between 20S and 20N at 250 hPa, -2.29 K after 48 h and -2.57 K after 72
  h with Grell-Freitas and -0.61 and -0.96 K with New Tiedtke, on WOOF-ArWen's physics. A run that names its physics keeps
  it, and a work directory begun with the other scheme is refused rather than continued. tests/test_s2s_door.py,
  docs/s2s/README.md, docs/declared-divergences.md.
- `hrrrv5` on a zoom globe runs Grell-Freitas convection in its cells over 5 km, and says so. NOAA's 3 km settings have none, so
  the 10 to 96 km cells of the 96 to 3 km globe made no convective rain. Regions, exact mode and namelists do not change, and
  `--physics config_convection_scheme=off` takes it out. tests/test_hrrrv5_coarse_convection.py.

### Sun, longwave and cloud cover

- Meshes finer than 5 km work out their radiation every 10 to 15 minutes, not every 30, `hrrrv5` at 1, 2 and 4 km included;
  between two radiation calls the sunshine at the ground follows the sun every step. Over 113 station times at Manhattan, Kansas,
  and Lincoln, Nebraska, on 2 November 2025, together with the sun's true place (next but one), the mean error of the sunshine
  falls from 60 to 36 W/m2, its afternoon bias from +61 to +20 W/m2, and the error of the 2 m temperature from 1.67 to 1.36 C.
- The sun at the ground of `rrfs_v2_dev` and `rrfs_v2_tempo_candidate` follows its height between radiation calls.
  tests/test_arwen_ground_sun.py.
- The sun of every MPAS-physics suite stands where the almanac puts it. MPAS-A's formula was off by up to 1.2 degrees of
  declination (late September) and gave 9 W/m2 too much sunlight on average at the top of the air; both are now within
  0.004 degrees and 0.23 W/m2 for 2024 to 2028.
- The RRFS suites' sunshine at the ground follows the sun between radiation calls, as the other MPAS suites' does. It
  stood still and jumped by 43 to 46 W/m2 at each call at low sun; 17 to 18 W/m2 is left.
- RRTMG shortwave has no layer that goes wrong where the sun's angle meets the layer's own rate of extinction; single
  columns were off by up to 32 W/m2.
- RRTMG takes the carbon dioxide of the forecast's year (425.6 ppm in 2025) in place of 2005's 379 ppm, worth about
  0.5 W/m2 at the top of the air.
- The sun solver no longer puts too much ozone above the model top (`SW5` on the RRFS suites, `RP18` on the MPAS suites). Its one
  layer from the top to space took the ozone of half the top's pressure, where ozone is richest: 175 Dobson units for 149
  under a 22.8 hPa top, and 1.0 W/m2 too little sun at the ground under a clear high sun. It now holds the climatology's mean
  over the layer. tests/test_ozone_above_the_top.py.
- Radiation reads cloud ice and snow at the sizes its tables are laid out in (`RP17` on the MPAS suites, `SW4` and `LW2` on
  `hrrrv5` and the RRFS suites). RRTMG's ice table asks for 1.54 times the radius the microphysics hands over, so cloud ice was
  1.54 times too thick to sunshine and snow of 0.3 mm six times too thin. Against GOES-16 the sunshine at the ground of one
  January day over a 3 km region was 66 W/m2 too much and is 23 too much; a July day is unchanged. The longwave to space is up to
  1.7 W/m2 worse there, because the forecast has too little thin ice cloud. Exact mode keeps the reference's sizes.
  tests/test_ice_size_v842.py.
- The radiation of the default storm physics (`convection_permitting`, under 10 km) reads the droplet, ice and snow sizes
  its aerosol Thompson computes, as HRRRv5 and WOOF-ArWen do; it took stock sizes, as MPAS-A's registry sets
  `config_microp_re` off. A plain suite and exact mode keep MPAS-A's setting; `--physics config_microp_re=false` brings
  the stock sizes back. tests/test_physics_default.py, docs/hrrr-like.md.
- The first radiation call of a run on Thompson microphysics (`convection_permitting`) sees the start's snow, ice and cloud water
  at the sizes the scheme gives them (`RP16`). It took all snow as the finest flakes: over New Zealand the longwave to space was
  150 W/m2 at the first call, 178 now, 175 in the global run the region was cut from. Exact mode keeps MPAS-A's answer.
  tests/test_start_particle_sizes.py.
- The first radiation call of a TEMPO run (`hrrrv5`, `rrfs_v2` and the other TEMPO suites) reads the particle sizes of the
  start. Radiation comes before microphysics in a step, so that call took every snowflake as one of 10 microns and the
  snow of the start was 22 to 32 times too opaque until the second call, 10 to 15 minutes into the forecast. A restart
  and a moved region keep the sizes they bring. Correct mode's `RC3`, on by default. tests/test_start_tempo_sizes.py.
- The same holds for the drop, ice and snow sizes of a start with NSSL or Thompson microphysics on NOAA's suites (`RC3`). Exact
  mode keeps NOAA's. tests/test_start_nssl_sizes.py.
- The first radiation call after a start or an analysis sees the cloud cover of the new air, on both physics routes (`hrrrv5` and
  the RRFS suites with MYNN-EDMF; correction RC4). Radiation reads the cover the boundary layer left behind and runs before it,
  so for one radiation interval an analysis's cloud met the old forecast's cover, and a fresh start had no unresolved cloud:
  the sun at the ground was 30 to 190 W/m2 too strong in the mean over Florida. MYNN's own cover is now formed once before
  that call. A plain restart keeps the cover it carries; exact mode keeps NOAA's order. tests/test_mynn_start_cover.py.
- The top of deep cloud is cloud to the radiation on `hrrrv5` and the RRFS suites (correction `RC2`). MYNN sets its cloud
  fraction to zero from its own tropopause up, and the radiation read nothing else: one hour into a squall line 14 % of the
  cloudy cells were clear air to it, nearly all at 12 to 13 km. Exact mode keeps NOAA's code.
  tests/test_rrfs_resolved_cloud_radiation_gpu.py.
- The short wave of `hrrrv5` and the MPAS suites refuses a column whose land mask is neither land nor water, by name. It has no
  aerosol type, and the optics tables were read at an unset index: the run could die with an illegal memory access. Starts made by
  `woof hex` hold land or water in every column and do not change. tests/test_mpas_rrtmg_sw_aerosol_passes.py.

### Mountains, land use and meshes

- The mountains the default global run's drag feels are whole again. The drag's large-scale statistics came from terrain
  with every shape wider than 20 km taken out, on every mesh, so on the 120 km globe they held 42 m of standard deviation
  over land where MPAS-A 8.4.2 makes 135 m (Rockies 98 for 293, Himalaya 141 for 352, Andes 134 for 465). They now come
  from the unfiltered 2.5-arc-minute terrain less what the grid itself resolves, as MPAS-A and RRFS make them: 135 m,
  correlation 1.000 on that globe, and 0.995 for 0.951 on RRFS's 12 km mesh. Cells under 7 km are unchanged. A statistics
  file made by an earlier release is made anew when a run needs it. tests/test_gfs_v17_inputs_by_identity.py,
  rust/ugwp-oro/tests/large_scale.rs, docs/physics-suites.md.
- The GFS v17 drag blocks the flow below the highest terrain of the cell itself. It took that height from the KIM drag's
  statistics, whose box is twice the cell each way, so a neighbour's peak counted: over the mountains of the 120 km globe
  1902 m above the surface for 1454 m, and 1.6 times the stress of blocked flow over land. The start no longer builds the
  KIM statistics. Applies to the default global run (`gfs_v17`) and the `gfs_v17_drag` option.
  tests/test_gfs_v17_inputs_by_identity.py, rust/ugwp-oro/tests/large_scale.rs.
- The terrain statistics of the GSL drag (`hrrrv5`, the RRFS suites, `gfs_v17`) are taken from the box of terrain nearest
  the cell. A box of an even number of pixels lay half a pixel, about 0.45 km, north and east of its cell, on half the
  cells of a mesh. Error of the small-scale height spread against exact areas: 1.07 to 0.75 m of 5.9 (Oklahoma, 3 km),
  42.8 to 41.6 m of 76.9 (Alps, 1 km), 7.5 to 5.7 m of 33.0 (Colorado on a 15 to 3 km mesh). A file that an older version
  built is built anew. rust/ugwp-oro/tests/box_place.rs, docs/physics-suites.md.
- The terrain statistics of the gravity-wave and blocking drag are taken around their own cell on every mesh made here. MPAS-A
  takes them 0.9 to 1.4 km north and east: 1.36 km off at 3 km, where the terrain's standard deviation was a quarter wrong. The
  published 240 to 30 km meshes keep MPAS-A's (3 to 4 % at 30 km, 2 % at 60 km). Same switches. tests/test_albedo_place.py.
- The drag of small hills on calm nights is the same at every time step (`UG1`, `hrrrv5` and the RRFS suites). It was 37 %
  larger at a 12 s step than at the 20 s it was tuned for, 7 % larger at 18 s and 14 % smaller at 25 s, over 35,874 columns of a
  3 km night. A 20 s step gives the same words as before. tests/test_ugwp_step_length.py.
- A mesh asked for at up to about 1.6 km has its terrain, soil and vegetation in place. The point, region and country
  doors laid the parts of each 30-second pixel from its centre towards the next pixel, so those fields sat 230 to 400 m
  to the north-east of the land use. In the Alps the terrain error against the true mean of each cell was 78 m rms at 1
  km and is 27; at 1.5 km it was 67 and is 17. At 3 km these fields were in place. Stored statics of fine meshes are made
  again. tests/test_prep_store.py.
- Ground albedo and snow albedo lie in their place on every mesh. They sat 1.85 km south-east, as in MPAS-A. On a 3 km Oklahoma
  mesh the ground albedo was wrong by 0.7 % of the sunlight in the mean and 13 % at worst, and is now by 0.15 and 1.8; over the
  Alps at 1 km up to 34 W/m2 of absorbed sun was in the wrong valley. Land cells on a lake shore are no longer nearly black (33 of
  25,057 at 3 km). In starts of `hrrrv5` and the RRFS suites on meshes finer than about 2 km, cells that no satellite sample fell
  into had an albedo of 8 % and a snow albedo of 0, in stripes: 47 to 53 % of the land under 1.6 km, 5 to 8 % at 1.6 to 2.5 km,
  now none. Make such a start again. A start made by an older version, or with NCAR's static, is corrected at the start of the
  forecast in a few seconds. `--physics-mode exact` keeps MPAS-A's fields, `--physics-correct-skip AL1` too.
  tests/test_albedo_place.py.
- Land beside 180 degrees is no longer sea or water-soiled in a mesh made here: a region, a zoom globe, a generated or turned
  mesh. The land use has false water, lake and ice in the columns on that line and the soil data a strip of false water 0.48
  degrees wide just west of it (Fiji, Chukotka); both are read as the land beside them. On a 60 km globe a land cell at 65.4N
  179.7W was sea and eight cells had water for soil; every other cell is the same byte for byte. The ready 240, 120, 60 and 30 km
  globes keep their published files, and a start made on one leaves that water out (below). `--physics-mode exact` keeps MPAS-A's
  reading. tests/test_engine_bridges_bundled.py.
- `global` takes the ready static file of the published 240, 120, 60 and 30 km meshes from the mirror. A first 120 km
  forecast needed the whole geography, 2.5 GiB to download and 31.3 GiB on the disk, to make one 75 MB file that is the
  same on every machine. Where the mirror does not serve the file it is built as before. The README says what a first
  run downloads and holds. tests/test_global_door.py, docs/global-door.md.
- Those files have false water beside 180 degrees, from the land-use and soil data. The start is made without it: 19 cells of
  Chukotka and Fiji on the 30 km globe and one on the 60 km globe are land and no longer sea, and 18 and 8 more have their own
  soil. `WOOF_HEX_PUBLISHED_STATIC=stored` and exact mode leave them as in the file. tests/test_published_static.py.
- Where the mirror does not have the ready file, `global` says so on the screen once and builds the static.
- The default 3 km zoom globe has no pinched cell edge; 35 of 308,352 were shorter than 0.15 of the distance between
  their cells, all outside the 3 km core. An even globe comes out even: at 60 km the cell width ran from 42.7 to 65.3
  km and now runs from 49.3 to 60.7. Generated globes are made again on first use, and a 30 km globe takes 16 s to make
  instead of 9. tests/test_mesh_geometry2.py, docs/mesh-rows.md.
- Two runs building the same mesh's drag statistics at the same time both finish. tests/test_kim_gwd_release_kit.py.
- The prepared-mesh cache keeps a fixed 10 GiB free on a disk of any size. It kept 10 % of the disk, up to 100 GiB, so
  on a disk of 1 TB or more with less free nothing was stored and every run prepared its mesh again, printing up to
  eight lines of raw byte counts; a store that cannot be kept now prints one line per cache folder with the free space
  and the variable that moves the cache. tests/test_prep_cache.py.
- Two forecasts on meshes of the user's own whose output folders lie side by side no longer refuse each other. Both wrote
  `own-mesh-rows.json` into the folder above `--out`, and the run whose row was gone stopped with "declares nVertLevels".
  The file has the name of the run's output folder now (`OUT.own-mesh-rows.json`) and is written in one step.
  tests/test_own_mesh_door.py.
- A geography folder that holds a link back to itself no longer stops a run. The link is skipped, in one line.
  tests/test_geography_cycle_link.py.
- `--geog DIR` holds for the whole command. A `gfs_v17` zoom globe ordered with it, on a machine without woof's own copy
  of the geography, built its mesh and start and then stopped at the forecast on "no geography root". A zoom globe also
  makes that suite's drag statistics and fetches its tables beside the start, not while it holds the card.
  tests/test_hrrrv5_zoomglobe.py.

### Dynamics, time steps and the edges of a region

- Every suite computes in binary32. A plain forecast, regional or global, takes the fast dynamics, transport, boundaries
  and column physics that `GPUWM_FWD_SPEED=1` turned on by hand until now (`gfs_v17` has taken them since 0.7.6), and no
  kernel of a default run holds a binary64 word: Noah and RUC land, the MM5 and MYNN surface layers, YSU, MYNN and
  MYNN-EDMF, Thompson, WSM6, TEMPO and NSSL, the cumulus schemes, RRTMG, the drags, the carriers between them and the
  run's dry-mass record. Forecast values change in their low digits, and convective rain by more than that.
  `WOOF_HEX_FAST_DEFAULT=0` brings back the default of 0.7.13, and each part has a switch of its own. `--numerics strict`
  is unchanged, source text and bytes. docs/fast-mode.md, tests/test_default_is_binary32.py.
- A part of the fast path that a run does not take is named once, with the reason, on the screen
  (`fast mode: <part> not taken: <why>`) and in the run's receipt (`fast_parts_not_taken`); a part that
  never ran is named at the run's end, and `fast_parts_taken` lists the ones that did.
  tests/test_plain_run_takes_every_fast_part.py.
- `hrrrv5` runs four sound sub-steps on every mesh finer than 10 km, as NOAA does. Between NOAA's own grid sizes (under
  1.04 km, 1.5 to 2.5 km, 3.6 to 10 km) it ran two, and on a 2.25 km box over Iowa (21 May 2024 12Z, 2 h, 12 s) the wind's
  divergence had 2 % more ripple and there was 0.5 % more rain; no map looked different. NOAA's 5 km settings (25 s, four,
  radiation every 15 minutes) are now used from 4.5 to 5.5 km. It costs about 5 % more time on those meshes;
  `--acoustic-substeps 2` is the old number. tests/test_hrrrv5_noaa_deck.py.
- Weather that enters a region arrives whole at its edge. Inside the two outermost rings of cells, five are nudged toward the
  boundary files, the innermost being ring 1; in rings 3 to 5 water, cloud and rain moved only half a step at a time, and what
  crossed from ring 3 to ring 2 was never taken from ring 3. Weather came in 3 to 5 minutes late there. The pull toward the
  boundary files also took cloud from cells that had none, beside the clouds of the files. With hourly HRRR edges both together
  made 0.14 mm/h of water in those rings (a 3 km box over Iowa, 21 May 2024 12Z, 6 h). The limited step now writes all five rings,
  and a cell gives its neighbours no more than it has. MPAS-A stops at ring 2 and pulls without that limit: `--physics-mode exact`
  and `--numerics strict` do as it does, and so does `WOOF_HEX_MPAS_LT1=0`. tests/test_limited_rings.py.
- A region moves its water in parts when the wind up or down crosses more than a layer in one step, as globes have done since
  0.7.4. In storm cores at steps of 18 to 20 s a cell could give more than it held, and what went below zero was set to zero: over
  Iowa (21 May 2024, HRRR, 20 s) 0.5 to 0.6 % of the cloud ice and 0.02 % of the snow of a forecast of 2 to 6 h came from nothing,
  now none. A step under that number is unchanged word for word. The run's log names the steps that take parts;
  `WOOF_HEX_SCALAR_SUBSTEP=0` turns them off. A storm day pays for it (see the known limits): the same region, 3 h at 20 s with
  more than 500 of the 540 steps in parts, takes 11 % longer (85 s for 77, two runs each). tests/test_scalar_substep_region.py.
- With `WOOF_HEX_MPAS_LB1=0`, or exact mode with fast numerics, a region's cumulus schemes read the right heating rate in
  the outer two rows of its boundary zone; it was off by up to 3e-3 K/s there. A plain run does not change.
  tests/test_fast_dycore_fusion.py.
- A 3 km region runs a 20 s step where its cut holds it (the cut's own limit is 22 s or more), the step of the zoom
  globe and NOAA's setup; it stepped every 18 s, 11 % more steps per forecast hour. A physics namelist keeps its
  config_dt, and the plan names the step the forecast takes. tests/test_region_step.py, docs/hex-point-hrrr.md.
- A 3 km zoom globe or region of the default storm suite (`convection_permitting`) runs a 20 s step, NOAA's own near
  3 km, where its shortest edge leaves 10 per cent of room: a tenth fewer steps. It always ran 18 s, though the 96 to
  3 km globe's own limit is 22.4 s. That globe ran 24 h at 20 s with no non-finite value, and its maps and rain over
  18 h match the 18 s run's beside it. 24 s stays out: it is over the limit of every 3 km zoom made today.
  `--forecast-arg=--dt=18` keeps the former step. tests/test_physics_default.py.
- `tempo_edmf` and `rrfs_v2_tempo_candidate` run at the mesh's own step, 360 s at 60 km and 720 s at 120 km. They were held to
  150 s, so a 60 km day took 576 steps in place of 240, and a longer `--dt` was refused. tests/test_tempo_substep_door.py.
- `--local-timestep` runs on a globe on the fast path, now the default. There it stopped in the first step: "damping ran without a
  preceding ... sub-step". tests/test_local_timestep.py.
- `--fullstep-local-timestep` runs on a region with the random wind of `--skeb` and in its measuring mode
  (`--fullstep-lts-mode shadow`), and restarts on an analysis. The first two stopped with "invalid closed-mesh edge geometry",
  the restart with a missing time. tests/test_local_steps_on_a_region.py.
- `--fullstep-local-timestep` runs local time stepping. Alone, the switch only measured what could be saved, on a shorter
  step than the run would have taken without it. The measuring mode (`--fullstep-lts-mode shadow`) and the switches of
  the older acoustic ladder are listed as developer options. tests/test_forecast_door.py, docs/fullstep-local-timestep.md.
- Local time stepping, and so every moving region: a rate class damps the divergence as fast as the fixed step does. It
  damped less by its rate, up to 8 times. The dynamics-only `--local-timestep` has the same repair.
  tests/test_lts_divergence_damping.py.
- `gfs_v17` runs with local time stepping (`--fullstep-local-timestep`) when a run names both, and says the pair is
  experimental. It was refused unless a switch was set. A 192 to 3 km globe ran 6 h that way with the same storm lines
  as the fixed step, in about half the time an hour. It needs more memory (23.7 GB against 14.3 GB there), and the plan
  and the forecast's memory check now ask for it. docs/gfs-v17.md, tests/test_gfs_v17_lts_moving.py.
- `--fullstep-lts-max-rate 16` and `32` say before the run that they are experimental and that runs with physics went
  non-finite between hours 6 and 11; they were taken without a word. tests/test_lts_clock_top_and_choice.py.
- The check of a time step you set by hand counts the damping of sound waves. It took steps the run could not hold: 24 s with
  two sound steps on a 2.25 km region failed after four minutes. The limit is now about a fifth lower, and the refusal names
  the number of sound steps that would do. No default step is near it. tests/test_step_check_counts_the_damping.py.
- Every command and every source runs the storm physics (`convection_permitting` with aerosol-aware Thompson) where the
  finest spacing is under 10 km. It was the default only for regions started from GFS, and a 3 km zoom globe from GFS ran
  GFS v17. One option (`--physics KEY=VALUE`, `--convection SCHEME`) is laid over the default set and changes nothing else;
  before, it swapped the whole set for WOOF-ArWen's. A run that names a cloud scheme only WOOF-ArWen's physics has (P3, TEMPO, NSSL)
  keeps the default boundary layer and land on every command. Every command prints the set that will run.
- **A plain `gfs_v17` run on a small region can stop at its second step in 0.7.6 to 0.7.13** (one card, fewer than 40,962 cells).
  It no longer does. The dry-air check of the first step ran late and read memory the second step had already given back.
  tests/test_owned_dry_mass_columns.py, tests/test_cuda_subcycle_graphs.py.
- held_suarez runs again on the regional and global doors. A regional start stopped with KeyError 'carried', and a
  global forecast was refused at its mesh bind ("n_soil_levels=4, column physics requires 0"). A suite with no land
  surface reads no soil, so a mesh that carries soil levels now binds, and the start carries the suite's own species.
  tests/test_held_suarez.py.
- TEMPO on a plain region of 4 km or coarser runs. On WOOF-ArWen's physics MYNN beside Grell-Freitas runs its mass flux without
  MPAS's shallow arm; the run was planned and prepared, then refused when the forecast began. The same held for
  `--physics config_pbl_scheme=bl_mynn` on `arwen_mpas_column`. tests/test_physics_suites.py.
- `rrfs_mesoscale_reference` and `rrfs_convection_permitting` run again. Their default history listed eleven terms of a
  potential-vorticity budget that this route does not compute, and with it both stopped before the first step in every
  release that has them, 0.4.10 to 0.7.13. tests/test_mpasphys_streams_output_v842.py.
- The NSSL microphysics of `hrrrv5` compiles on cards of compute capability 7.5, where it stopped at its first kernel.
  tests/test_rrfs_nssl_fast.py.
- On Windows a global forecast no longer stops as it begins ("argument of type 'NoneType' is not iterable"): the
  physics' scalar sine and cosine come from Windows' C runtime, where Linux takes libm. tests/test_c_math_windows.py.
- The experimental eddy sponge (`config_rayleigh_damp_eddy_levels`) leaves the zonal-mean jet alone. It read the mean as a
  staircase of latitude bands and called up to 3.3 m/s of a purely zonal wind an eddy.
- The default time step is the largest up to 6 s for each km that divides the hour. It had to divide the 30 minutes between
  radiation calls in whole seconds, so 120 km ran 600 s and runs 720 s now, 3.75 km 20 s and now 22.5, 750 m 4 s and now 4.5,
  250 m 1 s and now 1.5. The step of 60, 30 and 15 km does not change. `--dt` runs as given. tests/test_default_step.py.
- Where the default step holds only for winds the mesh's shortest edge can bear, the forecast reads the strongest wind of its
  start, gives it a quarter more room, and takes a shorter step if it needs one; a line says which. The plan had printed a limit
  that the step then broke. tests/test_start_wind_step.py.
- Every forecast option on the MPAS suites is used or refused by name. `--horiz-mixing off`, `--preset fast` and `--max-wind`
  did nothing there, a damping value equal to the option's default was dropped on `hrrrv5`, and any time step ran (2,000 s on a
  120 km mesh). tests/test_mpas_route_flags.py, tests/test_suite_damping_flags.py.
- A region runs the packaged 127-level grids with their upper damping (`--vertical-spec l127-v3`, from GFS), and a region cut
  from a 127-level globe takes that globe's grid. The first was refused, the second got 55 levels to 30 km.
  tests/test_regional_nest_vertical.py.
- One scheme named with `--physics` brings the only partner it runs with, and a line says so: `config_pbl_scheme=bl_mynn` was
  refused until its cloud scheme was named too, and `gfs_v17` with its convection off was refused over a setting of that
  convection. MPAS's CAM radiation and Thompson's cloud fraction run too. tests/test_physics_suites.py, docs/physics-suites.md.
- A regional run whose folder lacks one of its boundary files does not start, and names the two times around the gap. It laid a
  straight line over the missing hour without a word; at that hour its edge was off by about 1 m/s and 0.3 C. tests/test_lbc.py.

### Moving regions

- A move of a storm-following region no longer warms the air near the ground. Every field was read at its height above
  the sea, so over uneven ground a new cell got the air from above its neighbours' cold surface layer. Half an hour after a
  move of 140 km (`rrfs_v2_dev`, a 3 km region in a 48 km globe, GFS of 15 Jan 2026 00Z), 2 m temperature stood 0.17 K
  above that of the same forecast without the move over snow and 0.16 K over bare land, on average over the globe, and
  the lowest model level 0.29 K; now it is 0.02, 0.00 and 0.03 K. Temperature, vapour, wind and the rates of the physics
  follow the ground in the lowest 250 m, the pressure stays at its own height, and the density follows from the two. Every
  suite, and the start of a region from a parent run, uses this map. tests/test_moving_near_ground.py,
  tests/test_moved_run_by_surface.py, docs/moving-nest.md.
- The skin temperature of land after a move is an area mean over the old cells of its kind (bare land, land under snow,
  glacier) under the new cell. It was the skin of one old cell. On the same case the skin over snow lies 0.18 K from that
  of the unmoved run for 0.39 K, and 2 m temperature 0.16 K for 0.25 K; over bare land 0.31 K for 0.34 K and 0.22 K for
  0.24 K. Water, ice and land of another kind stay out of the mean; soil and snow still come whole from one old cell.
  On `gfs_v17` the GFS host's own copies of that skin follow the same rule.
  tests/test_moving_surface_totals.py.
- Moving regions, on by default; the answers of every moving run change. tests/test_moving_totals.py,
  tests/test_moving_surface_totals.py.
  - Rain and snow maps over a move add up what fell on each mesh. Before, they subtracted totals of two meshes: with
    Helene's observed rain on a 3 km region moved 2 degrees, the hour ending at the move was up to 73 mm wrong at a
    point and held 38 % too much rain.
  - Storm tracks and the strongest-wind maps keep the hour that ends at a move. It was blank, and missing from the 3 h
    and whole-run maps.
  - The rain, snow and radiation of the run are area means at a move (MPAS suites): the water of the run is kept, where
    it changed by 0.3 % in that case.
  - Open water stands on the new region's own sea surface temperature (MPAS, WOOF-ArWen and GFS v17 physics). It kept
    another place's for the rest of the run: up to 5 K off in a 12 km region off Cape Hatteras.
    With MPAS's mixed-layer ocean the cold wake moves with it.
  - The first step after a move carries the last microphysics heating (ArWen physics).
  - RRFS suites (`hrrrv5`): the accumulated freezing rain (`frainnc`) is an area mean at a move as the other totals are, and
    the rain and snow of the output period (`prec_acc_c`, `prec_acc_nc`, `snow_acc_nc`) go over with the region. The new
    mesh began the period again at zero, so its first frame held one step's rain, and a period the move fell into lost the
    rain before it. tests/test_moving_period_totals.py.
  - A move is computed in binary64 inside the binary32 forecast, and a column whose mass turns back with height is refused
    above the bound its own arithmetic gives, the same on the card and on the processor (a few 1e-14 of the column's
    mass). The processor took up to 1e-9 with a line. tests/test_moving_units_keep_binary64.py,
    tests/test_moving_reversal_bound.py, docs/fast-mode.md.
  - A path given ahead that is too fast for the check interval is checked more often from the start, and the run says so.
    A 118 km/h path, a check every 60 minutes and 80 km of safe radius: accepted at the start, stopped after an hour; now
    checked every 30 minutes. Where no interval holds the path the run stops before the forecast. A resumed run keeps its
    interval. tests/test_moving_known_path.py, docs/moving-nest.md.
- In a moving run, a new cell of land or sea ice with nothing of its kind under it in the old mesh (an island, a cape, new
  ice) takes its soil, snow and ice from the new region's own start. It took them from the nearest such cell of the old
  mesh. With `hrrrv5` on a 60 km region in a 240 km globe, 15 Jan 2026, that was 59 and 47 of 15,530 cells at two moves, with
  ground from up to 3,349 km away: a cell off Iceland got a metre of Greenland's snow, ice off Alaska 67 mm of snow water,
  and their starts have none. Every suite. tests/test_moving_surface_totals.py, tests/test_gfs_v17_lts_moving.py,
  tests/test_moving_seaice.py.
- A moving run keeps the albedo of its sea ice over a move, and `hrrrv5` no longer stops there ("RUC reached a pinned
  native fatal-error branch"). A part-ice cell stores the mean albedo of its ice and its water; the new region's cell took
  the mean of an old cell with another ice share, and the next step took it apart with its own. On a 60 km region in a 240
  km globe, 21 May 2024 12Z, 39 of 472 ice cells of the globe got an ice albedo above 1. RUC stops on that; the suites
  with the Noah land model have the same arithmetic and no such stop. The skin temperature of such a cell is a mean too
  and is carried the same way. A move also carries RUC's frozen-soil flag and the cloud fraction held between radiation
  calls, which began again at zero. tests/test_moving_mpas_route.py.
- A moving region with the mixed-layer ocean (option) keeps the heat of the water at each move. Temperature and depth of the layer
  were averaged apart, which took 0.64 MJ/m2 out of a storm's cold wake of 20 km half width at every move; the snow on the sea ice
  went the same way. tests/test_moving_ocean_gpu.py.
- A moving run that goes on without a move keeps the sun where it belongs. On the MPAS suites with local time steps (the
  default), a run started again with `--resume`, or one that went on from its last seal after a failure, took over the
  time already forecast but not the hour of day that time counts from, so its sun stood ahead by the hours already run.
  Two hours into a run at 3 km (GFS, 15 Jan 2026 00Z), half an hour after such a stop, sunlit land got 344 W/m2 of
  shortwave radiation for 248, and its skin was 2.8 K too warm. Every version since 0.4.15 has it. Unbroken runs, runs
  right after a move, plain runs continued from a checkpoint and the suites on the WOOF-ArWen route were right. A seal written
  by an older version is read right too. tests/test_resumed_sun.py.
- A run on same-host ranks goes on from its seal again on the MPAS suites. Since 0.7.13 it stopped there with "incomplete or
  incompatible checkpoint updraft-helicity layers": a rank holds its rim's cells too, and only a row of that length was
  taken. tests/test_between_frame_restart.py.
- A moving run on a known path takes a region left by an earlier run for a planned move only where that region can hold the
  storm. It took any region near the planned place at the launch, could not use it at the move, and prepared the right one
  then: `hrrrv5` at 3 km stood 134 s and 146 s at two of its four moves. tests/test_moving_known_path.py.
- `tempo_edmf` runs on after a move. It stopped at its first radiation call there: "effc is outside the
  physical-plausibility band". TEMPO's effective radius is 0 where a species is absent, and the move averaged those zeros
  with the radii of the cloud beside them. A radius is now the mean of the places that have one.
  tests/test_moving_balance.py.
- A moving run with `rrfs_v2_dev` or `rrfs_v2_tempo_candidate` gets past its first move. It died there twice over: with
  "seam identity seals neither xice_threshold nor fractional_seaice", because the move looked for the fractional-ice switch in
  another place, and then with "RUC CUDA snow preparation alb must be below 1". On this route too a part-ice cell stores the
  mean of its ice and its water: it took the ice share of the carried ice and the albedo of the new region's own start. It now
  takes the albedo, emissivity and temperatures of the ice that reaches it. tests/test_moving_patch.py,
  tests/test_moving_seaice.py.
- A moving run with `hrrrv5` or another suite that has the GSL drag makes the orographic statistics of a new region while it
  prepares that region. The forecast made them itself after the move and waited: 237 s on a busy machine for a 60 km
  region in a 240 km globe. tests/test_moving_member_recovery.py.
- Moving corridor cases, static zones and `--zone-carry` run on the default physics: each move takes the whole-domain
  remap, which carries the physics state. They stopped at their first move ("zone carry ... is a named gap on the MPAS
  suite route"), the packaged corridor cases included. tests/test_moving_door.py, docs/moving-nest.md.
- A moving region runs with `gfs_v17` when the case names it (`--physics-arg=--physics-suite=gfs_v17`), and says it is
  experimental. It was refused unless a switch was set, though it had run through its moves since 0.7.12.
  tests/test_gfs_v17_lts_moving.py, docs/gfs-v17.md.
- A moving run prepares as many regions at once as the machine holds: one for each 12 free cores, as many as the memory holds (one
  preparation measured at about 7 GB on a 290,562-cell member), and `--max-preparing` takes any positive number. It held two, so
  on a large machine a storm that sped up or turned queued its next regions. tests/test_moving_member_floor.py.
- The prebuilt kernels cover a run whose region moves (the default suite and `hrrrv5`), `--smoke`, `--nudge` and the
  dynamics of a run on several cards. The first such run compiled them on the card: thirty of a moving run in the
  course of its first segments, about a minute in all. Still compiled on the card at the first such run: five small
  copy kernels of a run on several cards (0.5 s in all), two small ones that a moving `hrrrv5` run can ask for (0.3
  s), and the binary64 text of `gfs_v17` with its fast default off (28 kernels, about four minutes).
  tests/test_kernel_pack_documented_rows.py.
- A moving run finds the kernels of its earlier segments. The list of kernels a run prepares while it starts was filed under
  the region's own name and files, so no segment after a move found one; it is one list for the whole run now. Two of the
  dynamics' kernels had the mesh's sizes written into their text and were compiled anew for every region and rate class
  (six in a run of three classes, 3 s of standing still at each move); in a moving run they take the sizes as arguments,
  with the same answers. tests/test_kernel_plan.py, tests/test_cuda_shape.py.
- A run with local time stepping keeps its compiled kernels where every other run does. They went into the run's own scratch, so
  nothing was used again by the next segment or the next run. With this alone, a `gfs_v17` run with a 60 km region in a 240 km
  globe (21 May 2024, a busy machine) stood 155 s and 309 s at two moves. With the kernel changes above as well, runs stood
  39 s and 36 s in a run of the same kind (15 Jan 2026, 15,530 cells, one 32 GB card). tests/test_shared_kernel_images.py.
- A moving run that fills most of the card no longer stops at its first move with "Not enough GPU memory on one card". After
  a move the same process goes on, and the memory check read what that process itself holds as taken: `hrrrv5`, 38,802
  cells at 3 km, was admitted with 15.9 GiB free and refused at the first move with 11.9 GiB. It counts them as free now.
  tests/test_moving_resident.py.
- A moving `hrrrv5` region is priced from measured moving runs. It steps its cells in rate classes, each with arrays of its own,
  and asks for more than a run without them: 72,076 MiB for 290,562 cells, and for 111,362 cells 32,923, or 23,647 with small work
  areas. A moving region of 100 km radius (35,778 cells) runs on a 16 GB card. tests/test_fwd_speed_memory_price.py.
- A moving run does not stop half way because its card is a little fuller at a move. A later segment goes on with up to 10 % less
  memory free than its price, and says so in one line. The first segment and a `--memory-margin` you name are as before.
  tests/test_moving_prelaunch_admission.py.
- The maps of a moving run's whole-globe view take about 6 GB of host memory for one hour of 70 million points with woof
  3.1.0, where they took 18 GB or more, and the step waits until that much is free. tests/test_live_draw_beside_forecast.py.
- A moving run whose last region runs half an hour no longer says its maps were not drawn. It had drawn them all (290 in a
  `gfs_v17` run) and reported every view as missing, because the 1 h rain and the run's strongest wind are drawn on whole
  hours and that region had none. tests/test_heat_and_cold_maps.py.
- A member of a storm-following ensemble with random physics (SPPT, SKEB) goes on after its region moves.
  tests/test_moving_carrier_stochastic.py.
- A small lake that the old mesh did not hold keeps its own ice, the snow on it and its temperatures at a move, on woof's sea
  ice; it stood open with an ice-cold skin. Ice whose cell became land is no longer piled on the water beside it, so coast ice
  and its snow are never more than the most of the cells they came from. tests/test_moving_seaice.py.

### Ensembles and random physics

- When a member failed, the ensemble maps say "7 of 8 members" (with gpuwm 3.1 or later); they said "7 members", as if seven
  had been asked for. tests/test_ensemble_products.py.
- Random physics (SPPT) of the ensembles has the strength and the width NOAA's settings mean. The smooth bound had twice the slope
  at zero, so amplitude 0.8 gave a random factor of size 0.56 where NOAA's published ensemble output has 0.35, and the length 450
  km was read as the distance of a correlation of 0.61 where NOAA's output has 0.37, so the pattern was 1.4 times too wide. Near
  the ground the factor now has NOAA's weights: nothing in the lowest level, half in the second, all of it from the third up,
  where it rose slowly to 500 m before. This holds for `hrrrv5` ensembles and for a namelist's `config_sppt_*`. A run without
  random physics is unchanged; a member with it has other random numbers than in 0.7.13. A `--stochastic` JSON written to correct
  the strength by hand (for example with amplitude 0.4) must be dropped. A checkpoint that an older version wrote for such a
  member cannot be continued: run the member again from its start.
- Random physics no longer adds or takes water and heat on a globe. The random factor changes what the physics gives the air
  and not what the ground gives, so each member made or lost some; now its additions are brought to zero over the whole
  globe at every step, as ECMWF's ensemble has done since 2016. A region has open sides and keeps them: what a member gains
  or loses there is written in docs/stochastic-physics.md.
- The random wind of SKEB no longer piles up along the edge of a region. With SKEB on (`regional --members`, or `--skeb` on a
  region) the wind in the first ring of cells inside the boundary zone was up to about 20 m/s too strong an hour into the
  run, because the step from random wind to none was taken inside the curl that makes the wind. It is now taken on the wind
  itself. In a 3 km region over Iowa (`hrrrv5`, HRRR of 21 May 2024 12Z, one hour in) the random wind 500 m up reached
  21 m/s in that ring, 7.8 m/s rms, and stood at 0.60 m/s rms 40 km and more inside, where the edge's error had spread;
  now it reaches 0.6 m/s, and the rms are 0.21 and 0.17 m/s. What SKEB adds farther in than that ring is the same word for
  word. Runs without SKEB, and globes, do not change. tests/test_stochastic.py.
- Short patterns of the stochastic physics are no longer widened by the sum that makes them: 10 km gave 24. A length the grid
  cannot hold is refused. tests/test_stochastic.py.
- A member split over the cards of one machine runs with its random perturbations on the default physics. `global
  --members` on a mesh that needs more than one card turned SPPT and SKEB on and was then refused at the forecast, after
  every start had been built. The cards share the sums the perturbations are normalised by, once a step. A member split
  over several machines is still refused with them. tests/test_stochastic.py, docs/stochastic-physics.md.
- A strict ensemble member split over cards with SPPT and SKEB is the one-card member word for word. The split ranks
  added float64 partials where one card sums in float32, so the two parted at the first step (120 km gfs_v17 globe: 131
  Pa at most after 1 h). tests/test_stochastic_split_sums.py.
- An ensemble with random physics takes its seed from the start time when none is given; `--stochastic-seed` still sets
  one. It was 53 (1729 for the long range) in every order, so the same member had the same random pattern in every storm
  and at every start, and errors counted over many cases were not independent. A run begun with an older version and
  resumed with this one needs `--stochastic-seed 53` (or 1729).
- The one member left of two keeps its random physics, also when the other was left out as the order was planned (HRRR in
  an order for 60 h, a cycle its source does not publish). This holds for regions and for zoom globes.
- `woof hex regional --members 1-8` runs eight members from one HRRR, RRFS, GFS or IFS start, as the help said and as
  `global --members` does: the start and its boundaries are prepared once, and each member draws its own SPPT and SKEB
  stream. It was refused with "it declares no members". The source's own name in the list adds one more member, and
  from an HRRR, GFS or IFS start `--boundary-source gefs --boundary-member 1-8` gives each member another GEFS member's
  edges. tests/test_regional_ensemble.py, tests/test_member_spec.py, docs/regional-ensemble.md.
- The members of a region's or a zoom globe's ensemble can run different physics: `woof hex regional --members 1-6
  --member-physics hrrrv5,convection_permitting` deals the suites to the members in turn, and
  `gep03=mesoscale_reference` gives one member its own; a zoom roster takes `physics` in each row. A member whose
  physics was not the first member's was refused. The members share the mesh, each suite has its own start and
  boundaries where it needs them, and members of one suite share a card. tests/test_regional_ensemble.py,
  tests/test_zoom_ensemble_door.py, tests/test_zoom_roster.py, docs/regional-ensemble.md, docs/zoom-ensemble.md.
- An ensemble from an HRRR or REFS blend, on a zoom globe or in a region, starts at every hour the inside source does, as a
  single forecast could, with `--boundary-cycle` naming the outside run; 20 of 24 hours were refused. On a globe `--lagged 0,3`
  keeps its older members. `regional --source hrrr-gefs --members 1-8` takes GEFS members 1 to 8 around HRRR; it refused all eight.
- Members of a zoom roster made from a start at rest are no longer refused for the rounding of their file (8 of 8 on a GFS
  start), and the two members of a pair are centred on the start in pressure too; both stood 2 hPa off it on a blend.
- Members that differ only in their edges, and the members of ECMWF's AIFS ensemble, are no longer refused as repeats.
- Members put round an analysis (`recentre`, `--recenter-on`, `ensemble --analysis`) share the analysis's rain. The one
  member that had rain at a point got the rain of all and the others none: over Florida on 20 August 2026 a column of 34
  kg/m2 became 157 in one member. Two storms at one place no longer add their updrafts. docs/recentre.md.
- A work folder belongs to one order. A second order for another member, source, cycle, lead, place, mesh or edge source in a used
  `--work-dir` stops before anything is changed and says what the folder holds. It went on with the first order's mesh, start and
  edges, reported "done" in seconds, and the record named the second order. This holds for `regional`, for its ensembles, for a
  region cut from a kept run and for a country row on its own mesh. A folder in which an older version already mixed two orders is
  known by its mesh and its start files and is stopped too. It is not known when only its edges belong to the other order, or when
  its decoded source files were deleted: use a new folder for such a region.
- An ensemble ordered again with a longer `--hours` gets longer edges and longer forecasts; it stayed short and said done.
  A single region of GEFS, GFS, IFS or AIFS does too; it stopped at the edges with "the intermediates do not cover".
- A region from HRRR or RRFS that was stopped while it downloaded goes on when the same command is given again: whole hours
  are kept and the unfinished one is fetched again. Until now such a folder stopped for good, with "carries no readable
  fetch-manifest.json" and then "File exists: met/admissions". `--stage` in a folder without a mesh names the command to give first.
- Ctrl-C while a region decodes its HRRR hours ends the run at once; it took a minute.
- A region stopped while its mesh was built builds it again when the same command is given; it stopped at a file that
  "exists".
- A regional ensemble shows each stage, each member as it ends, a sign of life every minute, and at the end the folder of
  its maps; after the mesh it said nothing until the last member was drawn.
- Members lost to an outage come back when the same command is given again, also when every member was lost.
- A member whose own maps failed keeps its forecast in the ensemble. It stayed out for good, and a region where every
  member's own maps failed got no ensemble maps at all.
- A member of a `global`, `regional` or zoom ensemble that stops goes on from its last checkpoint, and the same command run
  again keeps the finished members and resumes the others. A member that stopped at hour 44 of 48 was run again from hour
  0, and nothing continued after the machine restarted. In runs longer than 12 hours each member writes a checkpoint
  every quarter of its run and removes it when it has ended well; `GPUWM_HEX_MEMBER_CHECKPOINTS=0` writes none.
  tests/test_member_resume.py, docs/regional-ensemble.md.
- A storm-following ensemble that lost its machine goes on from its folder with `moving-ensemble --resume`: members that
  passed keep their output, a member whose controller left its state goes on from it (`moving run --resume`), and a
  member begun without one runs again from its start. The receipt names the members kept. The command refused its own
  `--out` folder, so every member ran again from hour 0. tests/test_moving_ensemble_resume.py.
- An ensemble member that loses stability is run again on the shorter step its stop record names, on every ensemble door,
  instead of again on its own step, where it was lost from the ensemble. Strict numerics and `GPUWM_HEX_RECOVERY=off`
  keep the old way. tests/test_ensemble_member_shorter_step.py.
- Hex ensembles start each member's forecast as soon as its start is ready (`--no-prepare-ahead` waits for the last;
  `--recenter-on` still waits), and the ensemble maps take the frames each member's export already holds, every frame read in one
  pass (`--ensemble-frames convert` converts them again). 8 GEFS members on a 60 km globe, 6 h, one card: the ensemble maps in 86
  s where the former way took 425 s, all 1,089 maps the same byte for byte. tests/test_ensemble_frames_export.py,
  tests/test_prepare_ahead.py.
- A region or zoom globe larger than the measured sizes puts as many members on a card as their priced memory allows (up
  to 4 from 64 GB, 3 on a 32 GB card, 2 on a 16 GB card). It ran one after another on any card.
  tests/test_co_tenancy_vr_globe_rows.py, docs/zoom-ensemble.md.
- Ensemble maps show the storms the members made. Their echo came from a smoothed copy of each member, which lost 16 percent
  of the area above 40 dBZ and 25 percent above 50 dBZ, so the ensemble's strongest echo stood below the member's own map.
  Members' rain, snow and graupel now count in the ensemble's visibility and precipitation type; before, a visibility map of
  heavy snow or rain showed the fog alone. docs/regional-ensemble.md, tests/test_ensemble_map_inputs.py.
- Ensemble maps for gust, CAPE and its cap, storm-relative helicity, sea-level pressure and hail are drawn with the others. An
  ensemble with snow or graupel in any member draws snowfall (ten to one, and by the Kuchera ratio), sleet, and the chance of
  snow, sleet and freezing rain, at the hours with winter weather in a member and not for hail on a warm afternoon; its members'
  frames held the amounts and the ensemble stage did not read them. The snowfall maps have the single run's inches and colours.
  tests/test_ensemble_products.py, docs/regional-ensemble.md.
- "Within 40 km of a point" is a circle of 40 km on the ground at every spacing. On globes it was too small. A view too
  coarse for it (a whole globe at 0.25 degree) has no such maps now.
- A zoom globe ordered as a member roster gets its ensemble maps.
- The ensemble maps of a whole globe read as many members' hours at once as the computer's free memory holds. On a computer
  with 32 GB the 0.25 degree view of three members asked for more than 37 GB and stopped; it now reads one hour at a time
  there, and an hour's memory is given back before the next is read (11 GB at the highest).
- A hex ensemble draws its soundings: the members' mean, and all the members with their 10th to 90th percentile envelope,
  every whole hour, at the places the members' own are drawn, in `ensemble-products/soundings`. It had one per member and
  none of the ensemble. tests/test_ensemble_soundings.py, docs/regional-ensemble.md.
- `woof hex global --members` ends with the maps of the ensemble (mean, spread, extremes, chance, postage stamps) in
  `RUN/ensemble-products`. It ended with each member's maps and named no second command. `--skip ensemble-products`
  leaves them out. `products --ensemble RUN` keeps maps that are newer than every member's frames and sets older ones
  aside, where it refused to run. tests/test_global_percentiles.py, tests/test_ensemble_products.py,
  docs/global-door.md.
- A storm-following ensemble (`woof hex moving-ensemble`) ends with its own maps: mean, spread, chance of passing each
  threshold, stamps and the rest, on one window that stands still around every member's refined area. It made tracks and
  intensity charts only. `woof hex products --ensemble OUT` draws them again; `--skip ensemble-products` leaves them
  out, and `--retire-member-raw` now deletes the histories after the maps. tests/test_moving_ensemble.py,
  docs/moving-ensemble.md.
- The track chart of a storm-following ensemble ends its spread where only one member is left; it fell to 0 km there, as if the
  members agreed. Its wind is in knots, as on the maps. tests/test_moving_tenths.py.
- The 10, 50 and 90 percent lines of the storm-following chart stand at the right member: the middle of eight is halfway between
  the fourth and the fifth, where it was the fourth. For Ian (28 September 2022 00 UTC) the middle line stood 0.9 m/s under the
  true middle.
- The packaged storm-following ensemble runs on a case that names no physics. Its rows set an option of the default suite
  without naming the suite, so every member was refused before its first step. tests/test_moving_ensemble.py.
- `woof hex moving-ensemble --source gefs --members 1-8` stages and prepares each source member and runs them; the
  folders and the roster had to be made by hand. The mesh is built once for all of them. tests/test_moving_ensemble.py,
  docs/moving-ensemble.md.
- A copied region folder uses its own mesh and writes its own edge files. The copy wrote them over those of the run it was
  copied from, and on another machine it stopped with "names a grid that is not a file".

### Maps, soundings and what is drawn

- The first map of a run with NSSL microphysics on hex's ArWen physics (`--physics config_microp_scheme=mp_nssl2m`) shows the storms of
  its start; it was 0 dBZ in every cell. The picture alone changes, not the forecast. tests/test_initial_reflectivity.py.
- Maps are drawn by the map code of gpuwm 3.1.0 with hex's additions, so one field looks the same from both engines.
  Titles are in full words (`850 hPa Temperature / Height / Winds`, `Sea Level Pressure`) and give the valid day and
  year (`Valid Sat 19 Dec 2026 13Z`). Visibility is coloured to 16 km, where all above 2 km had one colour, and the wind
  and gust scales go to 120 kt. The total of grid-scale snow is named `snow_accumulation_liquid`; `nc`, its old name,
  still draws it. `render --products all` also draws downdraft CAPE, lapse rates, lifted index, the condensation level,
  dew point depression, theta-e and temperature advection. The sounding a click opens gives the 4-6 km storm-relative
  wind of that layer, where it gave the 4-5 km layer's, and a single run's file ends in `_det` in place of `_mean`.
  tests/test_default_map_set.py.
- Maps whose numbers change with that map code, on the same forecast files:
  - Absolute vorticity is taken from the winds on the pressure surface and on the sphere's own distances. On a global view
    the 500 hPa map had its relative vorticity 20 % too weak at 40 to 60 degrees and 30 to 35 % at 60 to 75.
  - Winds near the poles are turned to each map point's own north: the 10 m wind was up to 24 kt off in the rows at the
    poles (15 kt on average). Nothing changes equatorward of 60 degrees.
  - Wind barbs point along their wind on a projected map. On a map as wide as the United States they were up to 24 degrees
    off at its sides, and on a map of Antarctica they stood upside down beyond the pole.
  - Shear starts at the 10 m wind; helicity, the storm parameters and the soundings use one storm motion (Bunkers, 2000, with
    the mean wind by height). 0-1 km helicity and shear change by a step or two of their scales.
  - Outside a region's forecast the 2 m dew point depression is empty; it was drawn as 0.
- A products pass draws every map the run carries the fields for. It made 15 on a global view and up to 49 on a region
  and left out visibility, fog, humidity aloft, heat index and fire weather, which someone had to know by name. For
  one hour of a 120 km globe the global view is now 86 maps, at 222 s of processor time in place of 66 and 129 MB of
  pictures in place of 22; its Europe view is 96 maps, 5.2 s in place of 2.8. `--map-set standard` draws the shorter
  set, and a host whose memory cannot hold the full one draws it by itself. The ECAPE family stays a choice.
  tests/test_default_map_set.py, docs/products-door.md.
- Every map of a view is in one unit system. Over Europe the rain of one hour was in inches beside total rain in mm,
  and the day's temperature extremes in F beside hourly temperature in C (engine patch 0091). `--units us` and
  `--units metric` on `products` and `render` choose it; `auto`, the default, goes by the place as before.
  tests/test_units_option.py, docs/products-door.md.
- A region's maps show where its forecast ends. The ground outside is grey, the edge is drawn, and the line under the
  title says that there is no forecast outside it. A town past the edge, such as Sacramento on a 3 km region round Los
  Angeles, was drawn like a dry and calm town inside it (`woof hex redraw` shades the same). CAPE, shear, helicity and
  humidity maps show it too, with
  towns and the grid of latitude and longitude. The outer seven rows of cells follow the driving model, are not drawn
  and lie in the grey. A region that moves is not outlined. tests/test_forecast_area.py, docs/products-door.md.
- Echo and rotation maps give each point the strongest value of its own model cell, on a single run's maps and an ensemble's
  alike. Hail maps already did.
- Total, low, middle and high cloud are four full-size maps on every view. The one default cloud map was a sheet of
  three thumbnails, 1104 x 427 pixels beside maps of 1400 x 1000. tests/test_default_map_set.py.
- One map shows the line between rain and snow. Rain, freezing rain, ice pellets, a mix and snow have a colour each,
  in three depths by rate, in place of four small yes/no maps in one red (engine patch 0094). The four are still drawn
  by name: `categorical_rain` and its companions, or `precipitation_type`. tests/test_map_corrections_0715.py,
  docs/products-door.md.
- Winter runs draw their snowfall: run totals at ten to one and by the Kuchera ratio on every view with snow in it. A
  default December run made snow depth and a yes/no snow map, but no snowfall map. Histories of the MPAS suites store
  `graupelnc` beside `snownc`.
- The Kuchera snowfall map counts only what fell as snow, by the precipitation type of each stored interval. Sleet, and ice
  inside freezing rain, count on the 10:1 map, whose title says snow and sleet, and no longer get the depth of snow. On a
  60 km globe of 5 January 2025 with hourly frames, the 24 h Kuchera total falls from 27.6 to 9.7 in at Louisville and from
  17.9 to 10.6 in at Charleston, West Virginia; the 10:1 total does not change. Ice that lands where the 2 m air is
  3 C or warmer is hail and counts in neither: a storm run over Iowa in May showed 2 to 3 inches of snow.
- Snow depth has its own colours, to 15 ft or 450 cm, and a plain title.
- A region with cells finer than 4 km draws its hail by default: the hour's largest hail and the run's, from the
  hailstone model, at the ground and in the column. Such a run already paid for the hail model, 20.8 s in place of
  about 18.3 s a forecast hour on a 38,278 cell 3 km region with 0.6.2, and no map showed it. Its frames carry the
  run's largest hail too: `HAILCAST_RUNMAX`, `HAIL_MAXK1_RUN` and `HAIL_MAX2D_RUN`.
  tests/test_hailcast_run_maximum.py, tests/test_default_map_set.py.
- Sea-surface temperature maps use a scale for the sea, 28 to 95 F in 2 F steps, and draw ice in one grey. They used
  the air-temperature scale, on which every warm ocean was one dark red, and showed the temperature of the ice as if
  it were water, down to -36 F (engine patch 0094). Opened on a 120 km globe of 16 December 2026.
  tests/test_map_corrections_0715.py.
- The false line across the Arctic Ocean is gone from whole-globe sea-surface temperature and sea-ice maps. A coast
  that ends on the date line, Wrangel Island's, was drawn from one edge of the map to the other (engine patch 0090 of
  the bundled renderer). The known issue it had since 0.7.6 is closed. tests/test_map_corrections_0715.py.
- On vorticity maps a storm of the Southern Hemisphere has the colours of a northern one. The maps draw absolute
  vorticity cyclonic positive on both sides of the equator and say so under the title; southern storms, whose
  vorticity is negative, were faint grey (engine patch 0092). Opened on a 120 km globe of 16 December 2026.
  tests/test_map_corrections_0715.py.
- Pressure maps: sea-level pressure is smoothed over all sloping ground, global and continental maps draw thin isobars
  every 4 hPa, highs and lows are marked where they are with their value, and a cell at the edge of a whole-globe map
  no longer paints a band across it. The freezing-level map is drawn at high latitudes, and its grey marks only ground
  colder than 0 C (engine patches 0070 to 0072 of the bundled renderer).
- Global and continental pressure maps keep every H and L on its centre with its value beside it, and mark only systems with
  a closed isobar of their own (engine patch 0074).
- A temperature keeps its colour on every map: a whole globe's temperature and dewpoint maps have the colours of a regional
  map (the bar is widened, to -100 and 130 F at 2 m), and so has a small or flat grid.
- Heat index, wind chill, apparent temperature, wet bulb and wet bulb globe temperature are in the unit of the 2 m
  temperature map: F in the United States, C elsewhere. The heat stress maps show no false hot spots in calm air at midday.
- The full map set leaves the wet-bulb globe temperature, heat index and wind chill maps out of a view until one cell in a
  hundred of the map reaches their scale (50 F wet-bulb globe temperature, 80 F heat index, air at 50 F or colder), and
  names each once under `products_unavailable` with the reason; such a map is neither skipped nor failed, and a map named
  in `WOOF_HEX_VIEW_PRODUCTS` or `--products` is drawn whatever it shows. On a 3 km snowstorm of 5 January 2025 the
  wet-bulb globe temperature map was one dark blue disc at every hour. Wind chill joins the full set (engine patch 0089).
- The wind chill map is drawn, in air at 50 F or colder. It was on the product list and always skipped.
- A whole globe's 2 m temperature map through `woof hex render` shows the cold below -60 F in its own colours: on a 60 km
  globe of 22 May 2024 12Z the door held the bar to -60 to 120 F, and 1,935 of 163,842 cells, down to -104 F, were one
  colour; the bar runs -100 to 120 F. tests/test_one_colour_scale_per_run.py.
- The simulated satellite map sees snow, graupel and thin high cloud. In a 3 km snowstorm (6 January 2025, 00Z) 72 % of
  the region is colder than 260 K, where GOES-16 saw 77 % and 0.7.13 showed 29 %.
- The gust map no longer brings the wind at the top of the boundary layer to the ground. Against one-minute station peaks
  (65 station-hours of the same storm) the mean error falls from +5.6 to +2.0 kt and the absolute error from 6.4 to
  3.7 kt. Histories carry the friction velocity `UST` for it.
- The strongest-wind maps read the largest 10 m wind of every model step on every suite. They were drawn from the wind at
  the top of each hour, so a squall line that passed between two hours was missing. Histories gain `wind_speed_10m_max`.
- The strongest-wind map of hour 0 on the WOOF-physics suites shows the start's own 10 m wind; it was calm everywhere (0 m/s
  in every cell of a 3 km Iowa region under winds up to 19.6 m/s). tests/test_f000_start_frame.py.
- Storms south of the equator have their updraft helicity and storm-relative helicity on the MPAS suites and `hrrrv5`, and fire the
  `uh25` trigger of `[hex_nests]`. MPAS-A counts only counterclockwise rotation; exact mode keeps that.
- On a region split across cards (same-host ranks or rate classes), the 0-1, 0-2 and 0-3 km updraft-helicity maxima are
  written on their own cells; before, each band sat one to three cells off, and hour 0 differed from one card's by up to
  1.58 m2 s-2. tests/test_uh_layers_partitions.py.
- A zoom globe with cells of 4 km or finer writes the 0-1, 0-2 and 0-3 km updraft helicity that its map list names, as a
  region does. Nine maps over its fine area were listed and reported as not stored. `--uh-layers off` leaves them out.
  tests/test_regional_uh_layers_default.py.
- Smoke maps are titled "Near-Surface Smoke" and "Column-Integrated Smoke", in the colours of woof's own smoke maps. The title
  was the name of the variable in the file, and the colours stretched to each hour's own range.
- Continent maps draw national borders and wide state lines only: the Europe view lost its departement, municipality and
  county lines and its black blots over the Balkans, and the North America view its US county mesh.
- Maps with wind barbs have no flow lines drawn under the barbs any more.
- Wind arrows (`--quivers`, `--curved-quivers`) that would touch are left out. In a wind stronger than the key's,
  neighbouring arrows ran into each other and a row of them read as one line. The same points keep their arrow from hour
  to hour (engine patch 0067 of the bundled renderer).
- The cloud levels sheet of a run with no cloud fraction says "cloud water or ice: yes/no" once, in its title, and names
  its panels Low, Middle and High cloud. Each panel carried the whole sentence, and the middle one ran to two lines. On
  every map, state and province lines are left out where they lie closer together than 6 pixels on average over an
  eighth of the map's width and height; a full-size map of the United States or of France keeps them. On the sheet's
  small panels an island such as Ireland still keeps its county lines, because the sea round it counts as room (engine
  patch 0068).
- A whole-globe run draws close-ups of South America, Africa, Asia and Australia beside North America and Europe.
  tests/test_continent_views.py.
- A whole-globe run draws its soundings and meteograms at one or two cities a continent (Oklahoma City, Sao Paulo,
  London, Nairobi, New Delhi, Tokyo, Sydney); half were in Kansas and Oklahoma. tests/test_world_soundings.py.
- The maps of a globe with several fine areas (`zoom --storms`) are headlined by the place each area is over, not by the
  mean of them all: a map of Florida read `44.77N 23.23W`. tests/test_map_headline_place.py.
- Maps, soundings and meteograms of the 120 km globe are headlined 120 km; they read 121 km from the measured cell
  spacing. tests/test_uniform_globe_label.py.
- A sounding writes "Wind (kt)" under its lowest wind barb; the 10 m barb was drawn through it.
- A sounding point outside one of the grids is left out of that grid by name. It used to stop the whole request.
- `woof hex forecast` draws each hour's maps as the hour is written, as the global, country and variable-resolution
  doors do. Its first map waited for the whole forecast: on a 2 h 60 km run the first map came at 152 s, after the
  forecast had ended at 104 s, and a 24 h run showed none before its last hour.
- A run with maps more often than hourly ends whole. The maps over a window of hours (rainfall of 1 hour, the run's
  strongest wind, updraft helicity tracks) close at whole hours only; on a zoom globe with maps every 15 minutes each
  frame between two hours was asked for them alone, made none, and counted as a failed map, so the run ended with a
  failed products step although every map was there, and those frames were drawn twice (0.7.6 to 0.7.13).
  tests/test_quarter_hour_maps.py.
- Products of a run with no surface layer (the none and held_suarez suites) end with exit 0 and draw every map their
  frames hold; the soundings, the 2 m and 10 m maps, the parcel fields and the cyclone tracks are left out with a line
  that says why. held_suarez frames after the start carried a 2 m temperature of 0 K (its map read -273 C everywhere),
  and the none suite's products exited 1 with every map drawn. tests/test_column_store.py, tests/test_held_suarez.py,
  tests/test_parcel_fields.py, tests/test_tc_products.py.
- A map program that finds no border data says so once on stderr, naming where it looked; it made maps without
  coastlines, borders or county lines in silence. The products door sets the border data, so its runs print nothing.
- A map or sounding program that does not load on the machine is named before the first step, and the forecast ends with
  exit status 0 and its files kept; `products-missing.json` names what was not drawn and the command that draws it. Such a
  run ended as a failure after the whole forecast. tests/test_drawing_programs.py.
- The colour steps of a theme file (`WOOF_HEX_THEME_BASE`) are converted to the unit of the map. They are read as inches
  and degrees F, but were laid unchanged on maps in mm and degrees C, as maps outside the United States are: a rain map
  became one colour. A theme with steps written in mm, cm or degrees C now needs `"units": "metric"` in its `colormaps`;
  without it the render prints one warning. Maps without such a theme are unchanged.
- `WOOF_HEX_THEME_BASE` names a theme file laid under every map theme the render door writes, so a host's theme (curved
  wind arrows, for one) reaches the maps of every command. `global`, `regional`, `country`, `mesh-plan` and `moving`
  draw their maps themselves and take no `--curved-quivers`. Unset, every map is drawn as before.
  tests/test_render_theme_base.py.

### Files a run writes

- One name for a field on every route. The default globe called 2 m temperature `t2` and a region on an MPAS suite
  `t2m`, and nine fields differed so. Every history file has MPAS-A's names now, with its units and descriptions. The
  old names (`t2`, `tsk`, `pblh`, `olr`, `glw`, `swdown`, `u_zonal`, `v_meridional`, `normal_u`) still open the same
  data for one release, and no data is stored twice, in the file or in a kept store. A region started from a later hour
  of a default run takes that hour's skin temperature now; the names did not match, so it kept the first hour's.
  tests/test_mpas_names.py, docs/manual/06-forecast.md.
- The files of a default (`gfs_v17`) or WOOF-physics run carry sea-level pressure, 500 hPa height, CAPE and CIN:
  `mslp`, `height_500hPa`, `cape` and `cin`, the names and units of an MPAS suite's `diag` file, by the same kernels.
  They came as maps or in the run's store only before. On an idle 32 GB card a frame of 163,842 cells and 40 levels
  took 0.24 s of card time; the forecast does not move. `WOOF_HEX_COLUMN_FIELDS=off` leaves them out.
  tests/test_column_fields.py, docs/manual/06-forecast.md.
- `export --nc-format` writes the format it names. `cdf5`, the default, and `cdf2` both wrote compressed netCDF-4
  under those names, and the receipt repeated them, so a program that reads classic netCDF alone could not open the
  file. The default is `netcdf4` now, the same compressed file as before under its own name; `cdf5` and `cdf2` are the
  uncompressed classic formats, and the receipt says what was written. The same holds for the frames `render
  --keep-scratch` keeps. tests/test_nc_format.py.
- The frames of the default global run (`cuda-history.*.nc`) carry an unlimited time axis, as MPAS-A's files do. With
  0.7.13 it had the fixed size 1, and `convert_mpas` took it for one more dimension of every field: on a 60 km run it
  asked for 2.3 TB of memory. tests/test_history_time_axis.py.
- The header of the default global run's frames names the run: woof hex and woof with their versions, the physics
  suite, each scheme, the time step and the start. In 0.7.13 it held a fixed engine commit and notes on the
  Grell-Freitas convection scheme, which `gfs_v17` does not run, and no suite or version.
  tests/test_history_run_header.py.
- History, diag and restart files of a run on the MPAS suites name the program that wrote them, its version, the
  command, the run's length and its physics mode with the corrections it applied. In 0.7.13 a default 6 h regional
  run's files said the processor build of MPAS had made a five-day run. Exact mode (`--physics-mode exact`) writes
  MPAS-A's own words, as before. tests/test_native_stream_header.py.
- Exported frames name woof hex, its version, the physics suite and the mesh in TITLE and their releases in
  MPAS_SOURCE, and SST declares NaN as its missing value; they were titled as an MPAS-A v8.4.1 port history. Data bytes
  are unchanged. tests/test_export_product_name.py.
- History frames name their two surface pressures: `surface_pressure` is diagnosed at the valid time from the equation
  of state (MPAS-A's psfc_p), and `psfc` is the hydrostatic lowest-interface pressure the surface physics received at
  the start of the step. Both carry units and a long name; values are unchanged.
  tests/test_history_surface_pressure_labels.py.
- Hour 0 shows the radiation and cloud cover of the first physics call, and for `gfs_v17` the reflectivity of the start's own
  cloud; the frame held zeros. tests/test_f000_first_call.py, tests/test_initial_refl10cm_nonfinite.py.
- The first frame of a run holds the roughness and leaf area of the first physics call on every suite. A 120 km `gfs_v17`
  run wrote one roughness for all land, one for all water and a leaf area of 2 everywhere. tests/test_f000_first_call.py.
- The land ice of the default globe has a leaf area of 0; it held the land model's undefined value, -1e36, with no fill
  value on the file. The first frame of the MPAS suites has the leaf area and ground heat flux of the first physics call,
  and every run writes the downward shortwave at the ground, so a GRIB2 file of any run has it.
- The `gfs-sfcf` files of a `gfs_v17` run give the land mask and the soil and vegetation types the suite runs on, from hour
  0. They gave those of the static file, which are of another list: on a 60 km globe of 19 January 2025, 376 cells the
  suite runs as water read as land, and 209 more as ice. tests/test_gfs_history_gfs_v17_placeholders.py.
- The GFS-style history writes `hgt_hyblev1` above the ground, as GFS does; it was the height above the sea.
  tests/test_gfs_history.py.
- The model's own heat capacity (cp 1004.5) where 1003 stood: the GFS-style history's temperature (0.13 K too cold at
  250 hPa), the ozone start, the SPPT humidity guard, and the tracker's CAPE, which also took the mixing ratio for a
  specific humidity in its 2 m dewpoint. tests/test_gfs_history.py, tests/test_storm_tracker.py.
- Reflectivity and relative humidity in every output stream are those of the file's own time. A stream written more
  often than the diagnostics stream, or on another period, repeated the last values computed: on the 60 km globe with
  radar files every 12 minutes and hourly diagnostics, 11 of 15 radar files of three hours were repeats.
  tests/test_stream_alarm_fields.py.
- `--history-from-minutes` starts every forecast output stream at its lead. Radar, gravity-wave and user-defined
  streams were written from hour 0. Restart and analysis files keep their own times.
  tests/test_history_from_every_stream.py.
- Running maxima, means and precipitation accumulations keep their full window when a faster stream also writes them.
  The running 1 km reflectivity maximum is sampled on every step on Thompson and WSM6, from the two levels around 1 km.
  tests/test_window_owner.py, tests/test_reflectivity_1km_sampling.py.
- On the RRFS suites the 0-2 km integrated wind uses both wind components, the 0-2 km maximum wind stops at 2 km, the
  mean 10 m wind and vertical velocity are means over the file's own window, and the precipitation-rate maximum is
  written for every microphysics scheme. Default files no longer hold fields that the run does not compute.
  tests/test_convective_named_quantities.py, tests/test_interval_maxima.py.
- After a restart between two whole hours the hourly strongest wind of the MPAS suites starts again at each hour. It kept the
  strongest wind of the run, up to 11.4 m/s too strong. tests/test_wind_max.py.
- Zoom, 15 km and 10 km globes save every hour, fitted to the run's length (runs of 4 and 10 hours were refused), and the
  plan prints the frames, their size and the free disk first.
- The dry-air mass of each step in the receipt of a one-card run (`gfs_v17` and the other suites with WOOF-ArWen's columns) is that
  step's. It was the next step's since 0.7.0, and under `gfs_v17` the first one could be a random number. A sum that is no number
  is now a note in the receipt; it ended the run, which then started again with half the step.
  tests/test_owned_dry_mass_columns.py.
- The receipt of a `gfs_v17` run records woof's radiation and cloud switches `WOOF_GFS_V17_RAD_LID_LAYERS`,
  `WOOF_GFS_V17_SEA_DROPLETS` and `WOOF_GFS_RRTMGP_W30`; docs/gfs-v17.md gives what gpuwm 3.1.0 corrects in the top
  layer and over dry-season land.
- History files are 21 to 27 % smaller after the first on the MPAS suites. The ozone climatology, which never changes in a
  forecast, is written in the first file only, and each later file names that one; `--history-ozone every` writes it in all, as
  strict numerics and exact mode do. tests/test_history_static_once.py.
- History files are compressed with a faster coder at about 1 to 1.6 % more size and the same values. The former one took 1.7 to
  2.0 times the processor work. The files are ordinary deflate NetCDF. Strict numerics, exact mode and a zlib level you name keep
  zlib. tests/test_history_compression.py.

### Restarts and runs that stop

- A kernel compile process that dies no longer leaves the run waiting for ever. Under Python 3.12.1 to 3.12.7 (Ubuntu 24.04 brings
  3.12.3) and 3.13.0, a compile process of its own (a large kernel) that ran out of memory or crashed, or was still compiling as
  the run ended, hung the program without a word. The kernel is compiled once more and the run goes on, or ends. 0.7.13 has the
  fault. tests/test_compile_memory.py.
- Every forecast keeps a rolling checkpoint, written beside the steps so the card does not wait for the file. The same
  command in the same folder, or `woof hex resume FOLDER`, goes on from it, and no finished hour or checkpoint is removed.
  No run kept a checkpoint unless one was asked for, the forecast door refused its own folder, and a rerun of a country
  region deleted the whole forecast folder. tests/test_forecast_resume.py, docs/other-commands.md.
- Ctrl-C on the step of a full output hour no longer loses that hour. It ended the program that was writing the hour's files
  while the checkpoint of the same step was sealed, and the forecast went on from there one hour short, without a word. The
  writer now finishes. A run that an older version, a power cut or a full disk left that way heals: it goes on from the
  checkpoint before the missing hour, makes it again, and says so. Files moved away after they were finished count as made.
  tests/test_forecast_resume.py, tests/test_stream_writer_ctrl_c.py.
- The 15 km globe (2,621,442 cells, the default suite) ran 6 h on four 96 GB cards of one host. docs/gfs-v17.md names what
  it held: up to 92,253 MiB a card and 348 GB of the machine's main memory.
- A step that loses stability goes back to the newest checkpoint and on with half the step, then on its own step again, on
  every route; the run ended there. Strict numerics stops as before. tests/test_forecast_resume.py.
- A forecast that loses stability again after going back keeps the shorter step to its end; a resumed forecast that lost
  it stopped with exit status 1. tests/test_forecast_resume.py.
- `woof hex resume RUN --hours N` runs a region past the hours it was prepared for: the boundaries are written through
  the new end. The run stopped at its old last hour. tests/test_regional_lbc_series_complete.py.
- A run resumed with its earlier hours put back in its folder, as on another machine, draws the maps over an hour window
  (1 h and 6 h rain, updraft helicity and run wind maxima) as each later hour closes; they waited for the end pass, as
  the run's list of closed hours began at the restart. tests/test_first_look.py.
- A resumed global run is one run again. `woof hex global` moves the stopped forecast's folder aside before it
  resumes, and the maps, the export and the scoring then read the resumed hours only: a ten-day run resumed at day 6
  ended with four days of maps. The hours before the resume are linked back into the forecast folder, and no space is
  used twice. tests/test_resume_keeps_one_forecast.py, docs/global-door.md.
- A zoom globe that goes on from a checkpoint (`--forecast-arg=--restart-from`) exports beside its forecast only the
  hours after the checkpoint; the live export waited for the hours before it, which the forecast does not write again,
  and the command then waited its full 15 minutes after the forecast. tests/test_resumed_live_export.py.
- A run continued from a checkpoint takes the same first step as the run that did not stop. Its first wind reconstruction
  took another kernel, which rounds differently in binary32: on a 3 km `convection_permitting` region the two runs were up
  to 0.9 K apart in 2 m temperature within the hour. A checkpoint also carries the cloud fraction held between two
  radiation calls; a continued run had no cloud until its next one. tests/test_mpas_resident_sync_v842.py,
  tests/test_moving_mpas_route.py.
- A default global run resumes from its checkpoint with another time step, on one card or several, so a run that stopped
  on an instability goes on with a shorter step from where it stopped. The checkpoint's time must be a whole number of
  the new steps; one that is not is refused with one that is. tests/test_restart_step.py.
- A run that stopped on several cards resumes on any count of cards. With the default global physics and the WOOF-ArWen suites a
  checkpoint holds each card's own columns; it now names them, so it is put together and cut again for the cards of the resumed
  run (an array that cannot be cut is refused by name). A plain resume takes the count that wrote it, or what the machine has;
  it chose its cards anew, so a checkpoint written on two cards was refused on a machine with four. One written by 0.7.13 or
  earlier resumes on its own count only, and asking for another is refused at once with the command that resumes it.
  tests/test_restart_ranks.py, docs/manual/12-same-host-ranks.md.
- A checkpoint refused for its physics names the settings that differ, with the checkpoint's value and the run's.
- A forecast restarted with an analysis takes the ground of the analysis too: skin temperature, soil temperature and water, water
  on leaves, and snow, as NOAA's own cycling start does. It took the air alone, so what an analysis had put right in the ground
  was lost, and nothing said so. It also takes the particle numbers and the graupel volume, where the file names them (global
  attribute `analysed_numbers`): from 0.4.11 to 0.7.13 graupel that an analysis had added began with no particles, which TEMPO
  reads as the densest hail. A value goes in where it differs from the forecast's own; an analysis that leaves the ground alone
  changes nothing. What the file does not hold goes on from the forecast. A land surface with four soil layers takes the change of
  soil temperature from a file on nine levels as the mean of each layer. The run prints both lists and the receipt keeps them
  (`ground`). On one card, several cards and local time steps, with every physics but `gfs_v17`, whose land has its own fields.
  With `--iau on` the analysis comes in as an increment of the air; the ground then goes on from the checkpoint, and the run says
  so. tests/test_analysed_ground_in_a_restart.py, tests/test_rda_restart_numbers.py.
- A forecast that restarts on an analysis no longer cools or warms dry ground at its first step (`hrrrv5` and every suite with
  the RUC land). The land charged the ground for the vapour the analysis had put into the air: 2 g/kg more cooled the skin of
  dry west Texas by 1.7 C in the first step and the 2 m temperature by 0.25 C, gone in 6 to 12 minutes. The vapour at the skin
  now follows the air where the ground is dry, and 0.01 C is left. The run's receipt says how many cells moved.
  `--physics-mode exact` keeps MPAS-A's. tests/test_analysed_ground_in_a_restart.py.
- `python -m woof.hex.mpasphys.rrfs.tempo_refl_v303 FILE` rewrites an analysis' reflectivity with the corrections the run
  that wrote the file had (its `physics_corrections`). It used the pinned operator, up to 1.6 dB lower in melting snow and
  0.03 dB on average (3 km, Iowa, 21 May 2024).
- A forecast that turns unstable stops at the step that did it and says the hour, the place, the height, the strongest updraft
  and wind, the step it used and the step to try, on the screen and in `forecast-stopped.json`. It said that a validation flag
  had refused the step, and on the MPAS suites it ran on to the next output first. tests/test_forecast_stop.py,
  tests/test_checked_step_winds.py.
- A map that falls between two whole seconds no longer ends the forecast, as with steps of 22.5 s and maps every 10 minutes. A
  run that lost stability and went on with such a step by itself met it too. tests/test_native_geometry.py.
- A resumed global run that stops again resumes with the same command; the second time it named a checkpoint that had moved.
  tests/test_resume_aside_relative.py.
- A forecast that died on a full disk no longer holds its card. The command and the program that keeps its hours waited for each
  other: one held a card for 2 h 13 min. tests/test_store_record.py.
- Ctrl-C or `kill` on `global`, `regional`, `country`, `mesh-plan`, `s2s` and `hillclimb` ends the forecast it started, is
  recorded as stopped and said in one line. After a `kill` the forecast went on and held the card. A forecast whose maps are
  still being drawn when it ends says so, and names the switch that waits for them. tests/test_run_stop.py,
  tests/test_nothing_left_running.py.

### Cards, memory and speed

- A `hrrrv5` region takes a third to nearly half less time than with 0.7.13. Seconds of steps a forecast hour, without the start
  and the files, 0.7.13 then 0.8.0, one run of each on one 32 GB card, 86,000 to 121,000 cells: a storm day over Iowa at 3 km
  40.8 and 26.0, a winter night over Kansas at 3 km 47.2 and 26.0, the West in December at 3 km 37.5 and 24.1, Iowa at 1.25 km
  150.1 and 84.2. A step is shorter to compute (0.145 s for 0.204, Iowa) and longer in the forecast (20 s for 18 s at 3 km). It
  uses more card memory where the card has it: 24.9 GB at the highest for 19.6 (Iowa, 86,380 cells).
- A run takes as many cards as pay for themselves. A default 60 km globe on a machine of eight cards took all eight for
  1.9 times the speed of one (3.3 s against 1.7 s a forecast hour, 0.7.6), and a run on the MPAS suites took one card
  however many stood idle. A run takes a further card now where each keeps about 65,000 columns of 55 levels: 60 km takes
  two, 30 km eight and 120 km one; it takes more where only that holds the run. A card another program uses is left
  alone, and the run prints its choice. The count for each mesh follows the splits measured on 0.7.6 (two, four and
  eight cards) and was not timed again on this version. `--devices` names cards as before. tests/test_card_choice.py,
  docs/global-door.md.
- A region on the MPAS suites uses the idle cards of the machine by itself. It ran on one card unless `--devices` named
  more: a 558,999-cell 3 km `hrrrv5` region stepped a forecast hour in 182 s on one card, 95 s on two, 51 s on four and
  32 s on eight (0.7.6). The regional door takes the free cards that pay, as the global doors do. A region too large for
  its cards is refused before the mesh and any download, in words that say how many cards like these hold it.
  tests/test_region_takes_cards.py.
- A run takes any number of cards, not only 1, 2, 4 or 8. A machine with three cards ran a 30 km globe on two, and one
  with five, six or seven ran it on four. tests/test_card_choice.py, tests/test_samehost_automatic_v841.py.
- On Windows and WSL2 a run that fits one card stays on one. Such a machine has no rank processes, so several cards run
  as threads of one process, slower than one card (1.03 s a step on two against 0.50 s on one, a 1 km region, 0.7.6), and
  a machine with two cards took both. A run that does not fit one card still runs over several there, and says that fast
  runs on several cards need Linux. tests/test_card_choice.py, docs/manual/12-same-host-ranks.md.
- A forecast on several cards takes the fast parts one card takes: the replayed dynamics, the fast scalar transport of a region and
  the fused acoustic step of 59 levels. A 3 km `hrrrv5` region of 31,251 cells takes 0.031 s a step on two cards, for 0.060 before
  and 0.045 on one; one of 120,467 cells 0.097 s, for 0.103 and 0.166. Large globes take the time they took. In strict numerics
  two ranks give one card's words. tests/test_fast_regional_transport_ranks.py, docs/fast-mode.md.
- In the default numerics a forecast on one card and the same forecast on several differ by rounding, which grows as in any
  forecast: after 6 hours of a storm day over Iowa 8.0 and 8.1 % of the region had echo over 35 dBZ. Two and four cards gave the
  same forecast in every field. For one answer on any count of cards use `--numerics strict`. docs/manual/12-same-host-ranks.md.
- The rank processes of a forecast on several cards run on the processors of their own card by default; only the thread
  route did, and only with `WOOF_HEX_RANK_AFFINITY` set. Each rank prints the mask it runs on, or why it is not bound, and
  the receipt keeps it (`cpu_affinity`) with the count of graph launches. tests/test_rank_affinity.py.
- The GPU extras (`gpu-cu12`, `gpu-cu13`) install NCCL on Linux, so `--samehost-transport auto`, the default, copies
  halos card to card wherever every pair of cards reaches the other. On a plain `pip install "recast-woof[gpu]"` it found
  no NCCL and staged every halo through host memory: 8.6 GB per card over 60 steps of a 1 km region on two cards. The
  NCCL floor is 2.27, so each CUDA extra installs beside a PyTorch of the same CUDA. tests/test_extra_pairs.py,
  docs/manual/12-same-host-ranks.md.
- Asking for card-to-card copies (`--samehost-transport peer`) no longer makes two cards slower than one. It moved the
  run from one process per card to threads of one process: 1.03 s a step on two cards for a 1 km region, where one card
  takes 0.50 s and two processes 0.27 s (0.7.6). The run keeps one process per card and copies card to card through NCCL
  where every pair of cards reaches the other, through host memory elsewhere, and says which. On the default physics the
  word was ignored and does the same now. A run that has to use threads says what they cost. tests/test_rank_processes.py,
  docs/manual/12-same-host-ranks.md.
- The peer-to-peer halo switch (`WOOF_HEX_P2P_HALO=1`, option) copies card to card again with CuPy 14.3.0, and a run that
  asks for it and cannot have it says so on the screen: `fast mode: card-to-card halos between ranks 0 and 1 ... not
  taken: <why>; these halos go through host memory`. With CuPy 14.3.0 0.7.13 staged every halo through host memory, and
  only the transport's receipt said it. Where NCCL carries the halos one line says that the switch does nothing.
  tests/test_p2p_halo_transport_v841.py.
- Two rank processes on one card (`--devices 0,0`, or more ranks than cards) run again with CuPy 14.3.0, which a fresh
  install of 0.7.13 brings. CuPy 14.3.0 refuses a CUDA memory handle that holds a byte above 127, so the ranks could not
  share TEMPO's tables and a `hrrrv5` or RRFS forecast stopped at its start with "OverflowError: value too large to
  convert to char". With `--numerics strict` two ranks give the one-rank `hrrrv5`
  forecast in every word (3 km region, 1 h). tests/test_device_share_radiation_budget.py.
- A run on several cards with `WOOF_HEX_PER_RANK_OUTPUT=1` (one file a card) no longer stops at its first frame when it writes
  the largest 10 m wind, hail or smoke. The first card was handed those fields for the whole mesh; now every card keeps its own
  cells. tests/test_hailcast_wiring.py.
- `woof hex forecast --devices 0` runs an MPAS suite on that card; it was refused with "needs at least two rank devices".
- Automatic card choice on a machine without CuPy goes on without the cards' free memory instead of stopping with "No
  module named 'cupy'". tests/test_samehost_automatic_v841.py.
- The column schemes of a default run take their work memory in turn from one block: MYNN-EDMF sizes it, TEMPO and RRTMG
  borrow it. RRTMG runs the engine's one-kernel solvers, which keep no array for each g-point (`WOOF_FAST_DEFAULTS`, now
  set by the hex door). On a 10,739-cell `hrrrv5` region the arrays alive at the fullest moment fall from 6,195 to
  4,218 MiB. The block changes no byte of a forecast; `GPUWM_HEX_PHYSICS_BLOCK=0` gives each scheme an area of its own.
  docs/fast-mode.md, tests/test_physics_block.py.
- Card prices come from measured runs of the binary32 default, and the card decides how much work memory a run takes. The price is
  the highest use measured with that much work memory, plus 10 %. A run that fits with full work areas takes them; one that does
  not takes small ones, which give the same bytes about a fifth slower. One line of the log says which and why (`woof hex: work
  areas: ...`), and `mesh-plan`, every plan, the card counts and every refusal follow the same rule. The binary32 default holds
  more than the default of 0.7.13 did: 18,152 MiB against 15,064 for a 59,327-cell `hrrrv5` region (3 km, 324 km radius), and
  13,984 with small work areas. That region runs on a 24 GB card with full areas and on a 16 GB card with small ones. An `hrrrv5`
  region of about 108,000 cells keeps full work areas on a 32 GB card, with radiation batches of 1,024 columns: 25,926 MiB and
  .160 s a step, against .183 s with small ones, every field the same. `WOOF_HEX_FAST_SMALL_WORK=1` or `=0` takes the choice from
  the card. The front page and chapter 6 of the manual list what a plain command asks for. docs/fast-mode.md,
  tests/test_fwd_speed_memory_price.py, tests/test_readme_card_table.py.
- A region too large for the card is refused with the largest one that fits, as the option that asks for it
  (`--radius-km 282`). tests/test_fwd_speed_memory_price.py.
- The card check counts what fast mode holds on every suite of the MPAS physics, on globes and regions, in the plans that count
  cards too. Only an `hrrrv5` region was priced: any other run with `GPUWM_FWD_SPEED=1` was admitted at the price of default
  numerics and could run out of card memory part way. The rest use the one measured price (1,700 MiB and 13.5 % more) until each
  has its own. Where only the fast path's work memory is too much, the run keeps binary32 with small work areas and says so
  (`WOOF_HEX_FAST_SMALL_WORK=1`): the same forecast, a little slower. tests/test_fwd_speed_memory_price.py.
- A globe or region on the MPAS suites whose card has the memory asked for and little more takes its radiation in batches
  of 1,024 columns instead of up to 4,096, with the same forecast value for value: an hour at 120 km held 6,586 MiB
  instead of 7,422 on a 24 GB card. The wide batches came with 0.7.10 and the prices are older than they are.
  tests/test_compact_memory_admission.py.
- In binary64 (`WOOF_HEX_FAST_DEFAULT=0`) a 10 or 12 GB card is asked for what a 120 km globe with the `convection_permitting`
  physics holds: 6,182 to 6,510 MiB, 10,078 before, which refused a 10 GB card a run the manual showed it doing. Only two card
  sizes had a measured low-memory price; the others are carried from them by the count of multiprocessors, with 10 per cent on top
  (24 GB cards: 8,085 MiB at 120 km, 18,611 at 60 km). A plain command, which computes in binary32, asks 8,736 MiB at 120 km, and
  20,605 at 60 km on a 24 GB card. The manual says what each card is asked for now, and that the default physics takes a 16 GB
  card at 120 km. tests/test_compact_memory_admission.py, docs/manual/06-forecast.md.
- Globes and regions of the default physics with fewer than 41,000 cells are priced by their size. Every such mesh asked
  the 13,112 MiB of a 120 km globe, so a 240 km globe with a 60 km region (13,194 cells) was refused on a 10 GB card; it
  asks 8,150 MiB now. A 240 km globe held 6,930 MiB for 6 h. tests/test_gfs_v17_price_cliff.py.
- A 60 km globe with the default physics asks one card for 28,877 MiB, 31,600 before, so a 32 GB card that draws a desktop
  runs it. The physics took as much of the card for its scratch as it could use; a card without room for that much keeps
  the scratch at 1,024 MiB and steps the same columns in more passes. A 60 km globe with a 30 km region asks 31,298 MiB,
  34,021 before. A card with room keeps the whole scratch. tests/test_physics_scratch.py, docs/gfs-v17.md.
- The card check counts the coupled ocean. A run with `--ocean-mode coupled` was priced as the same run uncoupled: at
  120 km with the 1 degree ocean it held 13,674 MiB where the check asked 13,112 MiB, and could run out part way. The
  ocean's part follows its grid (about 2.1 GB for the 1 degree ocean of 75 levels), on the card it runs on, on both
  physics routes and over several cards. tests/test_coupled_ocean_card_memory.py, docs/coupled-ocean.md.
- The computer's own memory is checked before any download. Only the card was: a computer with 31 GB of memory stopped a
  120 km forecast part way, twice (0.7.6), and the manual called the need modest. The global, regional and forecast doors
  compare the free memory with what the forecast's process holds (about 5 GB at 120 km, 11 to 15 GB at 60 km), refuse in
  one sentence where it does not fit, and keep that much free from the kernel compiles. Every plan names it, and
  `woof hex doctor` says the largest mesh this computer holds. tests/test_host_need.py, docs/manual/01-what-this-is.md.
- A forecast that runs out of card memory says so. It blamed another program, or said "the physics seam is retired", or on
  the MPAS suites printed a bare traceback. It says now how far it got, what it held of the card and what makes it fit,
  on both physics routes and over several cards; running out of the computer's own memory has its own sentence.
  tests/test_driver_floor_refusal_words.py.
- A 15 km globe on four or more cards warns when other cards of the machine are at work, by number, before it starts. Such
  a run restarted one whole machine three times and completed with the other cards idle; the cause is not known. It is in
  docs/known-issues.md now; only a paragraph of docs/gfs-v17.md said so. tests/test_card_choice.py.
- The list of globes says what the 120 km one needs with today's default physics: a 16 GB card with 13.1 GB free. It
  said the default asked a larger card, which was true of the older binary64 state. data/global-runs.v1.json.
- A globe replays its dynamics step as one CUDA graph again. The passes before the capture ran the acoustic steps another
  way than the capture could, so kernels were loaded inside the recording, the card refused it, and every step ran without
  the graph. tests/test_fast_dycore_fusion.py.
- A `hrrrv5` region replays its dynamics step as one CUDA graph, as `convection_permitting` does. The capture built its
  mesh tables again on its own stream, no longer matched its trial pass and was dropped without a word, in every release
  since 0.4.15. The scalar boundary ring of every region uses its copy kernels; a wrong attribute name had kept them
  off. tests/test_plain_run_takes_every_fast_part.py.
- A region on the suites of the other physics route (`rrfs_v2_*`, `arwen_*`, `tempo_edmf`) takes the fast boundary ring copies
  too. The forecast is the same, byte for byte. tests/test_plain_run_takes_every_fast_part.py.
- A run's stored hours catch up faster: a view keeps one waiting hour for every 4 of its cores, at most 6, at once; the
  bytes of every stored hour are the same. `WOOF_HEX_KEEP_HOURS_AT_ONCE=1` keeps one after the other.
  tests/test_store_record.py, docs/store.md.
- The stored hours of a run (its maps' and globe's data) catch up faster. When hours wait, the next one is converted while
  the one before it is imported, and the keeper takes every core once the forecast has ended instead of half of them.
  Seven hours of a 120 km globe took 33.6, 79.2 and 40.4 s against 44.9, 90.1 and 41.8 s, in turns on one busy 24-core
  computer, and the stored files hold the same bytes. An hour still costs more processor time than the card needs to
  forecast it at 60 km.
- The plan of a zoom globe quotes the time the forecast takes. A 24 h storm run on a 163,000-cell 3 km zoom globe was
  quoted 1 hour 45 minutes on one 32 GB card, from a one-hour run whose start-up was counted 24 times; it is quoted 25
  minutes now, from 0.7.6 runs that tell start-up, steps and radiation apart. A card nobody timed gets the time of the
  same suite on another card, scaled by the two cards' speed, where the plan printed "no measured rate"; the line says
  whose run it is. tests/test_global_vr_mesh_plan.py, src/hexcore/data/card-fit-observations.v1.json.
- A 60 km globe with the default physics runs on a 24 GB card from a plain command. What an empty card could not hold of a
  one-card run waits in the computer's memory, if that is less than 15 % of the card (`--host-memory auto`, the default; `off`
  never does). On a card held to 22,695 MiB, against the 28,877 asked, every history value of one hour was equal to the run on a
  free card, and a step took 0.537 s in place of 0.310. Not on Windows, WSL or AMD, nor for ensemble members or several cards.
  tests/test_host_memory.py.
- A zoom globe with `gfs_v17` and local time steps holds one copy of the aerosol climatology of its radiation instead of one for
  each rate class: 1,713 MiB for 6,853 with four classes. tests/test_gfs_v17_class_memory.py.
- A card number names the same card for hex, for `nvidia-smi` and for CUDA. On a machine with two kinds of card `--devices 1`
  could run on the other one, and the lists of cards counted another way than the run did. tests/test_card_order.py.
- A limit on CuPy's memory (`CUPY_GPU_MEMORY_LIMIT`) counts as the free memory of a run: it takes the small work areas or is
  refused before it starts, and one line says so. It was let on and ran out of memory in its first steps.
  tests/test_pool_limit_admission.py.

### Install and prebuilt kernels

- A new install loads the prebuilt kernels again, whatever CuPy and NVRTC release it has. A kernel pack served only the CuPy
  release and the NVRTC build it was made with. Since gpuwm 3.0.18 came out on 19 December 2026, pip installs CuPy 14.3.0 with
  0.7.12 and 0.7.13: no pack fitted, and the first run compiled every kernel. The same happened to an install that took CuPy for
  CUDA 13 without the package's extra, which gets NVRTC 13.5.79 since 7 December. Measured with 0.7.13 for one forecast hour of a
  3 km `hrrrv5` region of 200 km radius, from an empty home on a 24 GB card and 24 processor threads: 192 s in place of 102 s in
  all, and 113 s in place of 32 s from the first kernel image loaded to the end. The packs hold finished machine code, so they are
  now matched by CUDA major, card, source text and options alone, and one pack for each CUDA major takes the place of six files. A
  kernel that reads CuPy's headers is served under another CuPy only where it was shown to run the same instructions on the same
  constants; for the others the pack holds a second image, made with CuPy 14.3's headers. On 0.7.12 and 0.7.13, `pip install
  "cupy-cuda12x==14.2.0"` (or `cupy-cuda13x==14.2.0` with `nvidia-cuda-nvrtc==13.4.92`) brings the packs back.
  tests/test_cupy_identity.py, tests/test_hex_aot.py, docs/kernel-packs.md.
- The kernel packs hold the RRTMG longwave kernel that a current install asks for. They were built beside an older
  woof, whose longwave source differs, so every run with gpuwm 3.0.13 or newer compiled that one kernel at its first
  use: 5.7 s with fast numerics and 3.6 s with strict ones on one processor core. Where a new pack cannot be fetched,
  the one published before it is used. tests/test_hex_aot.py, tests/test_on_demand_assets.py.
- Prebuilt kernels for cards of compute capability 7.5, 8.0 and 8.6: one file for each of them and each CUDA major,
  fetched only on such a card, with the kernels of default runs; a strict run compiles there, as before.
  docs/kernel-packs.md, tests/test_older_card_packs.py.
- The GPU extras no longer ask for cuSPARSE, cuSOLVER and cuRAND, which no forecast loads: 0.8 GB less to download and 1.1 GB
  less on disk. With NCCL, which they now bring on Linux (0.3 GB), `recast-woof[gpu]` is about 2.1 GB to download and 4.0 GB on
  disk. The moving ocean, the moving wave spectrum and the seasonal reference compute without the three.
  tests/test_gpu_libraries.py.
- The store of compiled kernels keeps kernels built with CuPy 14.3's headers. Those headers name their includes through a
  macro with a parameter, which the store could not follow, so it kept none of these kernels and every segment of a moving
  `gfs_v17` run compiled the same ones again in the background (boundary layer, convection and radiation, 5 to 14 s each).
  tests/test_kernel_warm.py.
- The kernels a later run loads ahead of its forecast are recorded with the width they were compiled at, and are loaded
  only while the forecast would compile the same text. Plans recorded by 0.7.13 and older are not read: the first forecast
  of each kind records its plan again. tests/test_kernel_prewarm_form.py.
- Compiled kernels kept on disk follow a repair in woof. woof changes some kernels on their way to the compiler, and the
  stores hex keeps (the RRFS physics folders of docs/caches.md, and `mpas-strict-v842`, `hex-noah` and `mpas_mynn_v842` in
  the CuPy cache) named each image by the text before that. A machine that had run once kept its images when a later woof
  repaired a kernel. They are named by the text that is compiled, with the compiler, the options and the headers a kernel
  includes; what an older version stored in the RRFS folders and `mpas-strict-v842` is compiled once more.
  tests/test_mpasphys_strict_cache_v842.py, docs/caches.md.
- Columns that leave a search at different levels stay together on cards of compute capability 7.5 to 9.0. A break or a
  goto out of a condition let some of a group's 32 columns run on as a group of their own, and an address or a level
  counter the compiler keeps once for the group was then moved once by each: a value could go to another place, or the run
  stop. The searches of Thompson, WSM6, TEMPO, NSSL, MYJ, Kain-Fritsch, Grell-Freitas-Li, RRTMG's ozone lookup and the
  start's level search now end by their loop's own test, with the values they had; gpuwm 3.1.0 does the same for its own
  schemes. Runs of 0.7.13 over the Alps and the globe, compared call by call with one column to a group, gave one probable
  case: one call of the glacier land scheme, temperatures up to 0.0099 K off, not seen again.
  `tools/build_kernel_packs.py` reads the machine code of every kernel it ships and stops at one with such an exit; it
  needs NVIDIA's `nvdisasm`. tests/test_one_way_out.py, tests/test_kernel_lane_exits.py, docs/kernel-packs.md.
- RUC land and the MYNN surface layer of MYNN 6.1 no longer use approximate exponentials, logarithms and division in fast
  mode; they take the accurate binary32 functions of CUDA and exact division. tests/test_fwd_speed_guards.py.
- TEMPO's tables are the same with glibc 2.36 (Debian 12) as with 2.39 and 2.43. One of their 770,560 words, a
  collection efficiency, came out different there in its sixteenth digit, because the table program took the arc tangent
  from the system's C library. It carries its own now. With 2.39 and 2.43 no word changes.
  tests/test_tempo_table_programs.py.
- Hex asks the installed woof where its programs are (`grib2_inventory`, `grib2_dump`, `met_intermediate`, `rw_wrfbatch`
  and the others). It read woof's package folder itself, so a woof that keeps them elsewhere would have looked as if it
  had none. tests/test_gpuwm_program_places.py.
- A new install downloads the prebuilt kernels of its own card alone, says how far it is, and goes on where a dropped connection
  left it. It fetched those of four kinds of card (235 MB) without a word. tests/test_pack_by_card.py.
- The physics tables of a first forecast come before it asks for the card, several at once, with their size said first. The 973
  MB that `gfs_v17` and `hrrrv5` share are downloaded and stored once, not twice. tests/test_table_downloads.py.

### Commands

- A finished `global` or `country` run leaves nothing running. It had started a scorer that went on for more than half an hour
  after the command had ended (a 24 h run on the 120 km globe, over a slow line) and filled 6 GB of disk without a look at the
  room left. The last line now says how to compare the run and what that costs: `woof hex score RUN/forecast`, or `--score`
  with the run. The scoring runs inside its command, says first what it downloads (about 3 GB for those 25 hours, at most
  1.9 GB on the disk at a time), reads only the messages it needs from an IFS file (36 of 142 MB), leaves 5 GB of the disk
  free, and Ctrl-C or `kill` ends it with its downloads. `WOOF_HEX_OBSERVATION_SCORING=background` is the old way, for a
  live cycle whose observations are still to come. The forecast is unchanged byte for byte. tests/test_nothing_left_running.py.
- One word works on every command. The output folder (`--work-dir`, `--out-dir`, `--casedir`, `--out`, `--output`), the
  place (`--point`, `--at`, `--lat` with `--lon`, `--center-lat` with `--center-lon`), the grid spacing (`--fine-dx-m`,
  `--fine-km`, `--dx-km`, `--resolution-km`) and the analysis of a recentred ensemble (`--analysis`, `--recenter-on`) had a
  different name on each command, and another's stopped it. Each command reads them all now. `ensemble --analysis`
  recentres water and snow as a ratio to the members' mean, as `recentre` and `regional` do; it added the difference,
  which could go negative and stop the run. `--recenter-humidity specific` (or `additive`, the old word) keeps that.
  tests/test_option_spellings.py, docs/recentre.md, docs/hourly-ensemble.md.
- `woof hex --help` groups the commands, and `global`, `regional` and `forecast --help` show their everyday options;
  `--help-all` lists every one. tests/test_help_pages.py.
- `woof hex doctor` says in its first line whether a forecast will run here and what to type next, and fails where
  none can. `woof hex fetch-assets` takes only the files this machine uses; `--all` fetches every pinned one.
- `woof hex doctor` names a first forecast that fits the card.
- READY in `woof hex doctor` prints the README's first forecast word for word (`--row global-240km` on a 10 or 12 GB
  card). It printed another line, after which the README's own forecast was refused in the same folder.
- `woof hex doctor --backend amd` names its first failed check with the install step for it and skips the CUDA kernel
  pack check; it gave the command that had just failed as its remedy. tests/test_hip_doctor.py.
- A misspelt option stops the command and names the one meant, also when it is passed on with `--forecast-arg`:
  `--physics-suit=hrrrv5` ran the default suite. Option names are no longer accepted shortened.
- A name in a physics namelist that MPAS does not have is refused before the run starts, with the closest real one; it
  was ignored. A misspelt cloud-overlap word (`config_radt_cld_overlap` and its decorrelation-length word) is refused
  before any download, with the closest valid word.
- A scheme typed with `--physics` that another choice of the run replaces is refused while the run is planned, with the
  scheme that would run and the reason. `config_sfclayer_scheme=sf_monin_obukhov` on the default suite was accepted and ran
  `sf_mynn` without a word. A namelist that holds the word is read as MPAS reads it.
- A suite that exists but is not one the command runs (`woof hex global --physics-suite rrfs_convection_permitting`, a
  suite of NOAA's fork) is named as such, with what it is for; before, the refusal said there was no suite of that name
  and asked whether the same name was meant. tests/test_physics_guide.py.
- The plan of a region or globe refuses what its forecast would refuse. A forecast option the command does not know, a
  physics or time step the run cannot take, wind farms without the MYNN boundary layer or on a region, and chemistry on
  another suite than the ones that carry it passed the plan and stopped the run after the mesh, the download and the
  start were made. tests/test_door_slot_refusal.py.
- `--preset fast` with `hrrrv5` says what to do. It sent you to `config_pbl_interval`, which NOAA's suites refuse; they call
  land and boundary layer at every step, and the message now says so. In exact mode NOAA's code takes that setting and still
  calls both at every step, each over the whole interval; the message names that too. tests/test_mpas_route_flags.py.
- `--card` of the planning commands takes 8gb, 12gb, 40gb, 48gb and 80gb. A size with no measured row is priced as the
  card of that size with the most multiprocessors, and says so.
- `add-nest` names the folder it cannot find and says what it waits for. A mistyped run folder was waited for without a
  word for as long as the command ran; it stops after 10 seconds and names the folders beside it, and a wait prints a
  line at its start and one a minute. tests/test_nest_addon_fixes.py.
- `gfs_v17` carries smoke and dust (`--chemistry-config`): a plain global run with it keeps its suite. It left it for the storm
  physics, or was refused when `gfs_v17` was named. On one card with one time step for the whole mesh.
  tests/test_chem_transport.py, docs/chemistry-transport.md.
- `woof hex global` has a 240 km row (`--row global-240km`, the MPAS project's x1.10242 mesh), and `sensitivity --suite
  gfs_v17` takes a 3 h window of surface pressure on it from 15,000 MiB of free card memory. In the one such window that
  was run, on a 16 GB card, the forecast followed a 1 K change to 86 % of what the gradient predicts.
- `woof hex tc-verify` downloads its program on first use, as `woof tc-verify` does. It stopped with "executable
  unavailable" in every install. `woof hex --help` no longer lists `oracle-gate`, which needs a source checkout, or `ask`,
  which answers three kinds of question so far: both still run by name, and one line at the end of the list says so.
- The manual's quickstart is the two commands that make a forecast, `global` and `regional`, with today's output; the
  route by hand is an appendix. The manual says how to stop a forecast and go on from a checkpoint, and what the
  commands download, where it said neither exists. docs/manual/02-quickstart.md, docs/manual/06-forecast.md.
- The regional guide shows two measured runs, and the quickstart shows the health check as it prints. The front page starts
  with the install, a first forecast and what each card runs. The prebuilt kernels cover the 240 km globe.
- The quickstart's regional example is a day with storms on the map (Iowa, 21 May 2024 18Z), with the numbers of a fresh
  install.
- `global`, `regional` and `country` show each stage, each forecast hour, the warnings and the map page; the rest goes to
  `COMMAND-output.log` in the run's folder. Three 6 h regions had printed 4.3 MB. `WOOF_HEX_SCREEN=full` shows everything.
  tests/test_run_screen.py.
- `woof hex physics list` is a plain table of the suites, what each is for and where it is the default; a suite name nobody has
  gets the nearest one. `woof hex physics import` reads MPAS's own namelists by the forecast's rules.
  tests/test_physics_guide.py.
- Smoke and dust (`--chemistry-config`) emitted at the ground mix out of the lowest layer. The mixing of each layer had been
  read one level off, on the WOOF-ArWen column and the MPAS suites. tests/test_chem_transport.py.

### Scores, cyclone tools and long range

- The observation scorecard compares 2 m temperature and dew point at the station's height, for hex and for each reference that
  carries its terrain: 0.0065 K a metre for temperature (WMO's rate) and 0.0012 for dew point (our choice). On a 60 km globe
  against 4,953 stations one hour into a run the temperature bias goes from -0.53 K to 0.00 K and the rms from 2.72 to 2.47 K.
- `woof hex s2s`: the wind products near the poles point the right way. The nearest cell's wind was taken without turning it
  to the grid point's own axes, so the rows at the poles were 10 to 18 m/s wrong; 2 m/s is left. Equatorward of 60 degrees
  nothing changes to speak of.
- The tracker that follows CAPE and shear reads the mixed layer by mass and the vapour as a mixing ratio; its CAPE was
  24 % too high on a real start. tests/test_setup_targets.py.

### Derivatives and questions about a forecast

- A gradient can ask for cloud, rain, ice, snow or graupel where the forecast has none. The derivative there was exactly 0
  in the transport's limiter, in a region's second floor at zero and in TEMPO, so an analysis could never add any; it is now
  the one from above. On the packed 12 km example 0.3 g/kg of cloud water put into clear air changes the forecast by -0.172 K
  over 15 minutes, and the gradient says -0.176 where it said -0.008; on a real 3 km region (compiled route) -0.580 K, -0.602
  and -0.017. Rain reads 2.2 times the forecast's change there and snow 1.4; cloud water in air colder than 236 K is not to
  be used. The forecast does not change. A reverse step of that region takes 10 to 12 % longer. A kernel set made earlier has
  its two transport kernels replaced when it is loaded; a plan recorded earlier in which one of the species was zero
  everywhere has to be recorded again for that species. docs/differentiable/COMPILED-REVERSE.md,
  tests/test_ad_recorded_clear_air.py.
- `--reverse compiled` gives a derivative to cloud, rain, ice, snow and graupel added to clear air by the tracer transport, and to
  every species that is zero everywhere at the start; both read zero. tests/test_ad_compiled_clear_air.py,
  tests/test_ad_compiled_forward_forms.py.
- The full check of `sensitivity`, `adjoint-test` and `tangent` on `gfs_v17` reads the change up and the change down
  apart. It read their mean alone, so a forecast that followed a gradient one way only would have been offered it as
  AGREES TO FIRST ORDER. No measured window has shown this; it was found with a test model. Such a window now reads NOT
  JUDGEABLE, and an edit is placed only where both ways are inside the range. tests/test_ad_gfs_v17_door_taylor.py,
  docs/gfs-v17-sensitivity.md.
- `adjoint-test --compiled-model regional-moist` no longer fails one time and passes the next on a block too small to judge.
  The condensate changed the measure by 9e-8 of 283, two runs of one command part by 7e-8, and the block was judged when
  two such differences happened to agree. A block now counts only ten times above the measure's rounding.
  tests/test_ad_compiled_regional.py, docs/differentiable/COMPILED-REVERSE.md.
- `woof hex param-grad --knobs sas` compiles against gpuwm 3.1.0, whose convection has one argument more.
  tests/test_ad_compiled_reverse.py.
- `ask` and `hillclimb investigate` measure a question about the wind by the mean 10 m wind speed in its circle
  (`--measure wind10_mean`). It was the strongest wind there, which is one point of the map; "strongest wind" and "gust"
  still ask for that. A question about a high that names no place takes the high with the largest error; it took a low.
  Both kinds are still refused while planning, because none has been run from start to finish that way. Can be asked:
  what caused this (a low, rain); would another start have caught it (a low); a forecast (a low). Refused while
  planning, by name: would another start have caught the rain; what caused the temperature; what caused the strongest
  wind; what caused the wind; would another start have caught the wind; would another start have caught the temperature;
  any question about a high; any question about where the rain fell; any question about a box's mean surface pressure;
  was it the physics; how uncertain is it; is it a bias; what if; zoom in; a forecast's rain, 10 m wind or 2 m
  temperature. tests/test_hillclimb_investigate.py.
- A question to `ask` or `hillclimb investigate` about the deepest low, or the strongest high, that names no place
  measures that one. It took the low whose pressure differed most from the analysis, which can be another low. A question
  about "the low" still takes that one, and the plan says which rule it follows. On the maps, the labels of two lows that
  lie close together no longer cover each other. tests/test_hillclimb_investigate.py.
- The report of a "what caused this" question gives each edited member's largest change in sea-level pressure beyond the
  edit's reach (4,860 km in 3 h). In one question of 20 December the members, the decoy's too, had spots of up to about
  1 hPa in a low far from their edits, and nothing said that the edits had not made them. Any change to a run leaves
  such spots, however small. On the 240 km mesh, 2 h on and beyond 5,000 km, an edit of 0.001 K changed the surface
  pressure by up to 2.3 hPa, as one of 1 K did.
- `ask` and `hillclimb investigate` refuse a "what caused this" or a "would another start have caught it" question while
  planning when the hour it ends at has no analysis yet. With a `--cycle` whose last hour was still ahead they ran the
  forecasts first and failed at the analysis step. The refusal names the newest `--cycle` that can be judged. A forecast
  question still runs for an hour ahead. tests/test_hillclimb_investigate.py.
- `ask` and `hillclimb investigate` take the 120 km forecast on a card that cannot hold the 60 km one, from 20,500 MiB
  free, and the plan says so. Every question on a 24 GB card was refused. "What caused this" about a low takes its
  gradient on the 240 km mesh there, for direction only; about rain it stays refused. docs/hillclimb-investigate.md.
- The `aim` of `hillclimb edit` gives in `aim.json` the hour its prediction is for and whether the runs keep a history
  frame then. With the defaults they keep none: the prediction is for 48 minutes and the first frame is at 6 h. The help
  of `--one-lease` says that an aim's gradient and the first hour of a mesh-plan base ask for the card themselves.
  tests/test_hillclimb_edit_aim.py, docs/hillclimb-edit.md.
- `woof hex hillclimb` compares two recipes on the cases both ran, and a range over a few cases holds the true mean as often as it
  says. tests/test_hillclimb_climb.py.
- Gradients on more than 64 levels no longer lack three parts: the weight of moist air, the vertical transport and the
  coefficients of the sound waves gave zero there without a word. tests/test_ad_reverse_above_64_levels.py.
- With `--inner-physics simplified` (option) a clear sky is clear, 886 W/m2 of sun at the ground where it had 752, and heat no
  longer leaves warm ground up to twice too fast. tests/test_ad_compiled_simplified_physics_gpu.py.
- The derivative to rain in clear air below 0 C no longer has the wrong sign. It was read with a trace of ice, snow and graupel
  beside it, onto which the rain froze. Rain colder than -20 C is still not to be used. tests/test_ad_clear_air_table.py,
  docs/differentiable/COMPILED-REVERSE.md.

### For those who build the package

- The release check of this package runs every capability once on each physics route on a card, and times local time
  stepping against the fixed step on the 96 to 3 km zoom globe. The program for it was in the tree and nothing called
  it; a release check without a full passing run of the same source is red now. tests/test_both_routes_gate.py.
- The repository's own `battery` workflow can run its tests again. It was red on every release from 0.7.8 to 0.7.13; on
  0.7.13 two test files needed CuPy, which its machine does not have, and it stopped before the first test. Behind them
  stood seven tests that needed CuPy, eight decode workers or two threads alive at once, and now say so. A region cut
  from a kept run with a single scheme choice (`--physics config_microp_scheme=mp_p3`) now stops by name on a machine
  without CuPy, where the choice cannot be read. It was prepared for the suite's own microphysics, with no word said.
  tests/test_handover_numbers.py.
- The release workflow uploads a Windows wheel attached to the release only when the wheel it built, made for Windows
  with that wheel's own programs, is the same bytes (`tools/build_windows_wheel.py --same-as`); a release without one
  uploads the Linux wheel and the sdist as before. tests/test_windows_wheel_release.py.

### New commands and options

- `woof hex zoom --storms` and `mesh-plan --storms`: fine areas round the next day's storms from one command. They read
  the next 24 h of the GFS run of `--cycle` (rain, 10 m wind and gusts, sea-level pressure, 850 hPa vorticity, CAPE),
  find and rank the storms, size their areas to `--storm-cells` (by default what the card holds) and hand them to the
  mesh door; `--storm-guidance` takes an archive in place of GFS. tests/test_storm_regions.py.
- `woof hex moving follow`: a storm (`--storm SID`, its IBTrACS track fetched) or a place (`--point LAT,LON` with
  `--target`, `--tracks`, `--best-track`, `--segment` or `--path`) followed from one command, which runs the moving
  case, stage, prepare, run and products in order. A step whose output is in `--out` is passed over, and `--resume`
  continues a stopped run. tests/test_moving_door.py, docs/moving-nest.md.
- `--host-memory on` runs a region or a globe larger than its card's free memory on one card: the arrays come from memory
  the card and the machine share, and what was read longest ago waits outside the card. The kernels and their numbers are
  the run's own: a 59,265-column `hrrrv5` region with the card held to 16,000 and 12,000 MiB free against 18,980 asked
  gave every history value of the run on the free card, in 36 and 57 s against 33 s. Every refusal for card memory names
  it; a card that cannot move memory while a kernel runs (Windows, WSL, HIP) says so. tests/test_host_memory.py.
- `woof hex export --grib2` writes GRIB2 beside the NetCDF files: one `wrfsfc` and one `wrfprs` file a valid time
  with a manifest, by the exporter the engine package installs. `woof hex global --grib2` hands it to the export
  stage and `woof hex forecast --grib2` exports the finished run on its own grid. Hex could write NetCDF only before.
  With the new converter field sets `grib2` and `grib2-surface` the files also carry 2 m potential temperature, snow
  cover, ground heat flux, vegetation fraction, roughness length and leaf area index where the history has them.
  tests/test_grib2_door.py, docs/global-door.md.
- `--smoke` runs NOAA's wildfire smoke scheme on `hrrrv5`, over North America, with the fires a satellite saw: it sets the
  scheme's options, fetches NOAA's RAVE fires for each hour and maps them onto the run's cells. The history holds the
  smoke at the ground and in the column, and the maps show both. Until now it took eleven namelist options, and with those
  alone the forecast had no fires. docs/smoke.md names what it leaves out. tests/test_smoke_switch.py.
- `--smoke`: each forecast hour burns its own hour of fires, rain takes smoke out of cloud at the rate the cloud turns to rain
  (10.1 % in an hour of 20 mm/h where 21.5 % went), and the deposition fields are the fluxes they are labelled.
  tests/test_smoke_default_forms.py.
- `--smoke` runs on the cards of one machine (`--samehost-devices`): each card takes the fires of its own cells, and the
  two smoke planes are gathered into the one frame, as the wind maxima are. It was refused; several machines (`--hosts`)
  stay refused by name. tests/test_smoke_switch.py, docs/smoke.md.
- `hrrrv5` takes Thompson, WSM6 or NSSL microphysics, three cumulus schemes, Noah land or no drag, one at a time or
  together, with `--physics`. Only the whole selections of its table were admitted. Noah gets a start with four soil layers.
- `woof hex noaa-mesh --cycle YYYYMMDDHH --hours N --out PREP` fetches NOAA's public 3 km CONUS mesh and makes its start and
  its boundaries from GFS, hourly through 120 h. docs/benchmarks.md, tests/test_noaa_mesh_hourly_edges.py.
- `woof hex sounding RUN --point LAT,LON` draws the sounding at any place for every stored hour of a run, also while it runs.
  tests/test_sounding_door.py, docs/products-door.md.
- `--noaa-settings` on `regional`, `country` and `forecast` runs `hrrrv5` with NOAA's own choices where this release makes
  others; docs/hrrrv5-and-noaa.md has the table. tests/test_noaa_settings.py.
- `--checkpoint-hours every:N` writes a checkpoint each N hours and keeps the newest two; `--keep-checkpoints K` keeps another
  count. tests/test_checkpoint_keep.py.
- `--radiation-seconds` sets the interval of the `gfs_v17` radiation (3,600 s by default), and `--fast off` runs the default of
  0.7.13 on every command that runs a forecast. tests/test_gfs_v17_radiation_default.py, tests/test_switches.py.
- `hrrrv5` also takes Kain-Fritsch, the older Tiedtke, Kessler, aerosol-aware Thompson, the YSU, MYJ and older MYNN boundary
  layers, both MM5 surface layers, and the YSU and KIM drags. tests/test_route_table_rrfs.py.
- A point source (`woof hex pair`, `--source-table`) runs as a passive tracer on `convection_permitting`, `mesoscale_reference`
  and `hrrrv5`. tests/test_point_release.py.

### New, experimental, off by default

- `woof hex regional --roster ROSTER.json` runs the hex rows of a member roster as the members of one region, each with its
  own start, edges and random physics. Every member writes a pool folder in the form of woof's own ensemble members, so
  `woof ensemble-products --members LIST.json` draws members of both engines as one set. docs/regional-roster.md.
- A forecast can be restarted with one analysis after the other, each brought in over a time window (`--iau on`). After the
  first window the next one was refused. Another analysis inside a window that is still open is refused as before.
  tests/test_iau_new_window_on_restart.py.
- `--physics config_tempo_drops=experimental`: more and smaller raindrops under the melting level. Every graupel that melts
  away leaves a drop, and big drops break up as fast as in the laboratory.
- `--physics config_tempo_growth=experimental`: rain beside melting graupel evaporates in full, vapour that condenses on
  melting ice gives it its heat, rain and ice collect each other at their own sizes in place of the next table entry, and snow
  rimes at the speed it falls.
- `--physics config_mynn_sea_plumes=experimental`: plumes start over the sea at NCAR's looser thresholds of 20 November 2026,
  and take in more air inside cloud than NCAR gives them.
- `GPUWM_HEX_HAILCAST_ONE_STONE=1`: HAILCAST runs one hail stone a thread and looks for each stone's level first where it was a
  step ago. A call over 94 to 6,000 storm columns of 50 levels takes 5.1 to 5.9 ms, where it took 24.4 to 25.2 in fast mode and
  38.4 to 38.9 outside it (one 32 GB card, `wrf_39_noaa`). Outside fast mode every word is the same. In fast mode the hail sizes
  differ by rounding (at most .08 mm after 90 minutes of a 1.25 km region) and no other field does. Needs gpuwm 3.1.0.
  tests/test_hail_stones_v842.py.
- `GPUWM_HEX_FAST_B_OVERLAP=1`, and `WOOF_HEX_FAST_TR_OVERLAP=1` in a region as well, with the fast path on several cards of one
  machine: each card forms first what its neighbours wait for, and the rest while the exchange travels.
  `WOOF_HEX_HALO_HOT_STAGING=1` sends the packets in pieces through a small ring of shared main memory. On a 1.25 km region of
  108,724 cells on four 32 GB cards a step took .0538 s with the three, .0519 and .0511 s with the hail stones above as well, and
  .0559 and .0561 s with the switches off (720 steps each, in turn); after 90 minutes every field but the hail sizes was equal
  to the last bit.
  tests/test_listed_columns_v841.py, tests/test_hot_ring_v841.py, tests/test_open_round_v841.py.
- `WOOF_HEX_RUC_HEAT=whole` closes the heat of RUC's soil and snow to 0.03 W/m2: in the pinned RUC, and in WRF 4.6.1's, soil that
  freezes or thaws, thin or patchy snow and dry ground at noon gain or lose heat from nothing. The 2 m temperature is better on some
  nights and worse on others and by day, so the pinned form stays the default. docs/physics-suites.md, tests/test_ruc_heat.py.
- `WOOF_HEX_FROZEN_SOIL=repaired` brings the frozen soil of HRRR, RRFS and RAP starts nearer to 0 C: it is 4 to 6 C too cold
  against 114 soil stations on 45 winter days. On one frozen day in Kansas without snow, 3 km, 30 h, the 2 m temperature error falls
  from 1.89 to 1.76 C in woof; with `WOOF_HEX_RUC_HEAT=whole` hex's falls by about 0.1 C from 2.19 C, and over deep snow in
  New York it grows by up to 0.06 C. docs/init-sources.md, tests/test_frozen_soil.py.
- `--ruc-soil-step top-kept`: the start of `hrrrv5` and the RRFS suites without the drying of the surface level that the default
  makes (above, "no longer dries 45 cm of soil"). tests/test_ruc_soil.py, docs/rrfs-init.md.
- `--nudge spectral` or `--nudge grid` holds a region or a globe to its driving model above the boundary layer, the large scales
  alone or all of them, as WRF's analysis nudging does. A region reads its boundary files; `global --nudge` makes the driving
  model's files on its own mesh first. docs/nudging.md, tests/test_nudging.py.
- `--vertical-spec l59-v1`: a region with 59 levels and a lowest layer of 18 m. On a snow-covered New York night it was colder
  at 2 m than the 55 levels (bias -1.30 C for -0.22), so those stay the default. docs/hex-point-hrrr.md.

### Known failures (experimental, off by default)

- `--compiled-tempo` and `--compiled-tempo-smooth`: on one real start, 2 of the 27 tests of their reverse miss the bar of 1e-4,
  cloud ice by 1.9e-4 and, smoothed, rain by 1.1e-3 to 2.5e-3. docs/differentiable/COMPILED-TEMPO.md.

## 0.7.13

Requires gpuwm 3.0.14 or later in the 3.x series. Runs on the published gpuwm 3.0.14, 3.0.15, 3.0.16, 3.0.17 and
3.0.18; the WeatherNext starts below need gpuwm 3.0.18.

New:
- WeatherNext 2 starts, with gpuwm 3.0.18: `--source earth2-weathernext2` (and `-model2`, `-model3`, `-model4` at 0.25
  degree, `-mini` at 1 degree) on every start door: `init-source`, `global` and its ensembles, the zoom globe of
  `mesh-plan --run`, `regional` and `country`. The model starts from ECMWF IFS open data, GFS fills the levels above its
  50 hPa top, and member k starts from WeatherNext 2 member k. The weights are CC BY 4.0: the receipt carries the
  attribution and the maps the credit line. With an earlier woof every door says so before a mesh or a download.
- `--earth2-input DIR` starts any generated source (`earth2-*`) from a sealed forecast that `woof fetch --source
  earth2-MODEL` made, with no second inference. A regional or country run from a generated source now reads all its
  boundary hours from one forecast; each hour was an inference of its own. tests/test_earth2_input.py.
- The WeatherNext 2 Cyclones rows are `earth2-weathernext-cyclones` and `earth2-weathernext-cyclones-mini`, as gpuwm 3.0.18
  names them. Under the names `earth2-weathernext2` and `earth2-weathernext2-mini` they were the Cyclones model until now.
- `--compiled-tempo-smooth` (experimental, off by default) smooths the particle numbers as well: the rain number TEMPO
  sees is at least `qr / m` drops per kg (`sqrt(nr^2 + (qr / m)^2)`, `m` ten times the drop mass of the largest rain
  TEMPO keeps), and the ice number enters TEMPO in the share the gate gives cloud ice. The reverse of TEMPO's fall term
  goes as one over the rain number, so trace rain with almost no drops (1.2e-7 kg/kg with 2.3e-6 drops per kg in a real
  analysis) blew the gradient up, and trace ice entered TEMPO with all its crystals. A forecast and a gradient without
  the option are unchanged. tests/test_ad_compiled_tempo_fast.py, tests/test_ad_compiled_tempo_fast_gpu.py.
- GFS v17's physics from a generated start (experimental, runs only when named): `woof hex global --source earth2-MODEL
  --forecast-arg=--physics-suite=gfs_v17` begins from the model's atmosphere on ERA5's surface and soil. Each of these
  sources was refused with that suite. A plain run from them keeps its mesh's own physics, and its first line names the
  words that choose `gfs_v17`. tests/test_gfs_v17_row_earth2.py.

Faster, with the same numbers word for word:
- The `gfs_v17` gradient (`sensitivity`, `param-grad`, `adjoint-test`, and `hillclimb investigate` and `edit` through
  them), at 120 km on a 32 GB card:
  - The check's forward runs take 4 to 6 s a step, where they took 37 to 41: they keep nothing, so the physics and the
    microphysics run in the widest blocks of columns the card has room for. The binary64 ones take 5 to 6 s.
  - A step of the dynamics whose tape does not fit the card is reversed in parts on the card, each from a forward of its
    own. It went to files and back, 186 s a step, and takes 2 to 6 s. A card with no room for a part still uses files.
    tests/test_ad_step_parts_cpu.py, tests/test_ad_offload_frees_card.py.
  - The reverse of the microphysics takes columns of like length together and runs one column a block: 3.6 s a step for
    40,962 columns. tests/test_ad_tempo_sweep_cpu.py.

Results that change:
- Starts from ECMWF fields (`ifs`, `ifs-0p1`, `ifs-ens`, `ifs-gfs-top`, the AIFS rows and `era5`) on Noah and on the
  WOOF-ArWen route's Noah-MP begin with soil as wet as ECMWF's. ECMWF's land model keeps its water in other soils, with other
  wilting points and field capacities, and every release with these starts copied the amount, so that the ground began
  too wet in most places. The water now keeps its place between the two points, and above field capacity its place up to
  saturation. At 60 km from the IFS of 28 July 2026 00Z the top layer over the US Plains holds 0.134 on average, where
  it held 0.162. A woof with a map of ECMWF's soils takes the source's soil class from that map. The receipt names the
  source's soil model and the conversion (`source_soil`), and `--soil-remap off` keeps ECMWF's amounts. Starts from GFS,
  HRRR and RRFS are the same files as before. tests/test_source_soil_water.py.
- `hrrrv5` and the other RUC suites start from GFS, GEFS, ECMWF and every other source with four soil layers with more
  water in the ground than in 0.7.12. RUC's nine levels are made from the four layers by interpolation and a scaling of
  the water. The scaling now uses the water of all nine levels, where it used the last level's alone, and the deep-soil
  temperature sits at 3 m, where it took the third layer's place. Water from ECMWF's land model (the IFS rows,
  `aifs-ifs-soil` and `era5`) is first moved to the soils RUC runs on, whose wilting points lie above Noah's; Noah and
  the WOOF-ArWen route's Noah-MP keep their own soils. At 3 km over Iowa on 28 July 2026 12Z the top metre holds 173 mm from
  GFS, where it held 129, and 197 mm from the IFS, where it held 145. `--ruc-soil-step 1d6e370e` on `init`, or
  `WOOF_HEX_RUC_SOIL_STEP=1d6e370e` on any start door, gives every variable the values of 0.7.12. The receipt names the
  step that ran and both amounts (`source_soil`). Starts with RUC's own nine levels (HRRR, RRFS) are unchanged. Measured
  against stations, one summer day in each of two regions, as the mean absolute error of 3 km `hrrrv5` forecasts with
  0.7.12's step and with this one. Iowa, 28 July 2026, 15Z to 00Z, about 62 stations: from GFS 3.36 to 1.86 C in 2 m
  temperature and 7.12 to 5.11 C in dew point, from the IFS 5.98 to 4.17 C and 6.16 to 4.14 C. Eastern France, 7 July
  2026, 09Z to 18Z, about 38 stations: from GFS 1.29 to 1.06 C and 4.33 to 3.07 C; from the IFS the dew point is better,
  3.69 to 2.13 C, and temperature and wind are slightly worse, 1.23 to 1.45 C and 1.0 to 1.1 m/s. What remains: over
  Iowa on that day forecasts from the IFS are 4 C too warm on average, and those from either start 4 to 5 C too dry in
  dew point; over eastern France those from the IFS are 1.5 to 1.6 C too cool at 15Z and 18Z. tests/test_ruc_soil.py,
  docs/rrfs-init.md.
- Downloads that tried once now try again after a passing network fault: the cycle probe of `--cycle latest`, the S2S
  climatology, energy, products and OLR files, the chemistry files, the preset assets, the `gfs_v17` GEFS and ERA5
  files, the IBTrACS file, the observation cache, the stochastic GFS ranges and the bench's prepbufr. A reset, a
  timeout, an HTTP 408, 425, 429 or 5xx, or a file cut short is tried up to four times, with pauses of 1, 2 and 4 s.
  Any other answer, a 404 among them, stops at once as before. One reset used to end the run, and the S2S climatology
  and the IBTrACS file could be kept cut short. tests/test_download_retry_sites.py.
- A regional `gfs_v17` forecast starts on one card. It stopped before its first step: the start did not name its source,
  and two of the physics' column inputs were read from the wrong place. tests/test_regional_gfs_v17_start_receipt.py,
  tests/test_regional_gfs_v17_one_card_columns.py.
- Every hour of a run is drawn on one colour scale per map and view. Each hour chose its own from its own field, so the
  whole globe's 2 m temperature moved from -60 to 120 F to a lower range as Antarctica cooled, and the same sea changed
  colour in the loop. A whole-globe map now keeps the fixed 2 m temperature colours in every run. `RUSTWX_SCALES` and
  `RUSTWX_SCALE_HOLD` still choose. tests/test_one_colour_scale_per_run.py.
- A region starts from a generated `earth2-*` forecast. It stopped at its first hour: the receipt written beside the
  decoded file was counted as a second file. tests/test_boundary_member.py.
- A limited-area forecast writes the 0-1, 0-2 and 0-3 km updraft helicity that its maps read. Nine maps of an RRFS
  region were listed as unavailable without them. `--uh-layers` still chooses. tests/test_regional_uh_layers_default.py.
- A region started from `era5` reads its boundary times around the region, where it decoded and exported the whole
  globe before. One boundary time now writes 33 MB where it wrote 2.3 GB, and the init and boundary files hold the same
  values. The download itself is not smaller, because the store keeps each hour whole, so on a slow connection the
  start still takes as long as the download. A window wider than 180 degrees of longitude still reads the globe.
  tests/test_era5_region_window.py.
- The map of a single history frame is titled with the run's start and the frame's forecast hour. A frame of the one-card
  route (`cuda-history.*.nc`) did not name the run's start, so the 13Z frame of a run from 12Z read "Init 13Z, F000".
  tests/test_render_run_start.py, tests/test_history_frames.py.
- An observation scoring pass that is still running no longer makes a run folder again after it was moved or deleted; it
  ends and says so. tests/test_scorer_run_folder_moved.py.
- `woof hex doctor` says one thing about the installed woof. On 3.0.15 to 3.0.17 its first line read as if the engine
  were untested, and the next said it was tested. tests/test_engine_support.py.
- The help of `woof hex param-grad --reverse compiled` no longer says that the two SAS constants are refused: they are
  offered, and `--knobs` runs all ten by default. tests/test_ad_compiled_reverse.py.
- A contour line no longer shows above the decimal point of its own label (engine patch 0064): with height lines every
  1.5 dam, 142.5 could read as 142:5.
- The build stops when the renderer it made lacks this release's map work, or when a renderer patch is in the tree and the
  recipe does not apply it. tests/test_s2s_renderer_packaging.py.
- `tools/build_engine_bridges.sh` builds every bundled program from one gpuwm 3.1.0 source. The static builder's all-cores
  change and the surface series' lock were cut for an older woof, and the build stopped at each. Statics are the same bytes as
  gpuwm 3.1.0's own, in a quarter to a half of the time on 4 cores. tests/test_engine_bridges_bundled.py.
- The bundled renderer ends isobars at the map frame when a map is zoomed with its own `--bounds` (engine patch 0062). On
  sea-level pressure and 2 m temperature maps they ran up to a grid cell's width over the frame, into the margin and the
  colour bar. gpuwm 3.0.18 has the same fix. The maps of `woof hex products` and `render` are cut to their view before
  they are drawn and do not change.
- Whole-globe rain, snow and reflectivity maps of an ensemble have the globe's edge (the bundled renderer, engine patch
  0060), as the wind and temperature maps of the same set do. A rectangle framed them before, because the map was cut to
  the cells with rain in them. Maps of a region are unchanged.
- `hillclimb edit`: the beyond-noise maps show the differences they are drawn for. Their colours reached to the one cell
  with the largest difference. On a 60 km hrrrv5 set of physics edits the 2 m temperature map ran from -10 to 10 K for
  differences mostly under 1 K, so it looked empty. A map now keeps one scale for every hour, which reaches the largest
  difference in its window that a cell shares with most of its neighbours. Where a cell lies past it, that end of the
  colour bar is pointed, and the line under the title gives the largest. The member's minus-control map of the field has
  the same range; its bar was fitted to each hour by itself. `--products-only` redraws an older set.
  tests/test_hillclimb_edit_noise.py.
- Native-mesh maps from earlier releases had cell colours that did not match the colour bar; now they do. This concerns
  every `mesh:` and `meshdiff:` map, `hillclimb edit`'s beyond-noise and envelope maps among them. Each band of the scale
  was drawn in sixteen shades on the cells and in one on the bar, so a cell's colour could lie between two of the bar's
  and be read as a smaller value, and the largest values had a colour that was not on the bar (the bundled renderer,
  engine patch 0066). Maps already drawn keep the fault; drawing them again corrects them.
- Pressure differences read in hPa and height differences in metres. They were labelled `1e-3 hPa`, `1e3 Pa` and
  `1e3 gpm` (engine patch 0066).
- Each band of a run-difference map has its own colour at every range (engine patch 0066). Rounding gave some bands the
  colour of the band before: one band of the bars that end at 1, 0.5 and 0.25, and on the bar that ends at 0.1 the band
  just below zero, which was light blue where it should be neutral. An end of the bar that values lie past is pointed.
- The swath planner (`woof hex swath plan`, `woof hex cycle`) ends a storm's track where the storm is lost. A track's
  reach grew with every hour without a feature and the track never closed, so a storm lost early could take a
  different one far away hours later, and the plan put its swath across the gap. Each threat row now says how long its
  feature may go unseen (`maximum_missed_frames`, `maximum_gap_hours`): one frame or 2 hours for convection, heavy rain,
  damaging wind and fire weather, two frames or 6 hours for cyclones, winter storms and atmospheric rivers. The next
  frame always joins, so a storm seen in every frame is followed as before. tests/test_swath_track_lost.py.
- Height lines on pressure-level maps (925 to 200 hPa; the bundled renderer, engine patch 0059). The 850 and 700 hPa maps
  had a thin line every 6 dam and the 925 hPa map every 10, so a flat day over a 3 km region showed one line, or none,
  that read as a state border. These three levels now have a line every 3 dam, every 1.5 dam where the map's shorter
  side is under 800 km and every 0.75 dam under 350 km. A whole-globe map has one every 6 dam. 600 hPa and above keep
  6 dam, with 3 dam under 400 km and 1.5 dam under 150 km. Lines are 2 pixels wide, each second one 3, with a light
  edge and at least one label; a whole-globe map has no edge, and its lines at 600 hPa and above stay 1 and 2 pixels.
  The level and the view set the interval, never the hour's heights, so every hour of a run has the same one. Where a
  deep low packs the lines closer than 6 pixels, only every second one is shown there, or every fourth.
  gpuwm 3.0.18 has the same lines on its own maps; earlier woof releases have the old ones.
  tests/test_height_line_interval.py.

Fixed (on by default):
- With `WOOF_HEX_AD_TAPE_ARENA_GIB` set (experimental, off by default), the arena stayed on the card after the reverse had
  ended, because the adjoint's tables of the mesh were kept as views of it. They are copied now. A 240 km `gfs_v17`
  gradient from 0.7.12 with the arena on equals the one with it off word for word. Code that keeps one engine and its
  arena over several steps could be given an earlier table in place of the one it asked for; the commands make a new
  engine for each step. tests/test_ad_offload_frees_card.py.
- `--check-precision f64` runs again. Since 0.7.6 every `gfs_v17` gradient asked for it stopped with a TypeError at the
  check's first binary64 forward. tests/test_ad_gfs_v17_coupled_cpu.py, tests/test_ad_gfs_v17_check_precision.py.
- The microphysics' reverse of the `gfs_v17` gradient runs on a 24 GB card of compute capability 8.9. The build for those
  cards went wrong where columns of one block took different branches, and stopped with "tape overflow" or an illegal
  memory access. All 40,962 columns of a 120 km step were reversed on that card; no whole gradient has been run on it.
  tests/test_ad_tempo_sweep_cpu.py.
- A start's options are all checked before its first download. A blended start (`init-source --source hrrr-gfs` and the
  other named blends) runs its two halves side by side, and the init stage made its own checks last: ordered with
  `convection_permitting` and no `--vertical-spec`, it had fetched 1.4 GB in its first 45 seconds and went on, to stop at
  "--vertical-spec is required to build the init". It now stops in 3 seconds with nothing fetched. The same holds for a
  mesh file that is not there, a `--geog` the suite does not read, an unknown suite, profile or scheme, a vertical spec
  that disagrees with the start, `--case-template` without its companions, a lead the inside source does not publish
  (or cannot decode with the hour after it), and a blend pointed at its own output. tests/test_start_options_before_fetch.py.
- A blend's inside half takes the run's single scheme choices (`--physics KEY=VALUE`), as its outside half does. Without
  them its init carried the suite's own species, so the inside source's region kept the outside source's values of the
  picked scheme's species. tests/test_start_options_before_fetch.py.
- A map step that makes no progress is stopped and its view named. A converter, import or render that uses no processor
  time and moves no bytes for 600 seconds is stopped, its view fails by name and the other views go on; a products pass
  whose own threads are held inside a library names the views left open, with the line each stands at, and ends with
  exit 6 instead of waiting without end. `WOOF_HEX_STEP_STALL_S` sets the limit, 0 turns it off
  ([the product door](docs/products-door.md)). tests/test_step_watch.py.
- The `gfs_v17` gradient's card price counts what the physics' reverse still holds beside the dynamics' reverse. At 120 km
  `sensitivity`, `param-grad` and `adjoint-test` ask 36,322 MiB with the tape on the card, where they asked 30,556, and
  22,981 MiB with host offload. A 32 GB card therefore takes host offload by itself; a 15-step window that took the tape
  there ran out of card memory 12 minutes in. `sensitivity` and `param-grad` take host offload on a larger card too. A 15-step
  window has run to its end that way on a 32 GB card, and its gradient passed its check (`hillclimb investigate`, below).
  tests/test_ad_gfs_v17_dynamics_room.py.
- The `gfs_v17` gradient at 120 km fits the card memory its price states. The physics' reverse kept two large tapes on the
  card together that it reads one after the other, and loaded TEMPO's 934 MiB of tables twice: with the card held to
  24,100 MiB the window ran out, though it was priced at 22,981. On a card under 60 GB each tape now goes once it is read.
  The same window runs there, the card reading 23,200 MiB at most, and all its numbers are those of the whole 32 GB card
  (3 steps, chunks of 2,048 and of 1,024 columns; a 32 GB card held to that size, not a 24 GB one). At 240 km the physics' reverse takes 8,156 MiB
  of the card's pool in place of 11,438, in chunks of 1,024 columns. tests/test_ad_gfs_v17_tapes_in_turn.py.
- The door no longer asks a 24 GB card for 25 GB of disk a step at 120 km. The step is reversed in parts on the card and
  writes none. tests/test_ad_gfs_v17_dynamics_room.py.
- `woof hex render` and `woof hex products` take `--quivers`, `--curved-quivers` and `--quiver-reference KT`, as `woof
  render` does: wind arrows scaled by speed, with a key, in place of barbs. Off unless asked for.
  tests/test_render_door_wind_arrows.py.
- `woof hex hillclimb edit` with an `aim` scores each place by the whole edit its member is given: temperature, vapour,
  the rebuilt column's density and the balanced wind. It counted the temperature alone. The wind of a `balanced` edit,
  the default, can outweigh it, so the aim could ask for the sign that does the opposite of its goal. GFS 16 December
  2026 12Z, gradient at 120 km, edits at 60 km, mean surface pressure within 300 km after 36 minutes: the edit the old
  aim promised 118 Pa of fall raised it by 69 Pa, and the edit of the new one, 91 Pa of fall predicted, lowered it by
  126 Pa. `aim.json` gives the parts of the prediction (`predicted_parts`). An aim whose window is too long for its gradient
  to carry the edit's fields is refused while the set is planned, with the steps that fit. tests/test_hillclimb_edit_aim.py.
- The same `aim`: a set run again into its folder, whose sensitivity job then stopped, placed
  the aimed edit by the earlier run's gradient. It now places none and says the job stopped. The job stopped there every
  time, because the folder still held the first run's start; that is cleared first. A gradient withheld by its own check
  is named as that, where the message was "wrote no gradient". tests/test_hillclimb_edit_aim.py.
- `woof hex hillclimb investigate`:
  - A question is planned when one like it has run from start to finish and its report answered it. Can be asked: what
    caused this (a low, rain); would another start have caught it (a low); a forecast (a low). Refused while planning,
    by name: would another start have caught the rain; what caused the temperature; what caused the wind; would
    another start have caught the wind; would another start have caught the temperature; any question about a high;
    any question about where the rain fell; any question about a box's mean surface pressure; was it the physics; how
    uncertain is it; is it a bias; what if; zoom in; a forecast's rain, 10 m wind or 2 m temperature. Each refusal
    gives the reason, and a command that works where there is one. 0.7.12 planned them all. [The
    guide](docs/hillclimb-investigate.md#what-can-be-asked) has the list, and `hillclimb investigate templates` prints
    it. tests/test_hillclimb_investigate.py.
  - "What caused the rain in the North Sea" is read as a question about rain. The word "north" made it one about where
    the rain fell, and "too low" or "high wind" made a question about temperature or wind one about a low or a high.
    tests/test_hillclimb_investigate.py.
  - A forecast whose last hour has not been analysed yet says that nothing has been compared. Its report listed that
    hour's analysis among its inputs. tests/test_hillclimb_investigate.py.
  - The follow-up of a question keeps the question's quantity. After a question about rain or wind it was about the
    low with the largest error. tests/test_hillclimb_investigate.py.
  - Every card takes the gradient of a "what caused this" question on the 120 km mesh. The plan offered the case's own mesh on
    cards of 48 GB and up: at 60 km that window needs about 330,000 MiB of host memory and more than 7 hours, and its start
    kept a background hour of the control run, which the driver refuses. A plan whose gradient needs more card or host
    memory than the machine has is refused before its first forecast, with the figure. A 3 h window at 120 km
    took 29 minutes on a 32 GB card in a shared machine, with 44,621 MiB of host memory
    ([the investigate guide](docs/hillclimb-investigate.md)).
  - The gradient's lease asks for the host memory of the route it runs: 52,311 MiB instead of 57,739 for a 120 km window of
    15 steps, so a card queue on a shared 128 GB machine no longer holds it back.
  - `--dry-run` changes nothing in the session. On an approved plan it wrote "failed", and the run was then refused; and it
    recorded 0 seconds for a gradient that never ran, which the session's next plan quoted.
  - Maps that are compared share one colour scale, taken from the area in view. Each had its own, so a small error map and a
    large one looked alike.
  - A start comparison also reports the pressure error over the area around a low, beside the two central pressures.
  - The gradient of a "what caused this" question starts from the run's own state at that hour. The start made from a
    forecast's frame set turbulence energy to 0.2 m2 s-2 at every level and took ozone, soil, snow and skin temperature
    from the forecast's first hour; 69 hours into one 120 km run the land's skin temperature was 7.8 K (root mean square)
    from the run's own. It now carries all of them. A frame without one of these fields keeps the old value, and the
    report names it. What no frame holds (the canopy's water and the water table among them) is listed in
    [the investigate guide](docs/hillclimb-investigate.md). tests/test_gfs_v17_run_surface.py.
  - The gradient places the edits when its check does not find it wrong and a 1 K edit, up and down, gets between 0.7 and 1.3
    of what it predicts; the report gives that share. The few columns where the model departs most from it get no edit. A gradient
    that is wrong, or whose share is outside that range, ends the question with a report: no edit, no member, no cause.
    It stopped with no report before.
  - A 3 h gradient now passes that check at 120 km: a 1 K edit got 0.90 of what it predicts, up and down, where it got under
    1 % (one case). Over 1 h, `sensitivity` takes a damped reverse by itself and holds the particle sizes the radiation
    reads, so the gradient leaves out what a change in them does. It then gives temperature only. Up to 1 h the
    reverse is as before.
  - A confirmed "what caused this" answer says in its first line what share of the run's error the 1 K edits moved. It names
    no cause of the error. On the first case asked, a low 10.9 hPa too deep, the share was 8 %.
  - A "what caused this" question about rain is judged by the rain in the edited forecasts. It was judged by their surface
    pressure, and its map and report called the gradient one of surface pressure. The plan and the report now say that the
    gradient is of water vapour and only chooses where the edits go, and over which hours the rain is counted.
    tests/test_hillclimb_investigate.py.
  - `investigate`, `sensitivity` and `param-grad` offer a gradient window where one was run: its mesh, its quantity and no
    more card memory than the card has. Anything else, 60 km among it, is refused before any card time, with the longest that
    was run. A "what caused this" question about rain has its 3 h window; one about temperature is refused while planning,
    because none passed. A plan whose 60 km forecast needs more than the card has (31,600 MiB) is refused while planning. A
    card over 32 GB takes the 32 GB card's route, `hillclimb grad` the finest mesh that was run. `WOOF_AD_STABILIZE` set by
    the user runs any window, and the receipt says beside the check's verdict that none like it was run. The table is in [the
    investigate guide](docs/hillclimb-investigate.md#where-the-gradient-is-taken). `WOOF_AD_STABILIZE=0` or `1` sets the
    reverse at any length. tests/test_ad_gfs_v17_door.py, tests/test_ad_gfs_v17_record_replay.py.
  - The check's double precision runs no longer stop when a column leaves the state its held switches were recorded in: that
    column takes its own switches, and the check says how many did. tests/test_ad_gfs_v17_sensitivity_fields.py.
  - The quoted time counts the gradient's check and gives the gradient, the check and the edits apart. 0.7.12 printed
    about 35 minutes for a 3 h window at 120 km and left the check out; on that release the check alone runs the window
    forward about 36 times, more than 5 hours at the 38 s a step measured on 2 steps. The question now takes the short
    check (`sensitivity --check one`; `--full-check` runs the full one), and the same window quotes about 25 minutes, 19
    for the gradient and 5 for the check on a 32 GB card: a rain question's own gradient took 1,473 s there. A session no longer
    counts a step's wait in a card queue as the step's own time in its next quote, and the report gives the wait apart.
  - `run QDIR --resume --redo maps` runs a finished question's steps again; it was refused as "done, not approved".
    tests/test_hillclimb_investigate.py.
- `--source earth2-graphcast-operational` and `earth2-graphcast-small` were listed as opt-in starts and refused on every
  woof, because their rows named the licence the weights had before. Google DeepMind now licenses them CC BY 4.0, and the
  rows say so; `--accept-licence 'CC BY 4.0'` takes them. tests/test_earth2_input.py.
- Maps and receipts carry the credit the start's licence asks for. Starts from ECMWF open data, ICON, GEM, ERA5 and the
  CC BY 4.0 weights other than WeatherNext 2 named no credit; `products` and `render` on a finished run dropped the one
  its forecast had drawn; and soundings, ensemble, sensitivity and edit-set maps had none. A line set in `WOOF_HEX_SOURCE_CREDIT`
  still replaces it. docs/init-sources.md lists the lines. tests/test_start_credit.py.
- A first run that compiles its kernels itself keeps the compiles inside a host-memory budget: half of what is free at the
  start, and for the `gfs_v17` derivative doors only what is free past the window's own price. One worker a core was
  planned at 1 GB each; on a 24-core machine 25 of them held 51 GB beside a 120 km window and the machine ran out. Each
  kernel now counts at its own size, the large ones take turns, and a compile process that dies loses no other
  kernel's work. `WOOF_KERNEL_PLAN_MEMORY_MIB` sets a lower limit. The kernel packs of the release avoid these compiles
  where they fit the card and the CUDA version. tests/test_compile_memory.py.
- The refusal for a missing `nvcc` (`WOOF_GFS_V17_ANALYTICAL_AD=1`) names only what works, the CUDA toolkit's `nvcc` on
  PATH. It also named `recast-woof[fast-adjoint]`, an extra no woof release has. tests/test_ad_gfs_v17_samf_nvcc.py.
- Every netCDF file the package opens beside other threads is opened under one lock, the two history writers'
  in-process fallbacks included. The netCDF library is not safe to call from two threads at once: 0.7.12 closed this for
  the maps, and a forecast whose writer process could not start still wrote its frames outside the lock.
  tests/test_netcdf_lock_threads.py.
- `woof hex sensitivity --suite gfs_v17` says how far the model follows the gradient at the size of an edit, and offers it
  by that. In a 24 minute window at 120 km, 69 hours into a GFS forecast, the model answers a 1 K change by about 0.90 of
  what 0.7.12's gradient predicts, and 0.7.12 and the releases before it call that a failed check. Nine tenths of that miss
  is the boundary layer in the first step, in 25 of 40,962 columns; in each of them the scheme run alone has the derivative
  the gradient gives, and it answers in proportion only below 0.1 to 0.00001 K. The check now reports two things. The first
  is the share of the prediction a 1 K change gets: 0.93 in the same window from the forecast's own state (below), and 0.99
  with 18 columns left out. The second is whether the derivative is right, read in double precision at 1e-5 K and below
  with the radiation's random cloud sub-columns and the microphysics' switches held as the derivative holds them. In that
  window it is: along one direction over every field the model gives 0.9999 of the prediction at 1e-5 and at 1e-6 K. That
  direction judges temperature, density and horizontal momentum; vapour and vertical momentum are too small a part of it.
  A gradient that is wrong there is refused. One those sizes cannot judge is offered where changes of 1 K and 0.3 K, up and
  down, get between 0.7 and 1.3 of the prediction (HOLDS AT THE SIZE OF AN EDIT); the line says what could not be judged,
  and the file and the map keep their names. `--proof` is unchanged ([how to read it](docs/gfs-v17-sensitivity.md)).
  tests/test_ad_gfs_v17_sensitivity_fields.py.
- Each field of `woof hex sensitivity --suite gfs_v17` carries its own verdict. One field that could not be judged withheld
  them all: in the guide's own example (120 km, 2 steps) the temperature gradient agreed with the model to 1 %, and its map
  was saved as `NOT-JUDGEABLE` because of the vapour, the density and the momentum. A field that passed now keeps its name, one
  that was not judged goes to `sensitivity.UNCHECKED.nc`, marked there, and the last line names both. A field found wrong
  still refuses them all. tests/test_ad_gfs_v17_sensitivity_fields.py.
- `woof hex param-grad --suite gfs_v17` judges a multiplier that 1 +/- 0.3, 0.1 and 0.03 cannot judge again at 1 +/- 1e-6 and
  1e-7, in double precision with the microphysics' switches held, and reads the offered ones together the same way. At 240 km
  over 2 steps temperature's multiplier, the largest by nine times, read 0.998, 1.038 and 1.021 of the prediction and was
  withheld, so a question about the physics would have changed the zonal wind's. Its derivative is right: 0.99996. It is
  now offered (RIGHT DERIVATIVE, THE FORWARD BENDS) with what a change of 0.1 and 0.3 gets beside it. One of which the model
  gives less than 0.7 or more than 1.3 of the prediction there is not offered, however exact: in one 120 km run of 2 steps turbulence
  energy's multiplier was exact at 1 +/- 1e-6, and the model gave -5 % to 11 % of it at 0.1 and 0.3. Where the small
  sizes cannot judge one either, it is offered if the model gives 0.7 to 1.3 of the prediction at 1 +/- 0.3 and 0.1, up and
  down (HOLDS AT THE SIZE OF AN EDIT): its derivative has then not been checked exactly, and the output says so. One
  found wrong is refused, and `--proof`, `--branch-judge` and `--check-precision f64` are unchanged.
  tests/test_ad_gfs_v17_door_taylor.py, tests/test_hillclimb_investigate.py.
- `woof hex sensitivity --suite gfs_v17` reads each secondary field (vapour, density, the two momenta) at sizes its own
  change can be seen at. The steps were capped at a three-hundredth of the field's root mean square, where a change in
  vertical momentum or vapour stays under the rounding of a 60 km forecast, so the field was withheld however good its
  gradient. They now go up to a tenth of it where the first sizes resolve nothing; the 1% bar and the two sizes it must
  hold over are unchanged. tests/test_ad_gfs_v17_sensitivity_fields.py.
- The kernel pack builder (`tools/build_kernel_packs.py`) waits only for the compiles it started. Another child of the same
  process that ended first stopped the build with a `KeyError`. tests/test_hex_aot.py.

## 0.7.12

Requires gpuwm 3.0.14 or later in the 3.x series. Runs on the published gpuwm 3.0.14, 3.0.15, 3.0.16 and 3.0.17.
P3 with a convection scheme and the ensemble percentile maps need gpuwm 3.0.16, and ICON starts on the RUC land
surface need 3.0.15 (manual section 9.7). `--ad-preset 6h` needs a woof with the six-hour preset; none published
has it.

Results that change:
- A plain `woof hex mesh-plan --global-mesh --run` from a source with a `gfs_v17` start (`gfs`, `ifs`, `gefs`, `era5`,
  `icon` and the other sources whose `woof hex global` run takes `gfs_v17`) runs GFS v17 (`gfs_v17`), by the same rule
  and with the same words as `woof hex global`. Through 0.7.11 it ran `convection_permitting` with
  `hrrr-like-aerosol`. Its first line names the suite, why, and the words that run the earlier default
  (`--physics-suite convection_permitting --forecast-arg=--physics-profile=hrrr-like-aerosol`); a plan that does not
  fit the card says the same in its refusal. A 60 km globe with a 30 km CONUS box, which 0.7.11 ran on one 32 GB card
  with that default, is asked 34,020.7 MiB under `gfs_v17` and is refused on that card with those words. A named
  `--physics-suite` wins. Regional and blended starts, local time stepping and a plan with no `--source` keep the
  earlier default and say why.
  tests/test_mesh_plan_door_defaults.py, tests/test_global_vr_mesh_plan.py.
- A `forecast --restart-from --da-analysis` restart on the WOOF-ArWen route, in correct mode (the default), inserts the
  analysis only in the columns and edges where it differs from the background the checkpoint names, and keeps the
  checkpoint's own state everywhere else, as the MPAS suite route already did. It recoupled every column, so an
  analysis equal to its background did not continue its own forecast: on a 60 km `gfs_v17` globe (GFS 16 Dec 2026
  12Z, restart at 12 h, one 96 GB card) the MSLP of such a restart differed from the uninterrupted run by up to
  4.0 hPa six hours later. The same restart's MSLP and 2 m temperature now equal the uninterrupted run's at 18 and
  24 h. A checkpoint names the background the run wrote at its instant, with that file's SHA-256. In
  `--physics-mode exact` every column is still recoupled, as MPAS-A does. The insertion rule is the MPAS suite
  route's own (tests/test_mpas_suite_limited_area.py).
- `gfs_v17`'s gravity-wave drag takes its vertical coordinate from the vertical grid, not from the start's mean over
  every column, so a change to one column of a start (an edited start, a finite-difference check's perturbation) no
  longer moves the drag of every column, and the derivative windows take the same coordinate. A plain `gfs_v17` forecast
  changes at round-off level: at 120 km (x1.40962, GFS 16 Dec 2026 12Z, 6 h) theta moved by 0.083 K rms, against 0.070 K
  between a run and its one-ulp twin, and surface pressure by 8.0 Pa against 8.2 Pa. What remains in an edit's far field
  is float32 round-off that physics thresholds amplify: on that case a one-ulp theta change in one cell and a 1 K edit
  give the same far field (beyond 10,000 km the median column-maximum theta difference is 0.015 K for both), so edit
  differences are read against a one-ulp twin. tests/test_gfs_v17_drag_coordinate.py.

Fixed (on by default):
- Tropical-cyclone views: a storm's track ends where the storm is lost. A track's reach grew 60 km for every hour
  without a centre and the track never closed, so a different low found up to 42 hours later and more than 2,000 km
  away joined it, and the map had one straight line across the gap (a 72 h global variable-mesh order: TC-1 lost its
  centre at f023 and took a low 2,234 km away at f065). A track now ends after 6 hours with no centre, or three frame
  intervals where frames are further apart; a storm moving at real speeds, or a weak centre missed for a frame or two,
  keeps one track. `tropical-cyclones.json` names the rule (`track_gap_hours`, `track_missed_frames`, `link_km`,
  `link_km_per_hour`). tests/test_tc_track_gap.py.
- A global row run on a producer suite (`woof hex global --physics-suite hrrrv5`, or `rrfs_*`) built the four-level
  Noah start and stopped at the forecast door. The global door now names the producer suite and its geography to the
  init, and that start has its own folder beside the default one. tests/test_global_door_producer_init.py.
- `rrfs_v2_tempo_candidate` is priced from its own runs: by the forecast door on one card, by `mesh-plan`, and for
  each rank of a run split over several cards. It was priced from the footprint row alone, whose per-column slope came
  from lighter physics: a 610,089-cell 48 km to 3 km globe on two 32 GB cards was asked 28,107.9 MiB a rank plus a
  3,203.2 MiB margin, so an idle card would have admitted it, and one 305,412-column member (the size of such a rank)
  ran out of a whole 32 GB card at its second step. On one 32 GB card (gpuwm 3.0.16, 1 h) the 79,052-, 157,560- and
  230,005-column members held 16,806, 22,086 and 28,196 MiB and had been asked 10,011 to 18,429 MiB. Two 32 GB cards
  are now refused for that globe and four are admitted (25,770 MiB a card asked); eight ask 18,566 MiB a card, where
  the ranks held 17.2 to 17.7 GB. Every other suite keeps its price.
  tests/test_rrfs_v2_tempo_candidate_price.py.
- A run over several cards that the driver's memory floor refuses after the door admitted it now says that the card's
  free memory fell in between, names that card, and gives the one per-card sum both gates use. It reported the
  whole-run single-card price as the driver's floor and called the two gates a defect (a 610,089-cell mesh on two
  32 GB cards, after another process took about 360 MiB of the first card).
  tests/test_driver_floor_refusal_words.py.
- A physics release download that arrives short, when the connection closes before all its bytes, is fetched again,
  as a gateway time-out already was. Before, the short file failed its checksum and stopped the forecast (a 3 km
  regional run among many concurrent downloads, 17 Dec 2026). tests/test_fetch_transient_retry.py.
- `woof hex regional --members` draws every member's maps hour by hour while the forecast runs, as the global
  ensemble door and the one-member regional door already do. Before, no member had a map until the forecast's last
  output time. Three REFS members from 17 Dec 2026 06Z (a 220 km region at 3 km, `hrrrv5`, 6 h, one 32 GB card) made
  their first map 34 s after the forecast stage started and all 7 hours of each member while the forecast ran; the
  products pass that follows kept those hours and made the rest, the soundings and the whole-run maps, in 7.2 to
  7.5 s a member. When the products stage follows in the same invocation (the default), each member's forecast group
  starts a first look per member, also with `--prepare-ahead` and for a member tried again alone. Its receipt
  `RUN/members/<key>/live-frames.json` is written before the first frame and recorded as `members[].live_frames` in
  `RUN/ensemble.json`. A run with `--no-products` or `--stage forecast` draws nothing live, as before.
  tests/test_regional_ensemble.py.
- A storm-following case with static zones (experimental, opt-in since 0.7.7) gets through its first move. The
  move's operator took a cell as copied only when the two members declared its area to within 1e-14 of the cell, and
  the first member, rebuilt from the generated start's centres, declares the same polygons a few ulps of the unit
  sphere apart (up to 3.3e-9 of a 3 km cell), so the changed zone was nearly the whole globe and its overlap stopped
  at "overlap area marginals failed to converge": the GFS 9 Dec 2026 00Z Labrador low with a Nova Scotia 3 km zone
  stopped at 0 h. A copied cell is now the same generator with the same neighbours and declared areas within 32 ulps,
  carried at the donor's area, so every donor column closes and a copied value moves by at most that rounding; only
  the band the move changed is overlapped (24,775 of the member's 123,727 cells on that move). With this and the
  three fixes below, that case runs its 6 h on one 32 GB card: moves at 0, 0.5, 2 and 3.5 h land 22 to 31 km from the
  fix that decided each, and every member carries the zone's 12,507 cells over, none regenerated. Moving runs without
  static zones, and the zone carry of the WOOF-ArWen route, are unchanged. tests/test_moving_static_zones.py.
- A storm-following run no longer dies at random with a segmentation fault in HDF5 at a move. The resident process
  prepared the next member's files on one thread while the forecast wrote its tracker frame and, as a segment closed,
  the run's vertical-grid file on another, and netCDF-C and HDF5 are not thread-safe (a 6 h Labrador low run lost one
  segment to it and was retried). Every netCDF call the process makes beside the preparation now holds one process
  lock, for the call only; the preparation's own computing does not hold it. Three runs of a storm-following case to
  1 h, each preparing its 0.5 h move inside the running forecast, ended 0 with no failed segment, and the 3 h `hrrrv5`
  3 km speed case writes the same 26 files. tests/test_moving_resident.py, tests/test_netcdf_lock_threads.py.
- Stages that run side by side in one process no longer use netCDF files at the same moment: the two halves of a blended
  start, the two intermediates of a split start, the orographic statistics beside an init, and the pair check of a zoom
  ensemble's starts beside the next member's start. netCDF-C and HDF5 are not thread-safe, so two of them at once could
  crash the process or leave it running without end. These were found by reading every thread the package starts and by
  recording every file the processor tests open; none was seen to fail in a run. They now hold the same process lock as
  the moving runs. The evidence is a test and a record. Eight threads reading frames at once failed 10 of 10 times
  without the lock and passed 10 of 10 with it. Of the 22 netCDF opens in the products step of a 120 km global run, an
  unreleased version of this code made 6 without the lock; this release makes none. Repeats of that step show nothing
  either way: the unreleased version also finished 3 of 3. tests/test_netcdf_lock_threads.py.
- A storm-following run whose target is already off the start region's safe interior at 0 h starts on the member
  centred on it, at 0 h, from that member's own analysis. The move was decided at 0 h but made at the first check,
  30 minutes later, with the storm outside the interior meanwhile (a Labrador low 111 km from the region's centre, and
  the run reported "incomplete"). tests/test_moving_run_lifecycle.py.
- A moving case with static zones titles its maps right: the core that follows the target is "Moving core" and each
  static zone carries its own name. The products door read the order of a mesh's fine regions only from a
  `resolution-spec.json`, which moving members do not have, so the largest region came first and a Nova Scotia zone
  was drawn as "Moving core". The door now reads the spec named for the grid (`NAME.spec.json`) and puts a moving
  case's core first. tests/test_fine_regions.py.
- `mesh-plan --global-mesh` prices `gfs_v17` in the state the run will hold, as the forecast and global doors price
  it: binary32, the default since 0.7.6; binary64 under `--numerics strict` (on the plan or in `--forecast-arg`),
  `GPUWM_WRF_EXACT=1`, `WOOF_HEX_GFS_V17_FAST_DEFAULT=0`, `GPUWM_FWD_SPEED=0` or `WOOF_GFS_V17_FP32_POOL=0`. It priced
  the binary64 state, so the 60 km globe the global door runs on one 32 GB card (163,842 cells) read "does not fit"
  at 47,558.8 MiB, where the door asks 31,600 MiB and a 1 h run on 0.7.10 held 27,286 MiB; the plan now asks the
  door's 31,600 MiB. A 60 km globe with a 30 km CONUS box (184,939 cells) was asked 52,289.9 MiB a card ("fits 3
  cards") and is now asked 34,020.7 MiB: one 48 GB or 96 GB card, or two 32 GB cards. A `state` line, and
  `physics_state` in the JSON, name the key and why. The plan also names host memory (`host_memory` in the JSON, a
  `host memory` line): the largest host peak that runs of the same physics held, what those runs covered (the whole
  `--generate --run` command, or the forecast stage alone), and whether that peak was read at the plan's size or
  scaled by cells (derived). A physics with no run on record gets no figure.
  tests/test_mesh_plan_gfs_v17_state_and_host.py.
- The `gfs_v17` card price has no step at a shape that completed. A mesh a few columns larger than a completed shape
  asked the whole curve plus the margin, and an out-of-memory floor that later completed runs contradict still priced
  the curve; now it asks a few columns' rise more, and between two shapes that completed the ask runs straight. A 60 km
  globe with a 1 x 1 degree 30 km box (164,098 cells, GFS 18 Dec 2026 00Z, 1 h) was asked 35,161.5 MiB, over the
  31,642.6 MiB an idle 32 GB card reads; the plan and the forecast door now ask 31,629.4 MiB, and the run completed on
  such a card holding 27,406 MiB, with 262 maps. Every shape that completed keeps its ask, and only the `gfs_v17` keys
  move. Two binary32 ranks on one card at 55 levels ask more from 500,000 columns, by up to 1,161.1 MiB at 1,000,000.
  tests/test_gfs_v17_price_cliff.py, tests/test_gfs_v17_admission.py.
- `mesh-plan --global-mesh --run` and `global` give their card back to a card queue when the forecast ends, before
  they wait for the live maps of the last hours; they gave it back at the command's end. On a 60 km globe with a
  30 km CONUS box on one 32 GB card the card had sat idle for 3 min 51 s after the forecast; now it goes back within
  2 s of the forecast's end, and the next job in that queue started on it 52 s later. A queue that offers a phase file
  (`CARD_QUEUE_PHASE`, or the site prefix's `PHASE`) is told too: the lease drops to what its tree still holds.
  tests/test_mesh_plan_door_defaults.py.
- A process started without the card (the first look's draws and the live export, the products after a door gives
  its card back, the forecast door's detached products, a moving run's products redraw) draws its rasters and its
  soundings on the CPU (`GPUWM_SOUNDINGS_RENDERER=cpu`), so no draw holds a context on the card beside or after the
  forecast. The first look's draws inherited the card, which showed 508 to 2,154 MiB after the forecast while only
  the first look and the products ran, none of it in the forecast's admission; and the sounding renderer draws through
  Vulkan, which an empty `CUDA_VISIBLE_DEVICES` does not hide, so a 508 MiB context showed on a card already given
  back while the products rendered soundings. Drawn alternately in one lease, the 174 maps of one 12 h frame took 33.9
  and 44.5 s on the CPU against 35.3 and 45.8 s with the card visible. tests/test_mesh_plan_door_defaults.py.
- Several windows exported into one `--out` keep a receipt and a column store each. The first keeps
  `export-receipt.json` and `columns/`; every other view's are `export-receipt.VIEW.json` and `columns.VIEW/`. Before,
  the second window's receipt replaced the first's, and its column store kept the first window's soundings. A window
  given no `--view` whose default folder another window holds is filed as `VIEW-w2`; before, it replaced that window's
  frames. A frame another window listed as ready is not replaced without `--overwrite`.
  tests/test_export_two_windows.py.
- `gfs_v17` derivative doors (`tangent`, `adjoint-test`, `sensitivity`, `param-grad`): the reverse gives back the
  pinned host memory of its tape when it ends, and the host memory price counts that pinned memory. The reverse keeps
  the part of its tape past its card share in pinned host memory, which stayed held through the built-in check's
  comparison forwards, and the price counted anonymous memory only: a 60 km `param-grad` of 2 steps on a 96 GB card
  with a 62 GB host was priced at 42,880 MiB, admitted, and ended by the kernel in its reverse at 60,722 MiB. With the
  release, a 1-step 60 km reverse dropped its shared memory from 25.6 to 2.4 GB when it ended. The price is refitted to
  runs at 240, 120 and 60 km read as the kernel counts them (anonymous plus shared): it reads 71,317 MiB for that
  2-step window, so such a host is refused before anything runs, in one sentence naming the parts, and 62,042 MiB at
  1 step. The available host memory is read under the process's cgroup limits, so a container or a card-queue lease
  is judged by its limit. tests/test_ad_gfs_v17_pinned_tape.py, tests/test_ad_gfs_v17_host_price.py.
- A variable-resolution globe whose fine region reaches past the converter's 90 degree horizon (its refined region,
  every cell within twice the finest spacing, from its centre) draws its refined-core maps on a lat-lon grid over the
  region's fine cells at their own spacing, where `rw_mpas_convert --window mesh` refused it. A 120 km globe with a
  60 km box 50 S-50 N, 160 W-4 W reached 102.76 degrees: its products exited 1 and `mesh-plan --global-mesh --generate
  --run` returned 2 after a finished forecast. Run again on one 32 GB card, the same command ends 0 with 172 maps, 100
  of them on the core's lat-lon frame. The same window serves `export --window mesh`. Such a core has no
  refined-context view, and the products manifest names it in `views_not_drawn` with why.
  tests/test_wide_region_views.py.
- A view the converter refuses by name (its own `rw_mpas_convert:` reason, exit 1) no longer fails a products run whose
  other views were drawn: the run ends 0, the manifest's `refused_views` names the view and the reason, a line
  `PRODUCTS refused view=NAME: REASON` says it, and the `mesh-plan --global-mesh --run` receipt carries it as
  `products_refused_views`. A converter crash or signal still fails the run. tests/test_wide_region_views.py.
- `mesh-plan --global-mesh` (and `--global-mesh --shape`) no longer prints "building it as a limited area (a global
  variable-resolution mesh is the other choice)" for a zone reaching 60 to 90 degrees from its centre: it builds a
  global mesh, and the line said otherwise, three times. A limited area keeps the line, once. tests/test_zone_words.py.
- A zone of a global mesh reaching 90 degrees or more from its centre was refused with "use woof hex mesh-plan
  --global-mesh", which the run already was. A `lat_lon_box` zone that wide is now priced and built as boxes side by
  side, each within 85 degrees of its own centre: one fine region. Built whole, the generator made a 150 x 240 degree
  box as its complement (60 km over 95 % of the cells outside it), because it takes the side of an outline holding its
  corners' centre; in pieces the same box is 60 km over 99.9 % of its cells, and its 1 h `gfs_v17` run on one 32 GB
  card ended 0. Any other shape that wide is refused with why and what works (zones that each stay within 90 degrees
  of their own centre, or a `lat_lon_box`). tests/test_zone_words.py.
- A fine region whose fine cells span 270 degrees of longitude or more, or reach past 75 degrees of latitude, has no
  refined-core view: the global view (at the mesh's own spacing) and the default regions (North America, Europe) draw
  it, as on a uniform globe, and the products manifest names it in `views_not_drawn` with why; `export --window mesh`
  takes the whole sphere at the mesh's spacing. That 150 x 240 degree box in a 120 km globe was drawn as a whole-globe
  picture with a blank lens where its 71 degree gap fell. A narrower wide region keeps its lat-lon frame, with its
  margin stopped at 75 degrees of latitude, where a lat-lon picture starts to stretch toward the pole.
  tests/test_zone_words.py.
- A first `woof hex global` run no longer stops when NCAR's server cannot be reached: each global mesh row names a
  second source, the same pinned archive on the WOOF-ArWen geography mirror, which the mesh stage asks when NCAR does not
  serve the pinned bytes; a part one source left is resumed from the next, and the fetch receipt names the source that
  served. On a fresh machine with NCAR's server unreachable the 60 km mesh stage finished from the mirror in 51 s,
  where 0.7.11 stopped at "Connection refused". tests/test_global_door.py.
- The preparation cache keeps a filesystem reserve of 10 % of the disk, at least 10 GiB and now at most 100 GiB. On a
  7.3 TB data disk the reserve was more than the disk had free, so no entry was stored and every run prepared its
  inputs again. A store that would take a disk below the reserve is still refused. tests/test_prep_cache.py.
- One row file named twice in `WOOF_HEX_MESH_ROWS` is read once. The `gfs_v17` start of the sensitivity door put
  the plan's row file in front of the same file its caller named, and the bind refused "two runtime row files". Two
  different files that register one name are still refused. tests/test_forecast_door_analysis.py.
- gpuwm 3.0.17 is an engine this release was tested with: `woof hex doctor` names it so, and its row in the
  published-engine table records the same eight files moved from the 3.0.14 pin as 3.0.16, its tag agreeing with its
  three wheels. The release's engine measurement now reads a tag's file again when one on-demand fetch fails, and
  stops after three failed reads, where it recorded the file absent at the tag. tests/test_engine_support.py,
  tests/test_engine_pin.py, tests/test_measure_tag_blobs.py.
- A forecast stops within seconds of a SIGTERM: at once before its steps start, and while it steps at the next step
  boundary, after that step's frame, with its files closed and `forecast-stopped.json` (signal, status 143, where,
  seconds to stop) written. A moving run that starts over at 0 h waited out the controller's 60 s grace and was
  killed (62 s); it now stops in 3.07 s. The door no longer waits for its store follower after a stop: a 3 h `hrrrv5`
  3 km run sent SIGTERM 15 s in took 38.64 s and kept an F000 whose hpbl, hfx and lh were all zero; it now stops in
  9.44 s with an F000 equal to the plain run's. A second SIGTERM stops at once. A run with no signal writes the same
  files. tests/test_forecast_sigterm_stop.py.
- `woof hex doctor` fails when it cannot read the CuPy compiler identity the kernel packs are keyed by, and reads it
  on CuPy 14.3, which no longer has the key earlier CuPy releases gave (`woof.hex.cuda_backend.cupy_compat`). The
  `gpu-cu12` and `gpu-cu13` extras accept CuPy 14.3: the 3 h `hrrrv5` 3 km speed case on CuPy 14.3.0 wrote the same
  26 files (4,043 variables) as on 14.2.0, in 386 s cold and 234 s warm. gpuwm 3.0.17 still asks for CuPy below
  14.3, so with it the pair installs 14.2, and no prebuilt kernel pack exists for 14.3 yet. tests/test_cupy_identity.py.
- `gfs_v17`'s card price carries the drag coordinate's step-1 copy on gpuwm 3.0.14 to 3.0.17: one interface field of
  the whole mesh in the state's width (35.0 MiB at 60 km and 560.0 MiB at 15 km in binary32; 70.0 and 1,120.0 MiB in
  binary64), once for each rank process on a card. The ADMISSION lines, the `mesh-plan` memory lines and a refusal
  name it. The 60 km binary32 run still asks 31,600 MiB on a 32 GB card; the 120 km binary32 run asks 13,120.8 MiB,
  from 13,112.0. Nothing is added with a woof that reads the coordinate without the copy.
  tests/test_gfs_v17_step_one_copy_price.py.
- `gfs_v17` derivative doors (`param-grad`, `sensitivity`, `adjoint-test`): before each step's dynamics reverse the
  window gives back what the physics' reverse left on the card until the room the door's card price gives the
  dynamics is free. A `param-grad` window of 2 steps at 120 km, priced 30,556 MiB on a 32 GB card, ran out of card
  memory in its first step's dynamics reverse; it now completes its reverse there (card peak 30,720 MiB). The card and
  host prices are unchanged. tests/test_ad_gfs_v17_dynamics_room.py.
- A long run's products no longer run the host out of memory. On a 72 h zoom globe (a 3 km core on 48 km, 297,474 cells,
  11 views, a 124.8 GiB host) the windowed catalogs' memory doubled hour by hour from about F045 until the host ran out
  and thousands of maps were lost. Both causes are fixed. The bundled renderer's incremental frame records each carried
  every earlier frame of their lane; a record now names its own frame, as `frame-source-NNNNN.json` (engine patch 0057),
  and the 2-5 km updraft-helicity run maximum is carried from one draw of the store to the next, as the 10 m wind's is
  (engine patch 0058). And the products started any step alone however large: every memory-heavy products step (each
  view's converter, catalog and render, in the live draws and the products pass alike) now goes through one host-memory
  budget shared by every woof hex process on the host. Steps side by side keep the host under 70 % of its memory and
  one step alone may take it to 90 %, each planned from the peaks this run's steps of the same kind held; a step the
  host cannot give room is refused by name, listed in the products manifest's `budget_refused`, and the pass draws every
  other map and ends 0. `WOOF_HEX_HOST_BUDGET=0` runs the products pass outside the budget. Replayed hour by hour
  through the budget with the fixed renderer, that run's global and core views held their windowed catalogs at 0.12 to
  0.71 GiB to F072 and refused nothing. Maps are unchanged where they were drawn. tests/test_host_budget.py.
- Live maps no longer take the memory a running forecast needs. On a 96 -> 3 km zoom globe with a 600 km core (256,130
  cells, `hrrrv5` with Grell-Freitas) on one 96 GB card with a 62 GB host, the kernel killed the forecast at hour 4
  together with the live renderer, whose global-view import held 23.5 GB. The budget had admitted that import alone up
  to 90 % of the host beside the forecast, planned it at a 12 GiB default until one had run (such a zoom's global
  view is drawn on an 1800 x 901 grid at 55 levels: 20 to 23.5 GB an import), drawn the f000 first look outside the
  budget, and kept no room for the forecast. Now the first look reads the forecast's resident memory every 5 s, and
  every step of every live draw, the f000 first look's included, keeps room for the forecast to grow (10 % over the
  most it has held, 1 GiB at the least) and runs only under the 70 % line while the forecast runs. An import not yet
  seen is priced from its frame's grid (270 bytes a grid point). An import that does not fit runs on 4 or 2
  threads instead of 8, with the same pictures and 23 to 28 % less memory; one that fits on no thread count is
  deferred with one line naming why, the live draw's other views stand, and the products pass draws that view's frames
  after the forecast (the products manifest's `budget_deferred`). A live step still running when the host goes over 95 %
  beside the forecast is stopped and deferred the same way, and a live draw is the kernel's first choice if the host
  still runs out of memory. The budget reads a memory cgroup's limit where the run has one. Maps are unchanged; some are
  drawn after the forecast instead of beside it. tests/test_live_draw_beside_forecast.py, tests/test_products_door.py.
- A regional forecast split over several cards no longer stops at its first boundary read on free-threaded Python (3.14t)
  with "BufferError: cannot close exported pointers exist". The thread tasks that gather a rank's rows still held the
  mapped file's array when the map was closed; the reading thread now holds the only reference and drops it first. A 1 km
  nest and the 180 m nest inside it (803,132 cells, 2 model hours) ran on two cards with the fix. A forecast on one card
  does not use this read. tests/test_classic_read_rows_close.py.
- A `gfs_v17` moving region (off by default, `WOOF_HEX_GFS_V17_MOVING=1`) runs through its moves. Three stops are fixed:
  the first move was refused where the start's sea ice and the GFS start disagreed ("carried ice volume has no carried
  ice area"); a new cell with no overlapping old cell of its surface type took its surface from a column of another type;
  and a land cell beside an ice sheet took a land-ice column's soil. The last two ended in non-finite densities minutes
  after the move. With the fixes a 15 km region in a 60 km globe (GFS 3 Dec 2026 00Z) ran 3 h with 5 moves and no
  non-finite value. Moves with other physics suites compute as before. tests/test_moving_seaice.py,
  tests/test_gfs_v17_lts_moving.py.

Changed (same output, less waiting):
- The resident wind reconstruction checks the sealed mesh geometry once per cell instead of once per level and cell
  (`WOOF_HEX_WINDS_CELL_CHECK`). With a 3 km region's inputs (129,042 cells) on a 96 GB card a call took 1.10 ms
  against 4.85 ms, with the same 7.6 million values in each output, and a whole 3 h `hrrrv5` forecast wrote equal
  history and diagnostic files with it on and off (26 files, 4,043 variables). tests/test_winds_cell_v841.py.
- A warm restart reads its checkpoint carrier in parallel 64 MiB blocks, and the whole file is still verified before
  anything is unpickled (`WOOF_HEX_CARRIER_PARALLEL_READ`); checkpoints seal arrays of 64 KiB and more after the
  pickle stream, each on a page boundary, and a restart takes them as views of the verified buffer instead of a second
  copy (`WOOF_HEX_CARRIER_OUT_OF_BAND`). A 4.57 GB carrier was read in 6.6 to 7.9 s against 44 to 56 s front to back
  on a shared host. Carriers written before load as before. tests/test_warm_start_reads.py.
- A DA-cycling restart decodes its analysis fields in one bridge run (`WOOF_HEX_CONTRACT_BATCH_READS`), starts that
  decode beside the load of the restart carrier (`WOOF_HEX_DA_ANALYSIS_PREFETCH`), and hashes the analysis on its own
  thread. tests/test_contract_batch_reads.py.
- Each of these is on by default, and `=0` turns it off; forecasts run with each on and off wrote the same files.
- The kernel packs a fresh install downloads are rebuilt for this release (`kernel-packs-v0.7.12`): each of the six
  compiler families adds 8 images, the wind cell check's module (`WOOF_HEX_WINDS_CELL_CHECK`) in its two option sets
  on 4 architectures; every other image is the 0.7.10 packs' own. With the 0.7.10 packs that module
  would compile on first use. docs/kernel-packs.md.

Added (experimental, off by default):
- `python -m woof.hex.torch_bridge.training.station_seed` writes the station loss derivatives that
  `native_column_gradient --seed` reads, from an ordinary forecast, its start, a column checkpoint and matched reports
  (the column-correction fit's `--seed` file, which no command wrote before). docs/differentiable/TRAINING.md,
  tests/test_station_seed_reader.py.
- Experimental, opt-in PyTorch weather interface. Map pressure-level tensors to and from Hex, drive a regional
  window with differentiable boundaries, use a coupled GFS window, and save or reopen a hillclimb recipe and its
  checked parameters. Train a stepwise network on the evolving regional columns. For partitioned forecasts the
  learned correction reads each rank's own cells. See docs/differentiable/WEATHER.md
  and tests/test_torch_weather.py.
- The experimental radar loss compares simulated and observed radial velocity, including folded observations.
- `woof hex mesh-rotate --grid G [--static S] --center-lat LAT --center-lon LON --out DIR` moves a one-cap variable
  global mesh's fine area to a new centre, builds its static there from the geography (a static is never rotated),
  checks the pair, and writes `mesh-rotate-receipt.json` with the spacing at the new centre. The cap's centre comes
  from the generator spec beside the grid, else from the cells; a mesh with more than one fine area is refused by name.
  A 610,089-cell 48 km to 3 km mesh moved to 28.4N 80.6W, its static rebuilt, in 33.6 s, with 3,012 m spacing at
  the new centre (median 3,043 m within 100 km); a mesh with a 3 km core and a second 3 km zone was refused in 0.9 s.
  tests/test_mesh_rotate.py.
- `woof hex hillclimb`: a frozen `gfs_v17` 60 km benchmark and the tools to test a changed configuration against the
  default, for people and agents. A plain run with hillclimb unused is unchanged, and no default comes from it. Two
  recipes were submitted to the 15 locked cases and neither scored above the default. The composite (higher is better,
  five-day forecasts, a development build of this release) was -0.130698 for the default, -0.130832 with the cloud
  water and cloud ice tendencies scaled by 1.05 and 1.020416, and -0.132324 with that change and a trained column
  correction. Its words:
  - options (`options`, `schema`): the catalogue of every engine option, generated from the engine's own tables (every
    door's flags, the MPAS-A dynamics options, the `GPUWM_*` words, the `gfs_v17` suite row and its 13 tendency
    multipliers, the WOOF-ArWen namelist contract), with type, range, default, cost, gradient and whether a recipe may set
    it: 114 of 3,675 may, 18 of them with a gradient. An option no rule names is listed as unreviewed and not allowed.
    tests/test_hillclimb_options.py.
  - recipe (`validate`, `hash`): a recipe (`gpuwm-hex-hillclimb-recipe/1`) names options and a start; it is checked
    against the catalogue, every refusal named, and identified by a canonical hash. tests/test_hillclimb_options.py.
  - bench (`bench`, `verify`): 30 frozen cycles from December 2024 to November 2025 (20 for development, 10 locked for
    the final test, and a 10-day block of 12-hourly cycles for start modes); truth packs from open data with every
    input hashed (GFS analyses, ERA5, the WeatherBench 2 climatology, withheld GDAS radiosonde, aircraft and surface
    observations with NCAR ds351.0 aircraft dumps under CC BY 4.0, GPCP daily rain); scorer v1, a composite of z500
    anomaly correlation at days 3 and 5, MSLP and 850 hPa temperature RMSE, radiosonde, aircraft and surface RMSE and
    daily rain ETS, scored against frozen NOAA GFS forecasts; receipts with tree and output digests; and `verify`,
    which runs a receipt again and compares its bytes on the same card class, or its scores within a tolerance across
    classes; the tolerance comes from receipts of one recipe on two card classes (`bench tolerance`, with a
    leave-one-out check), and across classes the composite decides, a single term beyond its own limit being a
    warning. Starts (cold from any init source, cold with a WOOF-RDA analysis correction, warm-cycled, warm-recentred)
    are built once per case, and a start whose inputs include one valid after the case's start is refused.
    tests/test_hillclimb_bench.py, tests/test_hillclimb_bench_starts.py, tests/test_hillclimb_bench_correction.py.
  - edit (`edit --spec EDITS.json --out RUN`): balanced state edits run beside an unedited control from one base (a
    global row or a `mesh-plan` variable mesh, a source, a cycle, a suite, a length), each through the forecast door
    with the base's own arguments, with difference maps against the control and a receipt. Edits: a thermal or moisture
    change in a region and pressure layer, with mass rebuilt by the start's own hydrostatic relation and a balanced
    wind; a vortex put in or its axisymmetric part taken out; a feature shifted; an open-water sea-surface temperature
    patch; physics constants. Each member's first hour is set beside the control's surface-pressure tendency and its
    hydrostatic balance beside the start's, and a member that jolts is named. On a 60 km `gfs_v17` globe (24 h, one
    96 GB card) a warm layer, a vortex, and a trough shifted 300 km as a layer and as a column each added 0.03 to
    0.48 hPa an hour to the first hour's mean surface-pressure tendency. An aim places an edit where the sensitivity
    door's gradient is largest; its window is 2 to 4 steps, since the reverse grows with its steps. A set of two or
    more members runs one more forecast, the noise twin: the control's start with theta one float32 ulp higher in one
    cell near the edits. Its difference from the control is what round-off alone grows into, so the maps and the
    receipt give each member's difference beside the twin's envelope and mark the cells within noise
    (docs/hillclimb-edit.md, "The noise twin"); `--no-noise` turns it off. Each forecast of a set has its own scratch
    tree, so a set split over cards (`--devices 0,0`) runs. tests/test_hillclimb_edit.py,
    tests/test_hillclimb_edit_noise.py.
  - climb (`propose`, `run`, `score`, `grad`, `status`): from the default recipe, a step along the gradient of the 13
    multipliers (`param-grad --suite gfs_v17` on the case's start, or `grad --from` a gradient made on another card), a
    line search along it, then single moves, on development cases only; each run through the card queue
    `WOOF_HEX_POOL_RUN` names (without one, on the visible card), scored by a paired case bootstrap, inside a card-hour
    budget and a stop rule. tests/test_hillclimb_climb.py.
  - comparing and scheduling trials on the development cases (`compare`, `maps`, `trials`, `moves`, `screen`, `batch`):
    the weighted terms and field changes behind a score difference; paired maps from the reduced runs, without a
    card; a library of per-case statistics with a paired interval on the pooled score; recipes combined, bracketed and
    tested for interaction; how well short leads or fewer cases rank recipes against the five-day score; and matched
    cases run in waves over several cards (a preview unless `--execute`). docs/manual/hillclimb.md,
    docs/hillclimb-agents.md, tests/test_hillclimb_compare.py, tests/test_hillclimb_trials.py,
    tests/test_hillclimb_screen.py, tests/test_hillclimb_batch.py, tests/test_hillclimb_moves.py.
  - learned corrections (`train`, `register`, `fast`): a small column network with bounded temperature, vapour and wind
    rates, trained through the 60 km `gfs_v17` adjoint or on stored 120 km trajectories inside a set number of minutes,
    and run in a forecast by a recipe's `ml.*` options. Weights are registered by content hash with a manifest of their
    training cases, and weights trained on a locked case are refused. No weights ship. A short fit is aimed at the
    drift of its own windows, not at a five-day score: the one correction submitted, fitted on one 360 s step of one
    case, scored below the same physics without it on the 20 development cases and on the locked ones. Needs the torch
    extra.
    tests/test_hillclimb_ml.py, tests/test_hillclimb_fast.py.
  - tools (`tools`, `mcp`): the agent tools as a manifest and as a stdio JSON-RPC server (MCP `tools/list` and
    `tools/call`); docs/hillclimb-agents.md is the agents' guide. tests/test_hillclimb_options.py.
  - investigate (`investigate plan | approve | run | report | propose | templates | schema | session`, and
    `woof hex ask "QUESTION"`): a question about a forecast is matched by a playbook, without a language model, to the
    experiment that answers it (the `gfs_v17` adjoint over the 3 h before the lead with targeted, opposite-signed and
    decoy edits; a start comparison; a physics multiplier trial; a spread set; the bench's cases scored for a bias; a
    what-if edit; a zoom globe; a forecast). The plan shows exact commands, a quote from rates read on the card class,
    the result that would confirm or reject the idea, and every input with its valid time; a forecast input after the
    case's start is refused. It runs supervised (plan, approve, run) or inside a hard budget, and writes an evidence
    report: the result against the stated test, a confidence with caveats, maps, numbers and every command. Asked
    whether an IFS start would have caught a low that a 60 km `gfs_v17` run from GFS 15 Dec 2026 00Z made 10.9 hPa
    too deep at day 3, it answered no on that one case: from the IFS start the low was 9.5 hPa too deep, and the two
    starts differed by 1.3 hPa. A start from an hour inside a run converts the surface categories of columns whose
    sea ice formed or melted since the run's start, by the engine's own sea-ice rule.
    `examples/investigate/quickstart.sh` installs, fetches and asks a first question.
    tests/test_hillclimb_investigate.py.
- `WOOF_HEX_TENDENCY_MULTIPLIERS=theta=0.98,qv=1.01` scales, in a forward run, the phase-one physics tendencies that
  `param-grad --suite gfs_v17` differentiates; the forecast receipt records it when set. Unset, nothing is added.
  docs/gfs-v17-sensitivity.md, tests/test_hillclimb_options.py.
- `WOOF_HEX_START_SEA_PATCH` adds a per-cell sea-surface temperature change on open water to a `gfs_v17` start's
  ocean temperatures. The `gfs_v17` start takes its sea from the GFS surface analysis, so a change written into the
  init alone never reached the run. tests/test_hillclimb_edit.py.
- `WOOF_HEX_BALANCE_REGIONS` makes `--balance-series` also sample named cell sets; unset, the sampler is as before.
  tests/test_hillclimb_edit.py.
- `forecast --background-hours H[,H...]` writes the background file at the named hours only (WOOF-ArWen route, one
  card; the MPAS suite route refuses it by name). A background is 1.1 GB at 60 km and a restart needs one: a 72 h
  60 km `gfs_v17` forecast on one 32 GB card that wrote one at every frame took 1,488 s of door time, against 399 s
  for a plain run of the same length and 622.5 s for one that wrote it, and a checkpoint, at hour 69 only. The
  background is written with a history frame, so an hour that is not a history time is refused by name.
  docs/cli-options.md, tests/test_background_hours.py.

Known limit:
- Where no prebuilt kernel pack matches the installed NVRTC, or the pack cannot be downloaded, a first run compiles the
  shipped kernels in up to one worker process per core. The host-memory price of a `gfs_v17` derivative window does not
  count those workers. On one 24-core machine, 25 of them held 51 GB beside a 120 km window's own 25 GB, and the host ran
  out of memory. `WOOF_KERNEL_PLAN_WORKERS=N` limits the workers.

## 0.7.11

Requires gpuwm 3.0.14 or later in the 3.x series. Runs on the published gpuwm 3.0.14, 3.0.15 and 3.0.16.
The code is 0.7.10's; only the GPU extras change.

Fixed (on by default):
- The `gpu-cu12` and `gpu-cu13` extras hold CuPy below 14.3. CuPy 14.3.0 (17 Dec 2026) removed
  `cupy.cuda.compiler._get_cupy_cache_key`, which the kernel prewarm and the prebuilt kernel packs' identity read,
  so a fresh `pip install "recast-woof[gpu-cu12]==0.7.10"` took 14.3.0 and its first forecast stopped on an
  AttributeError. With the bound pip takes CuPy 14.2, also beside gpuwm 3.0.16's open bound. The `ad` and `rocm`
  extras already pinned 14.2.0.

## 0.7.10

Requires gpuwm 3.0.14 or later in the 3.x series. Runs on the published gpuwm 3.0.14, 3.0.15 and 3.0.16.
P3 with a convection scheme and the ensemble percentile maps need gpuwm 3.0.16, and ICON starts on the RUC land
surface need 3.0.15 (manual section 9.7). `--ad-preset 6h` needs a woof with the six-hour preset; none published
has it.

Results that change:
- P3 and ISHMAEL on a regional mesh finer than 4 km (a 3 km region, its graded rim included) run no convection scheme
  by default, as HRRR and RRFS do at 3 km; Grell-Freitas there made false bands of echo and a weak stratiform shield.
  `--convection gf` still runs it. Thompson, hex's default suite, global meshes and zoom globes are unchanged. The
  run's log names the 4,000 m rule that turned the scheme off. tests/test_p3_convection_off.py,
  tests/test_bind_convection_line.py.

Fixed (on by default):
- `--pbl-cadence SECONDS` on the MPAS suite route is refused by name. That route takes its PBL interval from the physics
  namelist (`config_pbl_interval`) and never read the flag, so a run with it went on as if it had not been given and no
  receipt named it. `auto` is still accepted. tests/test_pbl_cadence_suite_route.py.
- `adjoint-test --suite gfs_v17` under `WOOF_AD_STABILIZE=1` gives its own verdict. It printed `FAIL`, exit 3, for
  what the stabilisation is: its gradient is the derivative of the held and damped model, and at 240 km over one step
  the forward's change read a steady 0.954 to 0.968 of it at all 9 sizes. The line did not say the stabilisation was
  on. It now begins with the policy, and the Taylor check runs the exact tangent of the same window along the same
  direction and judges the forward's ratio in the band that the exact slope over the stabilised slope sets, with the
  usual bar of 0.01 (240 km, 1 step: factor 0.964, band 0.954 to 0.973). Inside it, steady, the verdict is `STABILISED
  AGREES`, exit 0; outside it, still `FAIL`. The dot, squares, species and zero checks are unchanged, and nothing
  changes without the variable. tests/test_ad_gfs_v17_stabilised_verdict.py.
- A forecast's receipt records the `WOOF_HEX_*` speed switches set for it (`speed_switches`), `WOOF_HEX_FAST_WAVE5`
  among them, as docs/fast-mode.md says. Nothing wrote the key before, so a run of record with such a switch left no
  trace of it. A run with none set writes the receipt it wrote before. tests/test_forecast_receipt_speed_switches.py.
- A `gfs_v17` start fetches GFS's soil-colour tiles again when a request is reset, dropped or timed out, as its ozone
  ranges and fix files already were. Before, one dropped request among the six stopped the start: a two-rank 120 km
  run from GFS 16 Dec 2026 12Z stopped at "Remote end closed connection without response". The start's other
  downloads (the donor files a non-GFS source builds from) are tried again the same way. A missing file (HTTP 404)
  still stops at once. tests/test_gfs_v17_soil_color_retry.py.
- A physics table fetched on its own (MPAS's OZONE_PLEV.TBL among them) is fetched again when the request is reset,
  cut short or answered 408, 425, 429 or 5xx, as the larger table sets already were. Before, one reset stopped the
  forecast at "could not fetch ... Connection reset by peer" (a 3 km regional run, 17 Dec 2026). A 404 still stops at
  once with the same advice. tests/test_fetch_transient_retry.py.

Changed (same output, less waiting):
- A regional forecast waits less on the card, with the same output. The specified-zone overwrite keeps its two driving
  buffers from step to step instead of allocating and zero-filling two whole-mesh edge fields at every recover
  (WOOF_HEX_SPECZONE_REUSE), and the boundary tendency adjust and reset read the driving state into kept buffers the
  same way, 38 cell and 18 edge fills a step fewer (WOOF_HEX_BOUNDARY_DRIVING_REUSE). A run alone on its card batches
  its long-wave and short-wave radiation columns by its free memory, as a single run's policy does, not 1,024 at a
  time; members that share a card keep the 1,024 cap (WOOF_HEX_RADIATION_WIDE). MYNN-EDMF counts the card pool's idle
  blocks when it chooses its whole-batch arena, so it no longer falls back to the 512 MiB workspace on a card whose
  free memory sits in that pool (WOOF_HEX_MYNNEDMF_IDLE_POOL). Each is on by default; `=0` turns it off. A 3 h hrrrv5
  forecast of a 3 km region (129,042 cells, fast numerics), run from the installed wheel on one 32 GB card twice with
  all four on and twice with all four off, wrote the same history and diagnostic files in all four runs (26 files,
  4,043 variables), the same as 0.7.9's; its time stepping took 205 and 192 s on against 206 and 200 s off, which
  does not separate from the spread between repeats.
  tests/test_forecast_host_waits.py, tests/test_boundary_driving_reuse.py, tests/test_mynn_arena_idle_pool.py.
- The kernel packs a fresh install downloads are rebuilt for this release (`kernel-packs-v0.7.10`): kernel sources moved
  with the card-wait changes above, so each of the six compiler families carries 16 new images (4 kernel modules on 4
  architectures) and drops the 8 that no source compiles any more; every other image is the 0.7.8 packs' own, byte for
  byte. With the 0.7.8 packs those 4 modules would compile on first use. docs/kernel-packs.md.
- A warm restart checks its sealed moving carrier in 64 MiB blocks on up to 8 threads before it unpickles it, instead
  of waiting on one whole-file hash on one thread (WOOF_HEX_CARRIER_BLOCK_DIGESTS, on by default; `=0` turns it off).
  A checkpoint now also records each block's sha256 beside the whole file's; carriers written before read as before.
  With a 4.57 GB carrier on a 96 GB-card host the load took 4.39 s against 5.17 s, and a 3 h run from it wrote the
  same history and diagnostic files either way. tests/test_carrier_block_digests.py.
- The host's block-parallel copies and writes hand their blocks to a pool of threads kept for the life of the process,
  one per width, instead of starting and joining up to 32 threads on every call (WOOF_HEX_HOST_POOL, on by default;
  `=0` turns it off). Every block still finishes before the call returns, and the first failure in block order is
  raised. On a 96 GB-card host a 3 h hrrrv5 run of a 3 km region (129,042 cells) wrote the same files with it on and
  off, cold and from a restart, and reached its first dynamics step 0.6 to 0.8 s sooner.
  tests/test_host_kept_pool.py.

Added (experimental, off by default):
- `--ad-preset 6h` on `tangent`, `adjoint-test`, `sensitivity` and `param-grad` (`--suite gfs_v17`) runs the
  derivative under woof's six-hour stabilisation preset: the moist, land-surface and orographic-drag holds with
  stronger damping (docs/gfs-v17-sensitivity.md). It needs a woof with that preset (`WOOF_AD_STAB_PRESET`); on one
  without it, gpuwm 3.0.14 to 3.0.16 among them, the word is refused by name before any card. The door writes the
  preset before its strict restart, records it and the policy in `receipt.json`, and refuses an environment that sets
  another preset or `WOOF_AD_STABILIZE=0`. On 9 Dec 2026 a two-step run with a woof build that has the preset
  (60 km, one 96 GB card) kept the forward, both tangent steps and the second reverse step finite; no run over 6 h
  has been made.
  tests/test_ad_gfs_v17_preset_door.py.
- The compiled reverse's card tape can store its snapshots compressed: `HEX_AD_TAPE_COMPRESSION=int8_block` (about a
  third of the bytes of binary32) or `fp16_scaled` (about half). The gradient is that of the rounded saved inputs,
  not the exact one; the FCT limiters, non-float buffers, halo exchanges and host-offload snapshots stay exact. Unset,
  the tape is the same bytes as before. One dry-dynamics step at 120 km (40,962 cells, 55 levels, one 32 GB card,
  gpuwm 3.0.16) held a 6.32 GB tape unset, 1.93 GB with `int8_block` and 3.39 GB with `fp16_scaled`; the gradient's
  relative L2 difference from the unset one was at most 7.1e-5 and 4.6e-6 per prognostic field, and unset it was the
  same bytes as 0.7.9's. docs/differentiable/COMPILED-REVERSE.md, tests/test_ad_compressed_steptape.py.
- `WOOF_HEX_FAST_WAVE5=1`: the Wave-5 dynamics and transport kernels for a global `gfs_v17` run in fast mode, which a
  plain `gfs_v17` run takes by default. Values move at binary32 rounding. A region, another suite, strict numerics or a
  run with fast mode turned off refuses it; unset, every kernel and launch is the same. On a 120 km globe (GFS 8 Dec
  2026 12Z, 12 h, gpuwm 3.0.16, one 32 GB card) a run with it differed from one without by 0.18 K RMS in 2 m
  temperature and 10 Pa RMS in surface pressure, and `=0` wrote the same files as unset, byte for byte. Its time per
  forecast hour (0.61 and 0.64 s, against 0.65 and 0.67 s without) did not separate from the spread between repeats.
  tests/test_fast_wave5.py.
- `WOOF_HEX_HISTORY_WRITER_NICE=N` (1 to 19, Linux) runs the two history writers at a lower CPU priority. The files
  are the same; its effect on speed is not measured. tests/test_history_writer_priority.py.
- `WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE=1` puts a `gfs_v17` start's water table where each land cell's 1-2 m soil
  layer is in balance with it, instead of the cold start's 2.5 m (aquifer 4900 mm) on every land cell, from which GFS
  v17's groundwater wets or drains that layer in the first hours. On a 120 km globe (GFS 8 Dec 2026 12Z, gpuwm 3.0.16)
  the layer's land mean then gained 0.004 in 6 h against 0.052, and the South American afternoon ran 0.06 to 0.19 K
  warmer at the stations, up to 9.2 K in single Amazon cells. Unset, the start is the same as before.
  tests/test_gfs_v17_water_table.py.

## 0.7.9

Requires gpuwm 3.0.14 or later in the 3.x series. Runs on the published gpuwm 3.0.14, 3.0.15 and 3.0.16.
P3 with a convection scheme and the ensemble percentile maps need gpuwm 3.0.16, and ICON starts on the RUC land
surface need 3.0.15 (manual section 9.7).

Fixed (on by default):
- A coupled ocean with its own sea ice on `gfs_v17` (`--ocean-mode coupled --coupled-ocean-sea-ice mevp`, experimental)
  runs. With 0.7.8 and gpuwm 3.0.15 and 3.0.16 it stopped at its first step with "RestartManifestError: PhysicsDriver
  attribute 'gfs_diagnostics' is not classified in the restart manifest": the coupled ice for the gfs-sfcf `icec` and
  `icetk` rows was handed over on woof's driver, whose restart manifest refuses an attribute it does not know. It is
  now kept on hex's own side, and the rows read the same ice. `tempo_edmf` was not affected.
  tests/test_ocean_coupled_gfs_v17_driver_untouched.py.
- With that coupled sea ice, a frame's history `xice` and gfs-sfcf `icec` show one ice cover, the ice after that
  step's coupling. `xice` held the ice the step's physics ran on, one coupling earlier: at 01Z of a 120 km globe the
  two differed in 1,902 cells by up to 0.003. Only the history `xice` changes; with gpuwm 3.0.16 every other field of
  the forecast is byte-identical. tests/test_ocean_coupled_gfs_v17_driver_untouched.py.
- The `gfs_v17` derivative doors were priced under what they hold at 240 km: `param-grad` was admitted on a card with
  between 20,512 and about 22,200 MiB free and ran out of memory in its reverse, and the tangent stage of
  `adjoint-test` held 21,878 MiB, over the 20,512 `tangent` was priced at. The price left out the Noah-MP land
  surface's adjoint, which only a reverse holds (its tape, 1,024 MiB a sweep of 1,024 columns, and its arrays, from
  woof's own shapes), and the derivative kernels' larger thread stacks, which CUDA keeps for every thread the card
  can hold (4,528 bytes more a thread in a reverse, 6,656 with a tangent: 1,128 and 1,658 MiB on a 32 GB card; the
  door reads the card's own count). Both are now in the price (240 km on that card: `sensitivity` and `param-grad`
  22,796 MiB, `tangent` 22,253, `adjoint-test` 23,353, all were 20,512). Each further seed lane of `adjoint-test` is
  now priced at what it holds, its own gradients (416 MiB a lane at 240 km with the margin, was 4,850), so more seeds
  run at once where they fit: on a 32 GB card at 240 km, all 3. tests/test_ad_gfs_v17_paramgrad_price.py.

Changed (same output, less waiting):
- A region from a packaged source (RRFS, a REFS member) starts its forecast sooner. Its download runs beside the mesh,
  the init starts once the start's lead is composed, and the other leads and their boundary hours are written while the
  init and the forecast run, on any suite (hrrrv5's boundaries come from its own producer, one hour at a time). A REFS
  member region (3 km, 30,120 cells, 6 h, hrrrv5, default numerics, gpuwm 3.0.16) reached its first step 57 s after the
  door started on a 16 GB card (49 s with its mesh from the cache), where 0.7.8 took 131 s. Every history file, the init
  and every boundary file hold the same values and attributes as before; only the `file_id` each writer draws at random
  per file differs, as it does between two runs of 0.7.8. `--boundary-stream off` keeps the old order.
  tests/test_lead_stream.py.
- A region's mesh is reused when the same plan was built before on the host: `mesh-plan --generate`'s files are kept
  in a cache keyed on the plan (its words, woof hex's code, the mesh and static engines, the vertical declaration and the
  geography's file list), and every file is checked against its sha256 before a run reads it. The cache is `mesh/`
  under the cache root (docs/caches.md), about 0.5 GB for a 3 km region of 30,000 cells; WOOF_HEX_MESH_CACHE names
  another folder, and `off` generates every time. tests/test_mesh_cache.py.
- A regional forecast waits less on the host, with the same output. Each boundary file's receipt is checked once, ahead
  of the forecast, and again only if the file changes (WOOF_HEX_LBC_VERIFY_AHEAD); HAILCAST's kernels are read ahead
  and its hail model runs beside the forecast on a second stream (WOOF_HEX_HAILCAST_PACK_AHEAD,
  WOOF_HEX_HAILCAST_SIDE_STREAM); the physics pools' fields are laid out on the card, not the host
  (WOOF_HEX_POOL_UPLOAD_ON_CARD); and the time ledger is written by a background thread (WOOF_HEX_LEDGER_BACKGROUND).
  Each is on by default; `=0` turns it off. A 3 h hrrrv5 forecast of a 3 km region (129,042 cells, fast numerics) on one
  32 GB card took 230 and 226 s, against 246 and 247 s with all five off (two pairs from the installed wheel, woof
  3.0.16); construction and the first step took 19 and 16 s, against 30 and 28 s. The four runs wrote identical history
  and diagnostic files, variable by variable (26 files, 4,043 variables). tests/test_forecast_host_waits.py.
- gpuwm 3.0.16 has its own engine row: the eight files that moved from the 3.0.14 pin are recorded, and its radiation
  helpers are a measured set, so a forecast on it no longer prints that they are not. It runs the same path as
  before.

## 0.7.8

Requires gpuwm 3.0.14 or later in the 3.x series. Runs on the published gpuwm 3.0.14 and 3.0.15; its tests and a forecast
ran on a gpuwm 3.0.16 release candidate. P3 with a convection scheme and the ensemble percentile maps need gpuwm 3.0.16,
and ICON starts on the RUC land surface need 3.0.15 (manual section 9.7).

Fixed (on by default):
- An ensemble's members complete their start as a single forecast does, on `global`, `regional` and zoom globes. With
  `tempo_edmf` every member was refused ("init carries a partial model species row"); woof hex 0.7.7 does the same.
  With `arwen_thompson_column`, or aerosol-aware Thompson picked by `--physics`, members from a GFS start ran without
  aerosols, so such ensembles change: a member now starts with the climatological aerosols its single forecast has. No
  other field of a start moves. tests/test_gfs_v17_roster_start.py.
- `global-cycle` took `--waves`, `--wind-farms`, `--vertical-spec`, `--chemistry-config`, `--lagged`, `--stochastic`,
  `--sppt`, `--skeb`, `--memory-margin`, the map labels and other flags it shares with `global`, 22 in all, and ignored
  them: cycles run with them before this release ran without them, and nothing said so. Each cycle's run now gets them.
  `--work-dir`, `--lead-hours`, `--from-last-hour` and `--staged` cannot hold for every cycle and are refused by name.
  tests/test_global_percentiles.py.
- `global` without `--members` refuses `--stochastic-seed`, which it ignored, and says in one line that
  `--members-per-card`, `--cards-per-member`, `--init-jobs` and `--prepare-ahead` act only with `--members`.
- A coupled ocean with its own sea ice (`--ocean-mode coupled --coupled-ocean-sea-ice mevp`, experimental) runs. It
  stopped at its first step with KeyError 'coupled_ice_temp'. tests/test_coupled_ice_temp.py.
- `physics-resources fetch` repairs an installed physics release that lost a file. It refused with "is absent or
  differs from pinned sha256", though `doctor` names it as the remedy. tests/test_physics_resources_fetch.py.
- A run on a cold kernel cache could hang (14 and 56 min seen), holding a module's lock while waiting for its prewarm's
  copy, which needed it. It now lends the lock meanwhile; dead or stopped holders are taken over.
- A region from ICON west of Greenwich (over the Americas) runs. Since 0.7.7 it stopped at its first boundary hour with
  "gdt101_remap plan refused icon". tests/test_icon_window_longitudes.py.
- P3 with a convection scheme no longer fills the map with false 25 to 30 dBZ echo. The convection scheme gives ice mass
  without a particle number, and P3 held that ice at its largest size. The fix is in gpuwm 3.0.16; with an older woof a
  P3 run with convection on is refused by name before any download. With gpuwm 3.0.16 a P3 start also keeps the
  analysis's snow and graupel as P3's ice.
- A region can be cut from a regional run on ArWen physics (`regional --parent-*`), whatever its suite. It stopped with
  "u=None is refused", because those runs' history files lacked the wind on cell edges. They now hold it (`normal_u`, as
  global runs' do) and grow by about 41 %: 14.5 MB a frame on a region of 27,769 cells. No other field changes.
  Runs made before 0.7.8 have to be run again to be cut. tests/test_regional_from_parent.py.
- A P3 region can be cut from a P3 parent run, whose frames hold no separate snow or graupel; it stopped with "qs=None is
  refused". It takes the parent's rime at its start and along its boundaries, where its graupel and hail arrived as
  unrimed snow. Under a parent of another scheme, the parent's snow and graupel become P3's ice.
  tests/test_handover_numbers.py.
- A scheme the run's MPAS physics suite does not have is refused before any download, with the suite that runs it. P3 on
  a region's default suite downloaded and prepared everything, then stopped. tests/test_scheme_routes.py.
- A default run with a WSM6-family scheme no longer stops on a snow ratio a rounding step above 1 (one stopped at
  4,590 s on 1.00000048). Strict numerics keeps the tight bound.
- `config_dynamics_split_steps` takes any positive count on every suite. The MPAS suites refused any but 1 and 3.
- A radiation interval the timestep does not divide runs at the nearest whole number of steps, as WRF does, and says so
  in one line. It was refused, MPAS-A's own 720 s step with 1800 s radiation included; that pair runs every 3 steps.
- Step receipts name the physics schemes and the gravity-wave drag the run selected. They listed an older set.
- `gfs_v17` under `--numerics strict` is priced with its double-precision radiation. At 120 km and 127 levels it was
  admitted on a 32 GB card and then ran out of memory. The prices now add the measured strict increment.
  tests/test_strict_radiation_pricing.py.
- `gfs_v17` at 120 km and 127 levels is admitted on an idle 32 GB card; it was refused "short by 0.0 MiB".
- The 60 km `gfs_v17` globe runs on one 32 GB card that nothing else uses; 0.7.5 to 0.7.7 refused it there. Two 24 h runs
  held 28,262 and 28,306 MiB, one from the start that had run out of memory on 0.7.5. The door asks 31,600 MiB free.
  tests/test_gfs_v17_admission.py.
- RRFS v2 (`rrfs_v2_dev`) zoom globes are priced from that suite's own runs, the same at the forecast door and in
  `mesh-plan`, with `--plan-only` too, which ignored a named suite. A 400 km core asks 28,855 MiB and a 650 km core
  45,105 MiB; they were admitted at 13,984 and 21,958 MiB and held 21,164 and 35,933 MiB.
  tests/test_zoom_rrfs_v2_dev_price.py.
- Ensemble doors price each member as the forecast door prices it alone. On the 60 km globe a 96 GB card now takes 2
  `gfs_v17` members, where 4 were planned and one alone held 37,713 MiB.
- A prepared file set staged twice under the same key in the prep store is read again. Every reader refused it, and the
  400 km zoom template was built again before each start. tests/test_source_objects_and_stage_digests.py.
- The header of a single map keeps every word whole: title, details and source line. The canvas grows by a row where it
  must; the map keeps its size. In multi-panel maps, comparison sheets and postage stamp pages every panel stands at one
  height.
- Pressure-level maps and the 0 C isotherm map of a regional, country or moving run leave the area outside the region
  blank, as the surface maps do. Since 0.6.2 it was filled with tan and labelled "850 hPa is below ground", or with grey
  and "no 0 C level above the ground". Inside the region, ground higher than the level is still tan.
- A wide region on a fixed canvas has no empty band above its header, and its colour bar is as tall as the map.
- The 10 m wind and each precipitation window have one colour scale on every map and run: wind to 60 kt, 1 h
  precipitation to 3 in, 3 h to 6 in, 6 h to 8 in, longer windows to 15 in. Ensemble rain maps show the light amounts
  they had merged into one colour.
- Whole-globe ensemble maps fill their canvas.
- Ensemble maps write their valid time in words ("5 members | Valid Mon 14 Dec 00Z").
- The refusal of an ICON start on a RUC suite with woof older than 3.0.15 reads as plain sentences.
- `param-grad --reverse compiled` runs from a start that holds no cloud ice; it stopped with KeyError 'qi'.
- `param-grad --suite gfs_v17` no longer offers a physics multiplier whose check agrees at the coarse step sizes and
  disagrees at the finest. tests/test_ad_gfs_v17_door_taylor.py.
- `adjoint-test --suite gfs_v17` reads a start-species pair against the tangent's own rounding, as it reads the random
  pair; `--proof` keeps the strict bar. tests/test_ad_gfs_v17_species_transpose.py.
- The compiled adjoint on several ranks or a limited area keeps the gradient on edges that lie only in a rank's halo.
  Checked by a one-card test; no gradient over several cards was run.
- Under `WOOF_AD_STABILIZE=1`, `adjoint-test` compares the same operator on both sides, and the window's price covers
  the memory the stabilisation adds; a 60 km window ran out of memory on a 96 GB card.
- `mesh-plan --global-mesh` quotes `gfs_v17` and `tempo_edmf` minutes from runs of those suites themselves. A 60 km
  `gfs_v17` globe for 24 h on one 96 GB card was quoted 430 s from another suite's rate; it is now quoted 132 s from a
  run at 3.28 s a forecast hour, and the plan says that a first run adds about 6 minutes of kernel compile. Where these
  suites were not timed, the plan names the suite whose rate it uses. tests/test_card_fit_runtime_rows.py.
- Step receipts of an WOOF-route run name the radiation column chunk the run used. The width was only printed where
  no record kept it. `WOOF_HEX_RRTMGP_CHUNK` widens the chunk by default on cards of 64 GiB and up, as it has since
  0.7.0; the 0.7.0 notes listed it as opt-in. tests/test_radiation_chunk_v841.py.
- A `gfs_v17` run with a `--radiation-seconds` other than 3600 says that its radiation still runs every hour and the
  interval only bounds the time step. The docs said the option changed the radiation.
  tests/test_gfs_v17_radiation_default.py.

Changed (same output, less waiting):
- The kernel packs a fresh install downloads are rebuilt for this release (`kernel-packs-v0.7.8`): the 0.7.6 packs'
  images and 84 more per compiler, for kernels added since. A default first run still compiles some modules: on a
  24 GB card with NVRTC 12.9, 10 to 54 a door, 0 to 3 fewer than with the 0.7.6 packs.
- The static of a new mesh is built on every core. It is byte-identical to 0.7.7's (sha256 compared). A 284,354-cell
  zoom globe takes 8 to 14 s, where it took 35 to 45 s, and the 60 km globe 6 to 8 s, where it took 30 to 33 s.
- A start from ICON fetches its 121 files 12 at a time, one connection each: 11 to 14 s from ICON 12 Dec 2026 12Z, where
  0.7.7 took 40 to 124 s on the same host in alternating runs. When the server is quick both take about 10 s. If the
  server asks for fewer requests, the count is halved. WOOF_HEX_SOURCE_OBJECTS_AT_ONCE sets another count.

Added (experimental, off by default):
- Ensemble percentile maps: `--ensemble-percentiles` on `regional --members`, `global --members`,
  `mesh-plan --global-mesh --members` and `products --ensemble` draws the 10th, 25th, 50th, 75th and 90th percentiles
  across the members of 1, 3 and 6 h and total precipitation, 10 m wind and 10 m gust, with gust mean, spread, extremes
  and chance maps. On `global --members` it also draws the other ensemble maps, which that command leaves to
  `products --ensemble` without it. `--ensemble-percentiles-only` draws the percentile maps alone. Needs gpuwm 3.0.16 and
  at least five members; without either the other maps are drawn and the receipt says why.
  tests/test_ensemble_products.py, tests/test_global_percentiles.py.
- `products --ensemble RUN --ensemble-frames export` reads the member frames a `global --members` run exported instead
  of converting each member's history again; `export-only` never converts. The maps are the same.
  tests/test_ensemble_frames_export.py.
- A tendency table (`WOOF_HEX_EXTERNAL_TENDENCY`) runs on a forecast split over several ranks, and its wind corrections
  reach the edges on both sides of the split. Two ranks sharing one card give the one-rank answer in every word; two
  separate cards were not run. `examples/seam-wind` in the repository fits a wind correction across a split. A run
  without a table is unchanged. tests/test_ad_external_tendency.py.
- `python -m woof.hex.torch_bridge.training.native_column_gradient` no longer refuses by name, as 0.7.4 to 0.7.7 did:
  with `WOOF_HEX_EXTERNAL_STATION_BINDING=1` the recording receipt names the station fields it needs. A fit still
  cannot be completed from this package: no command writes its station seed file (`--seed`).
  docs/differentiable/TRAINING.md.

## 0.7.7

Requires gpuwm 3.0.14 or later in the 3.x series.

Fixed (on by default):
- rrfs_v2_dev on a zoom globe from a 4-soil-level start was refused at the forecast's mesh check since 0.7.1
  ("n_soil_levels=4, column physics requires 9"), after the whole globe was prepared. A door's own mesh row now
  binds with the suite's soil width (RUC's nine; the start is converted for it), in memory only: no rows file is
  rewritten. A preflight and a resident member roster bind the same way, and roster members whose start's soil is
  not the suite's are converted as a one-member run's is. A start made on another vertical grid than the mesh's
  is refused by name. Shipped rows are unchanged. tests/test_forecast_door_zoom_soil.py.
  An ICON, ICON-EU or ICON-D2 start on rrfs_v2_dev also needs gpuwm 3.0.15, whose rw_mpas_init carries the RUC
  soil-start fix; with gpuwm 3.0.14 that start is refused at the soil start.
- `woof hex mesh-plan --global-mesh --card l40s` (and every other card with no measured row: a100, a100-80gb,
  a100-40gb, h200, mi300x) stopped at once with KeyError since 0.7.3: `--card` offered these cards, but the
  global-mesh and zoom-globe pricing read only the measured card table. They are now priced from their published
  CUDA properties and labelled derived, as the region door already did. Measured cards price as before.
  tests/test_every_offered_card_prices.py.
- A start from ICON, ICON-EU or ICON-D2 on a suite with the RUC land surface (rrfs_v2_dev, hrrrv5) with woof older
  than 3.0.15 is refused before any preparation, in one line that names the fix (gpuwm 3.0.15 or later, a GFS or IFS
  start, or a suite without RUC). It used to be prepared in full and then stop in woof's rw_mpas_init with "RUC
  requires finite samples on increasing source depths". The source rows declare it (ruc_soil_needs_gpuwm).
  tests/test_icon_ruc_refusal.py.
- A `regional` region from a table source (ICON-EU, ICON-D2, a GFS or IFS region on a suite with no producer of
  its own) starts its forecast once its first two boundary times are written and streams the rest, like the
  `country` door; `lbc --stream --stream-interval-hours 3` streams a series 3 h apart (IFS, ICON past f078).
  `regional --boundary-stream off` keeps the old order. tests/test_regional_boundary_stream.py.
- A streamed `regional` run that is run again in the same work dir (a provider 503 on a boundary time) fetches again:
  each attempt clears the earlier attempt's stream files before its decode starts, and reuses the times that
  attempt finished (receipt and sha256). A failed time refuses with init-source's own last line. The boundary
  window is sized from the plan's coverage reach and checked on every path; a cull it cannot serve decodes the
  whole domain. tests/test_regional_boundary_stream.py.
- A `country` region from hourly table boundaries (ICON, GFS, ERA5) starts its forecast once its start and next
  hour's boundary files are written; the later hours are fetched and written while it runs (`lbc --stream`), in
  order: two at a time for a row served one object per stream (DWD), as many as before for byte-range rows
  (GFS). A failed or late hour stops the forecast with the endpoint's own exit, as the preparation did. An ICON
  boundary hour is remapped and decoded only in a window around the region (`init-source --remap-window`, the same lattice points), and every
  https read keeps its connection alive. On one real ICON 06Z order (100 x 100 km, 3 km, 24 h, on a home node)
  the region was prepared in 105 s instead of 1,071 s, with the start state and all 25 boundary files identical;
  a GFS region through the same door gives identical files. `country --boundary-stream off` keeps the old order.
  tests/test_region_boundary_stream.py.
- A download copied on several connections no longer leaves a `.part` file behind: when the first copy completes,
  a copy still waiting on a silent host is cut at once, instead of after 60 s, or never when the command
  ended first. tests/test_fetch_stall_hedge.py.
- A zoom ensemble no longer ends in a segmentation fault while it derives its members' starts: two members
  derived at once in different preparation threads opened their inits with netCDF4 together, and the
  netCDF-C and HDF5 libraries are not thread-safe. The derived starts now take the process's netCDF lock.
  tests/test_zoom_roster.py.
- `woof hex physics-resources build --build-native-library` from a source checkout no longer stops at once
  with "attempted relative import with no known parent package": the Thompson referee tool, which the command
  loads by path, imports the aerosol auxiliary pin by its absolute name. tests/test_referee_tool_imports.py.
- A map whose header is narrower than its source line (a tall region map, a long licence credit) draws the line
  whole: it is fitted to the header, at no less than 0.65 of its size, instead of being cut to "Init ICON 202..."
  or ending in "...". A line the header showed whole is drawn with the same bytes as before. Renderer patch 0043
  (`docs/s2s/engine-patches/0043-renderer-source-label-fit.patch`) in the prebuilt helpers.
- With MYNN surface physics and Noah, correct mode bounds the post-land-surface 2 m humidity between
  `min(qsfc, qv1)` and `1.05 qv1`. Exact mode keeps the native calculation. tests/test_mpas_q2_mynn_bound.py.
- The command reference indexes options by subcommand and explains member selection for blends and zoom rosters.
- `--hosts`, several machines (each fix is checked by its named test on one machine, not by a run across two):
  - device-memory admission on the WOOF-ArWen route priced each lead card with the ranks the placement plan puts on it on
    that host, where it priced card N of every host as one card and refused runs that fit (tests/test_multihost_admission_per_host.py);
  - the lead's runtime mesh rows (an own mesh's row with the init's level count) travel in every rank request, where a
    joined host bound the mesh with no level count and refused (tests/test_multihost_mesh_rows_travel.py);
  - the lead streams the files a joined host's ranks read by path and only the lead wrote (the gfs_v17 start's
    companion), where every joined rank refused gfs_v17 at construct (tests/test_multihost_lead_files.py);
  - a joined host that exits non-zero stops the lead's ranks, where they waited in their halo exchange
    (tests/test_multihost_host_failure_stops_lead.py).
- `regional --stage lbc` returns a complete boundary series (a producer suite returned before its later boundary
  files existed). tests/test_regional_lbc_series_complete.py.
- Several-rank gfs-sfcf frames are queued instead of written on rank 0 inside the step. tests/test_gfs_history_ranks_async.py.
- `init-source` names a host that cannot be reached (refused, no route, unresolved, a refusing proxy) after three
  tries, instead of waiting out every retry. tests/test_init_source_unreachable.py.
- `version` names the installed build (RECORD digest and file count) and the fast-path settings it reads. tests/test_version_build_identity.py.
- `physics-resources fetch` stages an RRFS pin set that has no release asset (the hrrrv5 route) from its source.
  tests/test_physics_resources_fetch_rrfs.py.
- `doctor` names what the first hrrrv5 forecast downloads (the RRFS physics tables, size and count) and where the
  staged aerosol climatology comes from. tests/test_doctor_hrrrv5_downloads.py.
- `mesh-plan --card rtx-5080` is priced in the measured 16 GiB class (`16gib-70sm`) instead of refused by name;
  no rtx-5080 itself was measured. tests/test_mesh_plan_card_rtx5080.py.
- For `hrrr-gfs` and `rrfs-gfs`, the zoom start checks the intermediate grid and tries a fitted cut when the
  whole-map cut extends beyond the source. tests/test_blend_cut_holds_native_grid.py.

- A blended start (`hrrr-gfs`, `rrfs-gfs`): inland open water takes the outside start's water surface (sea-surface
  temperature, skin, deep soil and soil temperature) instead of HRRR's lake-model surface (`blend.water_from`, default
  outside; `inside` keeps the old blend); the ocean keeps the blend. Water the first guess does not resolve takes the
  mean of the source's first two soil layers, not an ocean value searched from far away.
  tests/test_blend_water_from_outside.py, test_blend_ocean_keeps_blend.py, test_init_inland_water.py.
- The first frame's 2 m temperature is held between the start skin and the lowest level (widened by 2 K), and its 2 m
  humidity between the lowest level and saturation at the skin, else the start file's own. tests/test_f000_two_metre_first_call.py.
- A blended zoom start overlaps both halves and the inside templates. A core outside the inside map is refused
  before mesh generation. tests/test_blend_start_beside.py, test_blend_outside_core_refused.py.
- A blended start (`hrrr-gfs`, `rrfs-gfs`) carries HRRR's land cover, canopy water and snow with its depth onto the
  inside half before the blend, so they take the start's weights; they had been written onto the blended start, on
  every land cell inside HRRR's grid, the part where the start is the outside source alone and the taper included.
  tests/test_blend_start_beside.py.
- A blend over an ensemble inside row (`refs-gfs`, `refs-gefs`) without an inside member is refused
  before mesh generation.
  tests/test_blend_members.py.
- `init-source` reads the decoded first guess before the init, and a pressure-level `z` is read as ECMWF's geopotential
  height. tests/test_init_first_guess_check.py.
- A unit-sphere grid file gives its nominal spacing in metres (0.7.6 returned radians of arc).
  tests/test_mesh_file_spacing_unit_sphere.py.
- `mesh-plan` prices a plain MPAS suite on one card from every card class's measured runs, plus each card's own fixed
  term; the 32 GB out-of-memory floor of 0.4.9 is retired. tests/test_plan_one_card_peak_across_cards.py.
- Co-tenancy rows name the run and the suite they were measured on, and a variable-resolution globe has its own kind.
  tests/test_co_tenancy_vr_globe_rows.py.
- On a split `arwen_mpas_column` region the first call cuts fields to each rank’s cells. tests/test_site_rows_077.py.
- A `gefs` start from a 00Z cycle reaches f840 (3-hourly to f240, then 6-hourly). tests/test_site_rows_077.py.
- hrrrv5 zoom globes start the GSL drag statistics beside the static and the decode, and a configured store keeps the
  RRFS fork static, restamped to the run's valid time. tests/test_site_rows_077.py.
- Maps:
  - a limited-area mesh whose spacing grows outward is converted at its core's spacing, not the median of every cell;
  - on grids finer than 10 km the 2 m isotherms are drawn every 10 F from a 25 km smoothed field at every hour, where a
    3 km map ringed cities and reservoirs and the lines came and went between hours;
  - a long source label keeps its credit whole on the fixed canvases;
  - every renderer thread and pool takes a 32 MiB stack (or a larger `RUST_MIN_STACK`): a renderer on a heavily loaded
    host stopped with a stack overflow;
  - live draws: the core view's maps first, the other views behind them at lower priority, draw threads sized to the
    host and every core once the forecast has ended, and a memory gate on the wider views' imports;
  - a tropical cyclone is named after three fixes in a row over two hours meet the naming floors over tropical water,
    and the end pass of a run with live draws draws the cyclone views;
  - a resumed run's end pass counts from the run's own start, not the checkpoint;
  - static maps (terrain height) are drawn at every hour of a series.
  tests/test_site_rows_077.py.
- `pair` passes negative switches and repeated values in order to both forecasts. tests/test_pair_door.py.
- `forecast` and `pair` honor `--wave-options` and `--wave-input`. Waves stay off by default. tests/test_wave_forecast_options.py.
- Global runs with split scalar transport and substeps enabled now agree on the substep count across cooperating
  ranks on one host. The vertical check previously ran only on a single card. Each additional pass exchanges the
  scalar and limiter halos. Limited transport also checks the sum of outgoing dry mass through all faces, which
  can exhaust a donor even with both vertical face Courant numbers below one. This applies to the native MPAS
  and ArWen physics routes. Regional runs and the exact-mode default are unchanged. See tests/test_scalar_substep.py.
- TEMPO 3.0.3 and 3.2.5 now integrate water vapour using dry density once. This corrects low precipitable water in
  humid columns. It changes the diagnostic only.
- With prognostic graupel volume enabled, TEMPO now converts between cubic metres per dry kilogram in the model and
  litres per dry kilogram in the scheme, including when diagnosing reflectivity from model state. For older native
  restarts holding litres per dry kilogram, divide the saved volume by 1000 once or skip correction TP9 to retain the
  old convention.
- Limited-area MPAS-A updraft helicity sums its vertices in native single-block order, on one card and across
  same-host ranks, as MPAS-A 8.4.2 does. Before, the sum's order differed from native and the field differed in
  its last bits (at most about 3e-8 m2 s-2). tests/test_limited_area_helicity.py.
- A fitted HRRR blended start could omit valid cells when two sides were trimmed for the same corner. The start now
  rechecks the sides and restores coverage where the original interpolation grid still covers every cell and edge.
  This applies to native MPAS physics and `arwen_mpas_column`. tests/test_blend_box_fits_region.py.
- A strict forecast after a fast kernel compile in the same process could have multiply-add contraction enabled. Both
  engines now agree on the mode before lookup or reject a conflict. tests/test_numerics.py.
- Native stream file identifiers now depend on simulation metadata. Starting the same run at a different wall-clock
  time no longer changes those attributes. tests/test_mpasphys_streams_output_v842.py.
- Local time step diagnostics now reduce packet throughput, withheld outflow and clamped mass in a fixed block order
  on one or several devices. The checkpoint layout is unchanged. Wheel builds discover the local time step kernels and
  their reduction images for single and multi-card runs. tests/test_lts_ordered_totals.py.
- Regional boundary files stay available after a change into the native forecast directory. Both existing files and
  streamed arrivals accept a relative boundary directory. tests/test_lbc_stream.py.
- Fast RUC forecasts now deliver liquid canopy overflow to snow-covered soil once, in rate units, and return stored
  water when vegetation cover falls below the interception threshold. Strict replay keeps the reference formulas.
  tests/check_ruc_canopy.py.
- In correct mode, native CUDA Thompson and aerosol Thompson report cloud water settling through the bottom face
  separately from rain, and the forecast receipt records the amount accumulated since start or resume. Aerosol
  Thompson uses dry air density once when computing precipitable water. Exact mode keeps the native formulas.
  tests/test_thompson_cloud_fallout.py, tests/check_thompson_precipw.py.
- On fixed meshes, a checkpoint at an outer step between history frames now leaves the output times and unfinished
  updraft helicity maxima intact on both the native and WOOF-ArWen column routes. Moving meshes still require a history
  time. tests/test_between_frame_restart.py.
- Experimental full-step local time stepping now keeps the rate classes and their state across a checkpoint on the
  same split, with native or WOOF-ArWen column physics; resumed TC surface timing counts only calls after the seal. Fixed
  regional runs carry the boundary donor on each block and exchange scalar neighbours before relaxation. A partitioned
  column run with `--preflight --no-card` checks the start without opening a GPU. tests/test_split_lts_restart.py,
  tests/test_fullstep_lts_blocks.py, tests/test_preflight_no_card.py.
- Column dry mass, coupled potential temperature and tracer totals use a fixed vertical order and carry rounding
  residuals across rank boundaries. Regional local time stepping keeps interior fluxes through a restart and uses the
  stored row width on padded blocks. Older regional seals without the running fluxes cannot resume on this route.
  tests/test_split_layout_probe.py, tests/test_split_lts_restart.py.
- Adjoint (opt-in): the compiled halo tangent overwrites stale values when the sending rank has a zero tangent, and
  the reverse exchange includes single precision and restores padded levels; concurrent reverse workers have separate
  scratch storage on each device; the adjoint mesh partitioner handles the missing neighbour on one-based regional
  meshes with open boundaries. tests/test_ad_sparse_halo_gpu.py, tests/test_ad_rank_tape_gpu.py,
  tests/check_ad_partition.py.

New (experimental, off by default)
- A zoom-globe ensemble in one command: `mesh-plan --global-mesh --generate --run --members SPEC [--lagged H,...]`,
  members on one mesh and static. docs/zoom-ensemble.md.
- Select the inside member with `refs-gfs --member N`, the outside member with `hrrr-gefs --outside-member M`,
  or both with `refs-gefs --member N --outside-member M`.
- On `global --members` and `regional --members`, `--prepare-ahead` queues forecasts as starts become ready.
- The zoom roster door: `mesh-plan --global-mesh --generate --run --roster ROSTER.json` runs the hex rows of a
  `gpuwm.roster.v1` member table; `--prepare-only` makes every start on the host's cores and stops before any card.
  docs/zoom-roster.md.
- Static zones beside a following region: `moving case --static-zones` holds drawn areas in every member while the
  region follows.
- A painted spacing grid zone (`spacing_grid`, geometry 2): a lat-lon raster of km per texel, expanded into the mesh
  generator's spacing-grid region. Needs an `rw_mpas_mesh` built with engine-patches/rw-mpas-spacing-grid.patch.
- `WOOF_HEX_NOAH_URBAN_THERMAL`: the Noah urban cells' thermal mode (soil, or a given DF1).
- `WOOF_HEX_VIEW_PRODUCTS=lite` leaves the parcel, helicity and shear maps out of a zoom globe's context view; a JSON
  object names each view's maps.
- `RUSTWX_THUMBS=1`: a 480 px JPEG beside every map, under the map's own name.
- `init-source --source hrrr-gfs-gfssoil` (alias `hrrr-gfs-soil-gfs`): hrrr-gfs with the GFS init's soil kept
  (soil temperature, soil moisture, liquid soil water), so HRRR gives the air, the skin and the condensate and GFS
  the soil column under them. A blend row may now name such fields (`blend.keep_outside`); the receipt lists them as
  `fields_kept_outside`. tests/test_blend_keep_outside.py.
- `WOOF_HEX_UH_RANK_ORDER=native`: same-host MPAS-A ranks sum updraft helicity in the native partition's order,
  for comparisons with a native run on the same partition. Unset, each rank sums in one card's order.
- `WOOF_HEX_EXPERIMENTAL_BUDGET` records per-rank native column totals, limited tracer fluxes and physics transfers
  for hourly accounting. tests/test_native_column_budgets.py, tests/test_hourly_budgets.py.
- `tests/split_equals_whole.py` compares saved fields, physics calls, column health and local step totals across ranks
  and restarts. tests/test_split_equals_whole.py checks the comparison with changed data.
- `tools/audit_reference_fields.py` checks paired NetCDF outputs stored value by field and hour; the report includes
  missing files, unpaired fields and incompatible arrays. tests/test_audit_reference_fields.py.


## 0.7.6

Fixed (on by default):
- A plain `woof hex global --row global-120km-morrison` run from GFS ran its steps and then stopped at its first
  history write ("snapshot refl10cm is non-finite"). GFS carries snow and graupel mass but no ns or ng, the start
  sets those numbers to zero, and the hour-0 reflectivity the scheme's between-steps operator forms of that state was
  non-finite in 747,027 of 2,252,910 values on the 120 km L55 globe. Such an hour-0 frame now carries the allocated
  default, as native MPAS-A writes at the initial time, with the reason in the frame's provenance; a finite one is
  kept as before. Diagnostic only; no state value moves.
- With gpuwm 3.0.14: `--compiled-tempo` on a card of compute capability 12.x with CuPy for CUDA 13 failed one dot
  test of `tests/test_ad_compiled_tempo_fast_gpu.py` on the real 3 km start (z_interface 1.13e-4 against its 1e-4
  bar). The cause is NVRTC 13 building woof's generated TEMPO reverse wrong for compute capability 12.x, as
  NVRTC 12 does on a larger scale: one column of the 30,120 misses its own tangent by 0.2 to 0.7 % in every field
  (up to 4.0e-4 on qr with other random directions), with NVRTC 13.2 and 13.5 alike, cubin or compute_120 PTX. The
  engine now builds that reverse as compute_89 PTX on every 12.x card under every NVRTC (every field at most
  6.3e-6), and links the PTX for the card with nvJitLink when the driver is older than the NVRTC; the zero-tape
  module follows the same rule. All 24 pass under CUDA 13 (test_ad_compiled_tempo_twin_build.py checks the
  installed engine's rule).
- A plain coupled global run (`woof hex global --row global-120km --forecast-arg=--ocean-mode=coupled`) built the
  ocean and then stopped inside its first step on "the physics step 720 s does not divide the coupling window 900 s".
  A coupled run that names no step now takes the largest step at or below its default that divides the window and
  the radiation interval, and says so on its timestep line (450 s at 120 km, 300 s at 60 km; 30, 15 and 10 km keep
  180, 90 and 60 s), on the global door, the forecast door and both physics routes; a named `--dt` or namelist
  `config_dt` that does not divide the window is refused before the ocean, the init or the mesh is built, naming the
  nearest steps that do (`--forecast-arg=--dt=450`). A run without the coupled ocean plans and runs the same step as
  before. tests/test_ocean_coupled_step.py.
- The `snowfall_window` maps of every run on the RRFS RUC land model (hrrrv5 among them) read "No snowfall accumulated
  in this window" where snow fell: that land model writes the run-total snowfall depth `snowfallac` in metres of snow
  (its Registry labels it mm), and the bundled converter passed it unscaled to the frame's `SNOWFALLAC`, which the
  renderer reads in mm, so 51 mm of snow was drawn as 0.05 mm, under the map's first 0.1 in step. The converter now reads
  `snowfallac` times 1000 (engine-patches/rw-mpas-snowfallac-units.patch; rw_mpas_convert, rw_mpas_keepplan and
  rw_mpas_levels rebuilt and re-pinned at engine-bridges-v0.7.6). On a 3 km hrrrv5 regional run over Montana from
  8 Dec 2026 17Z the 20Z map now shows 0.5 to 2 in over Glacier, the Flathead and the Purcells, its largest value
  51.0 mm (2.0 in) equal to the history's own `snowfallac` at that cell (4.6 mm of liquid in `snownc`); the start
  hour, with no snow fallen, still says no snowfall.
- Every plain morrison global row from a GFS start (`woof hex global --row global-120km-morrison`) stopped at its
  first step: the start carries qi, qs, qg and the numbers nr and ni, the morrison row appends ns and ng, and the
  forecast refused the start as "a partial model species row". A start that carries every mass of the row and
  lacks only its trailing number species now runs, with those numbers starting at zero; a start missing a mass, or a
  number inside the row, still refuses.
- A blended start (`--source rrfs-gfs` or `hrrr-gfs`, regional or zoom globe) over Washington and Oregon got no RRFS
  west of the Cascades: the cut was always the one lat-lon box inscribed in the source's whole Lambert map (25.0-49.65
  N, 123.1-71.9 W), whose west side the map's south-west corner pins, so the coast, Puget Sound and the Willamette
  valley lay outside it. The door now also fits a box to the region the start is for (a limited-area mesh's
  interior, a zoom globe's refined core, or `--blend-core`), plans both cuts on the mesh and takes the one that gives
  the region more of the inside source, and reports the region's share (stderr line, `region_share` in the receipt).
  3 km regional at 45.6 N 120.6 W from RRFS 2026-12-08 12Z (rrfs-gfs, 400 km taper): the cut's west side moves from
  122.4 W to 125.6 W, RRFS weight over the interior from 7.0 % to 11.3 % of its area, at Portland from 0 to 0.61, at
  Salem and Eugene 0.51, at Astoria 0.27; Seattle stays near 0 (0.03, the map's north edge), Spokane goes from 0.15 to
  0.02. Where the whole-map box gives the region as much (the middle of CONUS) it is kept and the start is unchanged.
  The zoom globe's automatic start now takes the blend for a core the fitted box holds (150 km about Portland).
  tests/test_blend_box_fits_region.py.
- `woof hex global` checked `--history-every-minutes` against a step of its own that knew neither TEMPO's
  150 s cap on an WOOF-route suite nor the Grell-Freitas arm's 300 s cap: `--forecast-arg=--physics-suite=
  tempo_edmf` on the 60 km globe runs at 150 s while the door checked 360 s, so `--history-every-minutes 6` was
  admitted and then refused by the forecast door after the init had run, and 5 min was refused before any
  stage (also `rrfs_v2_tempo_candidate`, `--physics config_microp_scheme=mp_tempo`, `--convection gf`). The
  global door now reads the step from the forecast flags it hands on, as the forecast door resolves it, and the
  plan's `step` records it. The gfs_v17 half (open item 7 of 30 Nov: 600 s checked where the suite ran 720 s at
  120 km) was fixed on 1 Dec 2026 (ee0f0ef3, 66f51872). test_global_door_history_step.py, CPU tier.
- A plain global run lost its global maps: the products door adds the 600 hPa map to every view whose ground
  reaches 3,000 m, every global view among them, and no woof renderer through 3.0.14 has a 600 hPa recipe, so the
  renderer refused the view's product list. The standard map set now names a map the installed renderer cannot
  draw as unavailable, with that reason, and draws the rest; a map asked for by name still refuses.
- On the quasi-uniform 15, 30 and 60 km globes (x1.2621442, x1.655362, x1.163842) a plain `woof hex render`
  (window `mesh`) rendered a 6,700 km box over the North Pacific in place of the globe, and every whole-globe map was
  centred on 175 W. The cells near the mesh's 12 pentagons are up to 1.35 times finer than the rest, and the fine
  region finder took them as 12 separate fine regions; the 120 km globe, at 1.23, was one region. A mesh whose coarsest
  cell is within 1.5 times its finest is now one region, so `mesh` frames the whole globe, centred on 0, and the
  products door makes no region views of it. Variable meshes, at least twice finer in their regions, are unchanged.
- A geography root holding a directory link to its own ancestor (test host WPS_GEOG: `landuse_30s/landuse_30s ->
  landuse_30s`) stopped a plain regional run in its static step with exit 2, and regional.log and status.json said
  only "the mesh stage exited 2". The regional, global and add-nest doors and the mesh-point static step now refuse
  such a tree by name before any stage: the refusal gives the link, the folder it names, and says to remove or
  replace the link. Nothing in the tree is changed; a tree without cycles keeps the same static cache key.
- gfs_v17 and the other WOOF-route rows rendered no sea-surface temperature map: their history frames carried no
  water mask (`xland`) and a plain run no `sst`, so the products stage never found open sea, and a coupled-ocean
  run's `sst` held the land cells' surface temperature, so an SST map drawn through the render door filled the
  continents. Every WOOF-route frame now carries the init's `xland` and `sst` as MPAS-A writes it, 0 K over land
  (a coupled ocean's `sst` over water, 0 K over land); the map door adds `var:wrf_sst` to views over open sea and
  draws it over water only, as on the MPAS physics rows. test_arwen_history_water_mask.py, CPU tier.
- `ifs` and `aifs` starts (ifs, ifs-0p1, ifs-gfs-top, ifs-ens, aifs, aifs-ifs-soil, aifs-ens): the init set every
  water cell whose source skin was below 271 K to sea-ice concentration 1, over the same cycle's GFS analysis ICEC
  that these starts carry as their sea-ice input (MPAS's 271 K rule ran on the first guess's skin, because that
  input holds no SST), and the `gfs_v17` history's `icec` (and `xice`, and the ice class of `land`) showed that init
  ice while the `gfs_v17` physics ran on GFS's concentration. The 271 K rule now applies only to an SST the surface
  input carries, so the init, and the MPAS and RRFS physics routes that run on it, keep GFS's concentration; and
  the `gfs_v17` history's sea ice is the GFS physics' own concentration at every frame, 0 h included (woof
  3.0.14). ECMWF open data publishes no sea-ice concentration (IFS: thickness only; AIFS: no sea-ice field;
  8 Dec 2026 00Z indexes), so the GFS analysis stays the sea ice of these starts.
- A plain `woof hex global --source gfs` run (gfs_v17) stopped in its static step with "The read operation timed
  out" when the engine's fetch of the cycle's two MERRA-2 months (2 x 1.02 GB) into an empty cache stalled once. The
  staging of the gfs_v17 fix files and MERRA-2 months is now tried again on a transient network failure (reset,
  timeout, short read, HTTP 408/425/429/5xx), as the O3MR fetch is; any other answer stops at once.
- A plain hrrrv5 run (correct mode, fast numerics) was 5.5-5.8 % slower per forecast hour than in 0.7.3 from 0.7.4 on,
  all of it in the MYNN-EDMF boundary layer: its workspace was held to 512 MiB on every call, so each batch of columns
  ran as about four smaller launches (3 km regional hrrrv5, 120,315 cells, one 96 GB card: 17.6 MYNN launches a step
  instead of 4.9, the kernel 48.2 ms a step instead of 35.4). A card with room keeps the whole batch workspace again,
  one launch a batch as in 0.7.3; a card on which less than a quarter of its memory would stay free keeps the 512 MiB
  bound. The values are the same, bit for bit, either way (every scratch slot sees the same columns in the same order).
  `WOOF_HEX_MYNNEDMF_RESIDENT_MB` sets the workspace (0 = the whole batch). `GPUWM_FWD_SPEED=1` runs its own MYNN and
  is unchanged.
- The benchmark ledger page (`docs/benchmark-ledger.md`) carried hand-written sentences where its source,
  `benchmarks/kentucky-regional.md.in`, still held `[measured: ...]` slots, so the page no longer matched what
  `tools/bench/render_benchmarks.py` generates and `--check` failed. The sentences are now in the source, stating
  only what the receipts record (no completed 250 m two-card forecast; no two-card timing of the weighted 381 km
  cut), and the renderer refuses a source that still holds an unfilled slot or a TODO.
- `--physics-mode exact` took the scalar transport sub-steps added in 0.7.4 whenever the step's vertical Courant
  number passed 1, which native MPAS-A v8.4.2 does not take, so such an exact run left native's arithmetic and paid
  a second transport pass (a 24 h 120 km `convection_permitting` run at 600 s sub-stepped on 100 or more of its 144
  steps). An exact run now takes one transport step per model step, as native does; correct mode (the default)
  keeps the sub-steps. `WOOF_HEX_SCALAR_SUBSTEP=1` asks for them in exact mode.
- hrrrv5 (and every suite on the RRFS fork's `cld_fraction_mynn`): the first radiation call of a fresh start saw no
  cloud, so the first 15 minutes of every forecast started from an init file had clear-sky sunshine at the ground
  under every cloud the start held. The fork's cloudiness driver takes MYNN's cloud fraction whenever itimestep > 0
  and MPAS starts itimestep at 1, so its own first-call branch (cloud where the condensate is) never ran, while MYNN
  had not yet diagnosed any cloud. Correct mode now runs that branch on the first call of a fresh start (fork
  correction RC1). On a 3 km Alabama case of 6 Dec 18Z with 78% cloud cover, a start from the straight run's 18:36
  state was at 18:48, against the straight run, +324 W/m2 surface shortwave and +0.65 K 2 m air (domain means) and
  +1.62 K land skin; with RC1 +18 W/m2, -0.07 K and +0.01 K. The straight run's own first 15 minutes now see 96%
  radiation cloud cover (0% before) and change; exact mode, restarts, DA-cycled starts and `--restart-from`
  continuations are unchanged (a continuation was and stays bit-identical to the straight run).
  `--physics-correct-skip RC1` restores native.
- `--sppt`/`--skeb` on `hrrrv5` ran the hex defaults (amplitude 0.5, 500 km, no smooth bound, 18-25 km taper), not
  NOAA's RRFS v2 ensemble settings that the RRFS route documents (one scale 0.8 / 450 km / 6 h, smooth bound, 15-27 km
  taper): the runtime chose the base by the row name `mpasphys_rrfs`, and `hrrrv5` runs on `mpasphys_rrfs_44c0849`;
  and an ensemble member's options (`stochastic.member_options`, SPPT+SKEB on by default for more than one member) were
  a full configuration that overrode any base. Every RRFS suite row now takes the preset as its base; the forecast
  door resolves the run's configuration once before the card is asked, so the memory price is the configuration that
  runs; `member_options` returns only the keys it sets. With both schemes off, and on the WOOF-ArWen route, nothing changes.
- `--stochastic` text that is not a JSON object (`off`, `none`, an empty value) passed the forecast door and stopped in the
  runtime after the card was granted, with only "Expecting value: line 1 column 1". The door now refuses it in one line
  before any card is asked. The global and regional `--members` doors ended on the same bare line (the regional door
  after its mesh and member preparation); both now refuse it at plan, before any mesh or preparation.
- Under the RRFS preset the SPPT scale kept seed 53 whatever the run named, so on `hrrrv5` with SPPT alone
  `--stochastic-seed` changed nothing. A run's own seed now moves the preset's scale seeds (seed 53 keeps the preset
  as published).
- The gfs-sfcf writer's parallel encoder at 60 km with 127 levels (default numerics and `GPUWM_FWD_SPEED=1`) stopped
  on "history encoder: HDF5 has no open dataset /ugrd" and every later frame of the run was written on one thread;
  it now finds the dataset, gives a field on the unlimited Time its record before a straight chunk write, keeps the
  flush points the history writer keeps, and reads its fast-I/O layouts with the file's unlimited Time (at 30 km the
  fixed Time of 1 chunked the levels differently and the first gfs-sfcf frame never closed). Values are the plain
  path's.
- `--ocean-mode coupled` with the `gfs_v17` suite (the default of a plain global run) built the ocean and never
  stepped it (0 couplings): the window sums came only from the Noah-MP sea-ice hook, which the GFS suite does not run.
  A gfs_v17 step now hands the ocean its open-water fluxes from the GFS physics pool, and the ocean's top level goes
  back to the suite's NSST reference temperature and water skin.
- The moving-region remap's overlap build started one process per core (512 on a 512-core host, which failed with
  BlockingIOError); it now starts at most 64 workers, one per 512 target cells, and the operator is the same bytes.
- The WRF-format export wrote SEAICE as NaN where the Rust converter's sea-ice remap (`rw_mpas_convert`, upstream fix
  owned by the converter) had no donor; land gaps (`LANDMASK >= 0.5`) are now set to 0 as WRF writes land, while
  water gaps are filled from the nearest valid water SEAICE cell rather than zeroed beside coastal sea ice.
- 3 km regional `hrrrv5` runs stopped in their first ten minutes (published 0.7.5, 3 km Greenfield case of
  2024-05-21 18Z with a 220 km core, default numerics: step 28 on the CUDA-graph path and on the eager path, 814,495
  non-finite edge winds). The single-process regional route hands its physics tendencies to the dynamics in arrays
  one column wider than the mesh (`ncells + 1`), but the RK assembly kernels pinned at 0.7.1 bytes index rows of
  `ncells`, so level k of a cell took the tendencies of the cell k places along: the MYNN boundary-layer heating
  became a growing two-level oscillation. The assembly now runs strided kernels (in `driver_rrfs.py`; the pinned
  kernel file is unchanged) whenever the output is padded. The same case now runs 6 h on both paths: no non-finite
  value in any history or diagnostic field, the low-level potential-temperature second difference at most 2.71 K
  (0.93 K at the start), and the eager and graph paths write the same values bit for bit (26 files, 4,082 variables).
- `--ocean-mode coupled`: the ocean wrote its sea surface temperature over inland lakes and ice-covered coasts that the
  ocean grid holds (Great Slave Lake, Balkhash, the Amur estuary). The ocean now owns only hex's connected open sea,
  each cell by its ocean fraction; inland water (157 cells at 120 km), land and, with held sea ice, the ice-covered
  sea keep hex's own surface; a sea cell the ocean grid lacks keeps the uncoupled surface and is counted in the start
  line. Measured (120 km gfs_v17, 1 h, coupled minus
  uncoupled): skin temperature on land and inland water exactly unchanged at the start, at most 0.0005 K on inland
  water and 0.53 K on one land cell at 1 h.
- `--ocean-mode coupled` with the `gfs_v17` suite and held sea ice wrote the ocean's SST over an ice cell's skin in
  the 0 h frame (120 km, 1 degree ocean: 56.3 N 163.2 E, MPAS sea ice 0.81, skin 277.03 K coupled against
  257.39 K uncoupled): the start publish chose open water from the GFS start's ice fraction alone. A cell now
  takes the ocean's SST at the start only where the init's MPAS ice fraction, the GFS ice fraction and slmsk all
  say open water, and the opt-in `--coupled-ocean-sst-match` leaves out the same ice cells; the uncoupled path is
  unchanged. Test: `tests/test_ocean_coupled_start_ice_skin.py` (CPU).
- `--ocean-mode coupled` with woof global 0.5.1 stopped at its start on a bare TypeError; the door now names the
  woof global the coupler needs (0.5.2 or later) and `recast-woof[ocean]` asks for it.
- `woof hex global`: --help says --row, --cycle and --work-dir are required (except with --list) and the refusal
  names each missing one; a refused attempt's forecast folder moves aside so the same command runs again; the first
  line names the precision this run uses; --physics-row's help and doctor no longer call the MPAS suite the global
  default; a scorer left waiting for future observations says on the terminal until when and how to run without it.
- `gfs_v17` admission: 120 km with the binary32 state is admitted on a shared 24 GB card (0.7.5 asked 18,521.8 MiB
  free; plain 6 h runs of 5 Dec held 11,734 to 11,920 MiB, and the door now asks 13,112 MiB). The 60 km binary32
  refusal on a 32 GB card stands.
- gfs_v17 history frames wrote `psfc` as 100,000 Pa in every cell after the start frame (0.7.0 to 0.7.5): the GFS v17
  physics group never set the surface pressure the history reads. Each step now writes the surface pressure its
  physics read, as the WRF surface driver does on every other suite. Maps, products and scores read
  `surface_pressure` and are unchanged (120 km globe, hour 1: `psfc` read 100000.0 in all 40,962 cells while
  `surface_pressure` ran from 51,798 to 103,930 Pa; with the fix the two differ by at most 498 Pa, the last step's
  change).
- gfs_v17 `gfs-sfcf` files carried 21 all-zero flux fields at every hour (`ulwrf_avetoa`, the surface and
  top-of-atmosphere radiation means, the clear-sky fluxes, `gflux`, `gflux_ave`, `albdo_ave`, `cnwat`) and `shdmax`
  90 / `shdmin` 10 in every cell: the stream read WOOF-ArWen surface-driver fields the GFS v17 physics group never writes.
  On gfs_v17 those rows now read the fluxes the suite publishes (`ulwrf_avetoa` from the history's `olr`; `dswrf`,
  `dlwrf` and their means from `swdown` and `glw`) or are left out of the file and named in its `gfs_absent`
  attribute (a global gfs_v17 run from GFS: `ulwrf_avetoa` read 0 while `olr` read 78 to 409 W/m2). Every other
  suite is unchanged.
- gfs_v17 history frames wrote `qfx` as 0 in every cell while `lh` averaged 82.7 to 98.7 W/m2 (binary64 and binary32
  GFS state alike): the GFS v17 host publishes no moisture flux. The frame's `qfx` is now `lh` / 2.5e6 J/kg, the
  host's own relation between the two. The six MPAS drag diagnostics (`dusfcg`, `dvsfcg`, `dtaux3d`, `dtauy3d`,
  `rubldiff`, `rvbldiff`), written as zeros because the MPAS drag does not run under gfs_v17 (its drag is the GFS
  host's own), are left out of gfs_v17 frames. Every other suite is unchanged.
- The products stage ran every view's renderer at once, each planning on three quarters of the host's available
  memory: a 120 km global run with the ocean on a 31 GB host had renderers killed for memory and the stage exited 1.
  Renderer passes are now bounded by half of the available memory at 12 GB or more each (one at a time on a 31 GB
  host, at most `--jobs`); the conversions still run side by side. The count is printed on the `PRODUCTS views side
  by side=` line and kept as `renderer_jobs` in the manifest. A renderer the kernel kills is named as out of memory,
  with `--jobs 1` as the way out, instead of being reported by its last raster line.
- `global-120km-high-top` on the global door ran gfs_v17 with the row's RRTMG options; it now runs the row's own
  physics (`arwen_mpas_column`) and says so. A row whose arm is not mpas, or whose vertical declaration binds a
  radiation pair, keeps its suite.
- `woof hex global --list` printed `physics=mpas` for rows a plain run runs with gfs_v17, the suite table called
  gfs_v17 opt-in, and the wall-time estimate priced a gfs_v17 run at another suite's 5.5 s an hour. `--list` now
  prints the suite a plain run takes (`plain_run_suite` in the sources JSON), and the estimate reads the suite the
  forecast runs.
- A global run started again after a forecast killed part-way stopped twice (`--out` exists, then the physics-init file
  exists). It now stops once, naming `forecast/` and every `forecast.physics-init.nc*` beside it, and gives
  `--forecast-arg=--restart-from=<last checkpoint>` when a checkpoint exists; a physics-init file with no `forecast/`
  beside it is moved aside under a timestamp, not deleted.
- A full temporary folder ended a plain global run in a traceback that blamed a valid KIM/UGWP statistics file. A
  NetCDF file whose read fails with an OS or decode error is now refused by name (the mesh, the error and the
  temporary folder), and the run exits 2.
- A gfs_v17 start killed by a signal was reported as `the gfs_v17 start failed: (no message)`. The message now names
  the exit status or the signal, and on SIGKILL names the out-of-memory killer.
- A misspelled `--vertical-spec` ended on a bare `[Errno 2]`; the plan now refuses it and lists the packaged names, as
  `--help` does.
- On one card, the global door prices a gfs_v17 forecast against the card's free memory before the mesh, the static
  and any download, and refuses there; a 16 GB card was refused only after about 9.5 min of first-run downloads. The
  refusal names `GPUWM_FWD_SPEED=1` and `--physics-row mpas` and says whether each fits. A named card (`--devices`),
  same-host ranks and ensembles are left to the forecast door.
- When a global stage refuses, `status.json` records `refused` with the refusal's words; it recorded `failed` with
  "the forecast stage exited 2".
- With `GPUWM_FWD_SPEED=1`, gfs_v17 on the 127-level grid is never priced above the default binary64 state; it was
  priced at 42,768.5 MiB against binary64's 31,642.6 MiB, so 32 GB cards were refused only with the switch on.
- A gfs_v17 memory refusal offers a smaller `--memory-margin` only where margin 0 would fit, and otherwise says what
  margin 0 needs. Where a completed run caps the price, the refusal quotes that run.
- `mesh-plan --card` prices one-card fit against the free memory the forecast door read on an idle card of that class
  (16 GB class 15,610.5 MiB, 32 GB class 31,642.6 MiB, 96 GB class 96,691.6 MiB), not the nameplate, so a 3 km
  `hrrrv5` region it calls a fit is one the forecast door admits. Each card of the 2-, 4- and 8-card rows and of the
  global plans (`--global-mesh`, `--cards N`) is priced against the same reading, and the plan's memory line names
  the budget; a 2-card 16 GB row needing 15,611 to 16,303 MiB a card said it fit. A several-card row held up by a
  measured run no longer adds the footprint model's margin over that run's own 10 per cent.
- A run on a mesh of its own (`--grid`/`--static`) given `--scratch` on an WOOF-route suite stopped before any card:
  the mesh's row file was written into `--scratch`, which the door then refused as a folder of unknown owner. The row
  file is now written beside `--out`.
- A gfs_v17 run's log called its GFS SAS convection an A/B arm overriding the ruling; it now names it as the suite's
  own scheme. No selected scheme changes.
- `add-nest` finds the staged WPS_GEOG (`GPUWM_WPS_GEOG`, then `~/.local/share/woof/WPS_GEOG`) without `--geog`, as
  the regional door does; a prep that ends early quotes its last log line.
- A regional run made one `--stage` at a time kept only the last stage in `regional-receipt.json`; every stage of the
  same plan is now kept, with each invocation's stages, outcome and seconds.
- After `woof fetch-bridges`, hex finds `rw_soundings` in the installed woof release's staging folder (no other
  release's folder is read); `doctor`'s remedy names that folder.
- A coupled-ocean run says, right after `coupled ocean active`, that the coupled ocean sets the SST of its coupled sea
  cells and that the engine's `no ocean model (sf_ocean_physics = 0)` line above it names the engine's own ocean
  option. The coupled-ocean page installs `woof global[ocean]` beside `recast-woof[ocean]` and names
  `gpuwm-ocean fetch`.
- Fast mode no longer prints `time ledger: cannot append ... unknown C1 stage`; a stage the installed engine's
  taxonomy does not know is left out of the time ledger (the forecast summary carries the graph fallback reasons).
- A DA-cycling restart (`--da-analysis`, or `--analysis BUNDLE` with `--restart-from`) runs on a forecast split over
  same-host ranks on the ArWen physics route. Before, it was refused, so an analysis-started forecast on a mesh one
  card does not hold (the 15 km globe) could not run at all. The analysis is recoupled on the whole mesh as on one
  card, cut to every rank's columns and halos, and replaces each rank's dycore state and saved diagnostics; each
  rank's physics restart state and pending tendencies resume from its checkpoint, as on one card
  (`docs/manual/12-same-host-ranks.md`). `--jedi-background` on those ranks is refused in one line before the run
  takes a card (it came from the rank driver only after the door's whole preparation): the ranks do not assemble
  the global background. The MPAS physics route was not refused and is unchanged.
- A DA-cycling restart (`--da-analysis`) on a forecast split over same-host ranks on the ArWen physics route is
  refused in one line before the run takes a card; the same refusal came from the rank driver only after the door's
  whole preparation. The MPAS physics route recouples on the whole mesh and is not refused.
- Regional runs label their figures from what ran. The plan (`mesh-plan --point`, the regional mesh stage) prices
  the step the regional forecast runs, its `--dt row` (18 s on a 3 km region), where it said 20 s for hrrrv5, and
  names the hrrrv5 deck step beside it. Soundings and meteograms of an MPAS-suite run name the init source in their
  brand (`WOOF Hex · Region 3 km · Init HRRR 8 Dec 2026 17Z`). The log, events and closing line of a
  `--fine-dx-m 3000` run name `point-3000m`, not the table row `point-937m`. The kernel warm cache keys the TEMPO
  headers one directory above their tree (`../glibc_flt64.cuh`) by their bytes, so the TEMPO modules are served
  warm where every regional forecast compiled them again with up to five `warm artifact bypass` warnings; a bypass
  that remains is one debug-log line. With gpuwm 3.0.14: soundings and meteograms name the spacing of the cells the
  maps draw by the maps' rule, finest first, so a region's boundary rings no longer set it (`hex 3-6.9 km` beside
  `Core zoom 3-6.9 km`, where they read `hex 6.2-3 km`); wind barbs are drawn only where the wind is defined, not on
  unshaded ground past a region's rim; and the maps of an `add-nest` nest carry `hex` and
  `source: hex 0.7.6 WOOF-ArWen nest` where they carried the engine's `WOOF 3.0.13`. No forecast value changes: the 3 km
  hrrrv5 region of 8 Dec 2026 17Z, 2 h, writes the same values in all 927 variables of its 6 frames with and
  without this change.
- `gefs` starts carried no cloud: the `gefs` row decoded none of GEFS's hydrometeor records, so the first hour cleared
  and cooled (the 0.7.5 known issue: land 2 m temperature -0.54 K over the first hour, against -0.25 K from the `gfs`
  start of 4 Dec 2026 00Z). A GEFS v12 member posts its cloud water (CLMR, in pgrb2b, 26 levels from 1000 to 10 hPa)
  and no cloud ice, rain, snow or graupel in pgrb2a, pgrb2b or pgrb2s. The `gefs` row now decodes CLMR with the `gfs`
  row's hydrometeor Vtable and the init starts from it, as from GFS's own (120 km `gfs_v17`, 8 Dec 2026 12Z, member 0:
  cloud water in 31% of columns at the start, against 34% from the `gfs` start; before, none). Cloud ice, rain, snow
  and graupel start at zero from `gefs`, because GEFS posts none of them.
- gfs_v17 starts from `era5`, `ifs` and `icon` carried the source's glacier store as snow: ERA5 and IFS hold 10 m of
  water on every glacier point and their 0.25 degree grids spread part of it onto the points beside, which the era5 row
  replaced by 600 kg m-2 only where it was a full 10 m (on 27 Nov 2026 00Z, 60 km, 6 h: 126 cells held more than
  500 kg m-2 above a `gfs` start, up to 4,984; `ifs` 8 cells, `icon` 2). Every source now starts its glaciers as a
  `gfs` start does: GFS's glacier points keep the GFS analysis's own snow water and depth, and a source's glacier store
  (10 m and its spread above 1,000 kg m-2; ICON's ice-type land) and its margin (more than 600 kg m-2 within 1 degree)
  are left out, so GFS land that is not glacier takes the nearest seasonal snow. The `gfs` start is unchanged.
- With `XDG_CACHE_HOME` pointed at another disk, `woof hex init-source` (and every door that builds an init) still
  wrote its vertical cache, about 25 GB for a 15 km mesh, to `~/.cache/gpuwm-hex/vertical`, and a 15 km init stopped
  on a full home disk. The static, digest, wave-input, KIM-GWD and gfs_v17 fix-file and start caches ignored
  `XDG_CACHE_HOME` the same way. These caches now take one rule: `WOOF_HEX_CACHE_ROOT`, else
  `$XDG_CACHE_HOME/gpuwm-hex`, else `~/.cache/gpuwm-hex` (unchanged when neither is set); file digests stay per
  user and do not move with `WOOF_HEX_CACHE_ROOT`, as before. Compiled CUDA kernels stay in
  `~/.cache/gpuwm-hex/cuda` unless `CUPY_CACHE_DIR` names another folder. The cache folders are listed in
  `docs/caches.md`.
- The scalar sub-step planner's one-launch maximum is read from a buffer of its own call, not one shared per card,
  and the per-cell reference it is held to refuses an `rdzw` whose length is not the level count, as the planner
  does.
- `tests/test_gfs_sfcf_encoder_shapes.py` run alone builds the history encoder (`rust/history-deflate`) instead of
  skipping its three cases.
- `woof hex products` on a coupled-ocean run rendered no ocean: no SST, SST change, currents, sea level or sea ice (the
  0.7.6 coupled maps came from standalone scripts), and on the gfs_v17 route with `--coupled-ocean-sea-ice mevp` the
  gfs-sfcf `icec` kept the start's analysis ice at every hour while the physics ran on the coupled ice (`icetk` was
  absent). The products stage now finds the coupler's daily `RUN/coupled-ocean/state-*.npz` and draws, with the
  package renderer, `ocean/sst`, `sst_change` (from the first state), `current_speed`, `sea_level` and, under mEVP,
  `ice_concentration` and `ice_thickness` (rows of `data/coupled-ocean-products.v1.json`; land empty), and the
  gfs-sfcf `icec` and `icetk` carry the coupled concentration and thickness. An uncoupled run's products are
  unchanged. test_coupled_ocean_products.py, CPU tier.

- `cfs` starts: snow on sea ice had no snow depth. CFS publishes snow depth (SNOD) over land only, a GRIB bitmap
  masking every water and sea-ice point, while its snow water covers the sea ice; those points reached the start with
  no depth and took the builder's 100 kg m-3 fallback (559,823 donor points on 2 Dec 2026 18Z). Snow water on water and
  sea ice now takes GFS v17's own sea-ice snow density (330 kg m-3, the density its sea ice applies every step), and
  land snow water with zero published depth GFS v17's Noah-MP cold-start rule (depth = snow water / 1000 kg m-3); land
  depth CFS publishes is used as published. `gfs-gdex` starts read from the 0.25 degree file take the same rule. The
  first lines name the counts.

Fixed under `--numerics strict` (the proof mode against native MPAS-A; default numerics byte-identical):
- Strict runs moved their scalars in sub-steps when the vertical Courant number passed 1 (on by default since 0.7.4),
  which native MPAS-A v8.4.2 never does: on the 60 km `mesoscale_reference` case (x1.163842, GFS 2024-05-21 00Z)
  steps 1 to 5 took 2 sub-steps and the 1 h history differed from CPU MPAS-A in 134,387,813 values. Strict numerics
  now moves scalars once a step unless `WOOF_HEX_SCALAR_SUBSTEP=1` asks for sub-steps; fast numerics keeps them on.
- The strict YSU orographic drag took its wind-sector angle (bl_gwdo.F90:338) from glibc 2.39's classic atan2f. The
  pinned reference links glibc 2.43's correctly rounded atan2f (CORE-MATH), which differs by one ULP on 7,049,140 of
  40,000,016 probe pairs; on a sector boundary that ULP picks other orographic statistics for the whole column. On
  the same 60 km case started from the 0.7.5 door's analysis (with GFS ice, snow and graupel) one column flipped
  at step 61 (19.35 S 14.83 E, NINT argument 1.4999998) and the 7 h history differed in 57,832,798 values. Strict
  numerics now takes `cm_atan2f`, a CUDA transcription of CORE-MATH cr_atan2f (0 of the 40,000,016 pairs differ from
  glibc 2.43; `tools/strict_seed_columns/atan2f_cr_probe.py`).
- With both, under strict numerics and exact physics, on the 60 km `mesoscale_reference` case (x1.163842, GFS
  2024-05-21 00Z, one card, 24 h, from two starting analyses), hex equals unmodified CPU MPAS-A v8.4.2 (gfortran 15.2,
  strict flags, glibc 2.43, 16 ranks) bit for bit in every hourly history output, the 8, 16 and 24 h restarts and
  every diagnostic but `updraft_helicity_max`, which native itself changes with its rank count (12 against 16 ranks);
  in that one hex equals the one-process native run at 0 to 3 h.
- The strict TEMPO lookup-table refusal sent a run to `--native-physics-tables`, which passes only with the pinned fork
  files; it now also names `--physics-resources PACKET`, whose `mp_tempo.lookup_sha256` admits the tables it records.

Changed:
- `gfs_v17` runs the binary32 fast path by default: a plain `gfs_v17` run (from the global door, or named on any door)
  under the default fast numerics takes what `GPUWM_FWD_SPEED=1` gives, with the engine's three binary32 GFS columns
  (`WOOF_SATMEDMF_FAST_FLOAT`, `WOOF_SATMEDMF_SCALAR_PROMOTE`, `WOOF_SAS_FAST_FLOAT`), and with the experimental
  fast parts that move values (`WOOF_HEX_FAST_NATIVE_MATH`, `WOOF_HEX_FAST_GFS_FOLD`,
  `WOOF_HEX_MOVING_BUDGET_GPU`) off unless named. The first line says "binary32, the gfs_v17 default" and the receipt
  records `WOOF_HEX_GFS_V17_FAST_DEFAULT=1`. `WOOF_HEX_GFS_V17_FAST_DEFAULT=0` returns to the binary64 default of
  0.7.5, the same bytes as before the change; `GPUWM_FWD_SPEED=0` and `--numerics strict` (the proof mode) also keep
  binary64, and a switch the user set is never overridden. Other suites are unchanged. Measured against the binary64
  default at 60 km from GFS 2026-12-08 12Z: the two states agree to 0.1 K at the hottest land cells of the
  dry-season known issue below. At 60 km (55 levels, 360 s, GFS 2026-12-08 12Z, one 96 GB card, gpuwm 3.0.13) the plain
  default runs at 3.39 s a forecast hour with a warm kernel cache, the mean hourly sum of step times over hours 2 to 6
  of a 6 h run, step 1 12.9 s; `GPUWM_FWD_SPEED=1` alone ran 3.31 s on the same case, and the binary64 state
  (`=0`) 7.89 s over steps 2 to 30 of a 3 h run with a cold cache. On the timing table's own cycle (GFS 2024-05-21
  00Z, the same mesh, card class and engine, warm cache, hours 2 to 6) the default runs 3.27 s a forecast hour (two
  runs, 3.280 and 3.262 s, bit for bit equal), `GPUWM_FWD_SPEED=1` alone 3.273 s and the binary64 state 7.480 s.
  Step times leave out writing the history files. docs/gfs-v17.md has the timing table.
- The engine floor is gpuwm 3.0.14 (`gpuwm>=3.0.14,<4`), a release-policy minimum: the 0.7.6 fixes whose engine
  halves first ship in 3.0.14 need it. The sixteen engine files the port binds, its radiation helper set and the
  published-engine table were measured again with the 3.0.14 wheels: none of the sixteen moved from 3.0.13, so the
  seam stays measured at 3.0.13. The REFS member starts need 3.0.13 or later.

- Several hosts, in the text only: the 0.6.2 entry said no speed was claimed for several hosts while the manual
  (`docs/manual/12-same-host-ranks.md`, ranks on several hosts) gave a timing table; both now state the one
  multi-host speed measured, with its scope. 26 Nov 2026, a 0.7.0 candidate build (cae222c2e, gpuwm 3.0.8 candidate
  f4fa3f5996), not run again on 0.7.6: 15 km (x1.2621442), 127 levels with a 45 km lid, `tempo_edmf`, the
  2026-11-25 12Z analysis, 3 h of 90 s steps, fast numerics, the limiter one species a pass. 16 ranks on two machines
  of eight 96 GB cards of compute capability 12.0 over EFA took 2.49 s a step (median of steps 2-120; mean 2.89)
  against 4.86 s (mean 5.44) for 8 ranks on one such machine, each run once; the fullest card held 71.2 GiB against
  94.9 GiB. The step times are the runs' own per-step log lines; those logs name the machines, so they stay in the
  project's run records and are not shipped.

With gpuwm 3.0.14:
- A start for the `gfs_v17` physics built by the engine's gfs_v17 start takes a glacier cell's land fields from
  glacier points and every other land cell's from non-glacier land points, with soil moisture held at the cell's
  own porosity (the engine's fix). Starts for the other physics are unchanged.
- The compiled reverse's TEMPO module is built by the engine's compiler rule (below).

With gpuwm 3.0.13:
- A hex run keeps the engine's 3.0.12 arithmetic: gpuwm 3.0.13's five new fast-numerics defaults apply only inside
  woof's own commands, and every hex door measured on 3.0.13 writes the same values, bit for bit, as on 3.0.12 (regional default and
  hrrrv5, the WOOF-ArWen route, zoom and global MPAS-route runs, a GEFS member start, the export, the dycore adjoint).
  `WOOF_FAST_DEFAULTS=1` (or one switch by name) turns them on for a hex run; they reach only the WOOF-ArWen route (fast
  RRTMG radiation, and fast Thompson powers with `mp_thompson`), a change the size of a one-ulp nudge to one start
  value after 1 h.

New: `woof hex bench report RUN_DIR [--statistic single-card|regional|global] [--json]` reads a finished run's
`native-runtime-timings.json` or `timeline.jsonl` and prints seconds per forecast hour by the named statistic, with the
files, step range, dt, cards, cells, levels, suite and versions it read; it runs nothing. `docs/benchmarks.md` is now the
recipe for each speed row; the earlier generated tables moved to `docs/benchmark-ledger.md`.

Changed (no forecast value moves):
- The scalar sub-step plan folds its vertical Courant count to the maximum on the card in one launch (the same
  binary64 arithmetic; no per-cell array, no second pass): the plan and every value are unchanged.
- The fast dynamics fill their per-driver caches on the first fast step on every mesh, not only before the subcycle
  graphs' capture (a mesh above 40,962 cells refilled them every step).
- The moving-region remap builds its overlap operator serially below 4,096 target cells unless
  `WOOF_HEX_OVERLAP_THREADS` names a count (the same operator bytes; avoids process-pool startup overhead on small
  meshes).
- Fast dycore wires the bit-exact vorticity-only kernel (`vorticity_only_fast_v841`) into `solve_vorticity`, and
  `bdy_state_at_3stage_scatter_f32` follows eager `regional_lbc_state_at_v841` FMA/FTZ rounding in both fast and
  strict numerics: eager and CUDA graphs wrote the same values bit for bit on a 6 h 3 km `r220` `hrrrv5` run (26 files,
  4,082 variables).

Changed under `GPUWM_FWD_SPEED=1` (no forecast value moves):
- The fast MYNN boundary layer keeps one workspace of at most 3,600 MiB (`WOOF_HEX_MYNN_FAST_ARENA_MB`) and walks the
  columns through it; the fast scalar transport keeps its scratch within 1,536 MiB
  (`WOOF_HEX_FAST_TRANSPORT_BUDGET_MB`) and reuses it across chunks and stages; CUDA graphs are skipped in automatic
  mode on single-card meshes above 250,000 cells. On the 3 km 300 km core (51,660 cells, past the workspace's column
  cap), 1 h: the same values bit for bit with both caps as with neither (6 files, 942 variables), card peak 18,172 MiB against
  18,930 MiB. Fast mode on a regional hrrrv5 mesh is priced at 1,700 MiB plus 1.135 times default numerics, and a
  30 km binary32 gfs_v17 run is admitted on one 96 GB card.

New (experimental, off by default; `GPUWM_FWD_SPEED=1` turns each on, its own switch `=0` keeps it off, strict
numerics refuses it by name):
- `WOOF_HEX_FAST_NATIVE_MATH`: the MPAS physics carriers, the UGWP non-stationary drag and the pinned MYNN surface
  layer (`config_mynn_version='pinned'`) use CUDA's binary32 elementary functions instead of the glibc-exact ones. On the 3 km hrrrv5 Greenfield case (GFS 2024-05-21 18Z) at
  3 min the RMS differences were 2.7e-4 K in theta, 1.3e-4 K in 2 m temperature, 1.2e-4 m/s in 10 m wind and
  0.015 Pa in surface pressure; on 120 km gfs_v17 nothing moved.
- `WOOF_HEX_FAST_GFS_FOLD`: the gfs-sfcf stream folds its averages, extremes and 10 m wind maximum in one binary32
  kernel a step. On 120 km gfs_v17 runs from GFS and IFS (4 Dec 2026 00Z, 6 h) the averaged surface heat fluxes moved
  by about 1e-4 W/m2 (6.1e-5 to 1.22e-4 W/m2 across cards and frames) and wind10m_max by 1.9e-6 m/s; history frames
  were unchanged, and checkpoints were unchanged for the default 1 h buckets (`fhzero_hours=1.0`, where whole-hour
  checkpoints are written right after buckets empty; multi-hour buckets such as `WOOF_HEX_GFS_FHZERO=6` carry binary32
  sums in mid-bucket checkpoints).
- `GPUWM_FWD_SPEED=1` also sets woof's binary32 GFS v17 column switches it covers (`WOOF_SATMEDMF_FAST_FLOAT`,
  `WOOF_SATMEDMF_SCALAR_PROMOTE`, `WOOF_SAS_FAST_FLOAT`) when they are unset, so the boundary layer and the
  deep and shallow convection columns run in binary32 under the one fast switch; a switch the user set, `=0`
  included, is kept. The fast switch's members are listed in docs/fast-mode.md.
- `WOOF_HEX_MOVING_BUDGET_GPU` (existing) follows `GPUWM_FWD_SPEED` when unset, and reads the balance diagnostics on
  the card; the balanced columns move in their last binary64 bits.
- Limited-area fast dynamics (hrrrv5 3 km), part of `WOOF_HEX_FAST_DYCORE` (docs/fast-mode.md): on one card the
  acoustic substep runs the unfused pair instead of the fused kernel (`WOOF_HEX_FAST_AC_FUSED_COL=1` or `=0` decides
  on any route; global and multi-card runs keep the fused kernel); at 59 levels the column solve is the 59-level split
  solve (`WOOF_HEX_ACOUSTIC_L59_SPLIT=0` keeps the generic one), which gives the generic solve's words compiled
  without contraction and differs by about 1.5e-7 of the field's largest value in fast numerics; the scalar
  boundary stage keeps at most four scratch buffers per stream, keyed by shape, type and host thread, instead of one
  more at every change of shape; on a multi-rank run a rank alone on its card keeps its idle pool blocks while a
  tenth of the card is free (any of `WOOF_HEX_POOL_RELEASE`, `GPUWM_HEX_RELEASE_HEADROOM`,
  `GPUWM_HEX_POOL_RELEASE_MIN_BYTES` set restores the default rules; no value depends on it). On a 3 km hrrrv5
  California case (59,419 cells x 59 levels, 1 h, one 96 GB card) the steady step was 83.1 ms against 85.2 ms
  (warm runs), the dynamics median 74.8 ms against 76.3 ms, the card peak 23,497 MiB against 23,507 MiB. The
  contraction differences grow through the convection over the hour, as any binary32 difference does: at 1 h the
  2 m temperature differed by 0.039 K RMS (0.55 K at most), 10 m wind by 0.010 m/s RMS (0.42 m/s at most) and
  composite reflectivity by 1.1 dBZ RMS, at single cells up to 38 dBZ, with correlations of 0.99997, 0.99999 and
  0.996. On a 3 km hrrrv5 run over the central United States (558,999 cells x 59 levels, GFS 2026-10-31 12Z, 1 h,
  one 96 GB card) fast mode took 195.7 s against 202.8 s, the steady step 866.7 ms against 870.0 ms, the card peak
  88,903 MiB against 89,153 MiB; there the generic unfused solve took 878.5 ms a step, so the split solve gives 1.3 %
  over it, and the fused kernel's dynamics median (596.8 ms) stays below the unfused pair's (602.7 ms). At 1 h the
  2 m temperature differed by 0.077 K RMS, 10 m wind by 0.014 m/s RMS and composite reflectivity by 1.3 dBZ RMS,
  every value finite. The plain default is unchanged bit for bit (all 628
  variables of the hour-0 and hour-1 files). `GPUWM_FWD_SPEED=1` runs and forecast receipts record
  `WOOF_HEX_ACOUSTIC_L59_SPLIT` and `WOOF_TEMPO_REGIONAL_DRY` when set.

New (experimental, off by default): recentring an ensemble on a supplied analysis, on the GPU, on any mesh
(`docs/recentre.md`):
- `woof hex recentre --analysis A.nc --ensemble RUN` makes every member that ran `a + (x_i - mean)` in place,
  water and snow as a ratio to the members' mean by default (`--recenter-humidity relative`; `specific` is
  additive and refuses a negative member), number concentrations always as a ratio. On a limited-area mesh the
  increment tapers to zero over the boundary zone (`bdyMaskCell`: 1 inside, 5/6 .. 1/6 over the relaxation rows,
  0 on the specified rows) and the member's boundary frame at the start takes the same increment. Members that
  start dry take the analysis's cloud. Each member's own start is kept in `<member>/recentre/before/`, with a
  receipt per member and the spread before and after in `RUN/recentre-receipt.json`. No card: one line, exit 2.
- `woof hex regional --recenter-on A.nc [--recenter-humidity ...]` (with `--members`) is the same step as a
  stage of a region ensemble, between the boundaries and the forecasts; alone, or `--recenter-humidity` without
  `--recenter-on`, it is refused before any download or mesh. `--stage recentre` / `--skip recentre` (and
  `ensemble-products`) are accepted on the regional door; a single region refuses `--stage recentre` and
  `--stage ensemble-products` by name and runs with either `--skip`, which has nothing to skip. The recentred first
  boundary frame gets its ready marker resealed, so the forecast admits it.
- `woof hex ensemble --analysis` calls the same GPU code (the numpy recentre left the run path; the same values
  bit for bit on the fields it moved). It now also moves number concentrations, TKE, the reconstructed and
  10 m winds, pressure, 2 m temperature and humidity, and liquid soil moisture, which it used to take from the
  analysis, and tapers over a boundary zone when the mesh has one.

New (experimental, off by default): a regional ensemble in one command (`docs/regional-ensemble.md`):
- `woof hex regional --members SPEC [--lagged H,...]` runs one region from many starts: the mesh once, every
  member's start and boundaries through the regional door in its own folder (`RUN/members/<key>`), the forecasts
  in groups resident on a card (`forecast --members` rosters), every member's maps, then the ensemble's maps.
  `--source rrfs-ens --members all,rrfs,hrrr --lagged 0,6` is NOAA's CONUS REFS set as 14 members (the five REFS
  members of the cycle and of the cycle 6 h before at +6 h, and the deterministic RRFS and HRRR of both).
  `RUN/ensemble.json` (`gpuwm-hex.regional-ensemble/v1`) names every member, its group, card, stage times and
  outcome, and every lost member with the stage and error that lost it; the others run on. `--init-jobs`,
  `--members-per-card`, `--cards-per-member` and the stochastic options are the global door's own. Off: a
  `regional` run without `--members` writes the same files, bit for bit.
- Measured rows for regional members on a 32 GB card: 3 resident hrrrv5 members of a 30,120-cell 59-level cull
  (24,416 MiB), and 3 resident WOOF-route members of the 55-level cull (row from 1 member 10,016 MiB and
  2 members 17,386 MiB). On the REFS case 14 WOOF-route
  members ran in groups of 3,3,3,3,2 (resident peaks 24,752-25,260 MiB); one group of three stopped in its first
  steps on a pad-column validation failure (an open shared-state race) and its members ran alone.
- `--members-per-card auto` runs WOOF-route regional members one a card until that race is fixed (each stopped group
  was rerun member by member); `--members-per-card N` still packs N, and the hrrrv5 route and global ensembles keep
  their priced groups.

Fixed (on by default): resident WOOF-route members of one roster (`forecast --members`, `global --members`,
`regional --members`) failed together while each alone ran: the engine's Grell-Freitas transcription keeps one
column workspace, one column counter and one error flag per card, which resident members shared (non-finite
cumulus tendencies), and a physics phase boundary could shrink the CUDA local-memory store under another member's
queued kernels (kernel Xid 13, "SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE"). Each resident member now has its own GF
caches (the same-host physics scope, as same-host rank threads already had for the other schemes), and a roster
keeps its local-memory store for the run. A one-member, one-rank forecast takes neither path and is unchanged.

Fixed in the REFS member starts and regional ensembles (each with a test that fails before):
- Every REFS member start had q2 = rh2 = 0 over the whole mesh, on both routes (the engine's member compositions wrote
  no 2 m RH); with gpuwm 3.0.13 the member's own 2 m RH is written and read.
- `regional --members`: the deterministic extras (rrfs, hrrr, -l06) name their model, spacing, cycle and lead on their
  maps; `--boundary-member` pairs over the members that take the boundary row's edges (an extra keeping its own edges
  had its member dropped without a word); AIFS ENS members read `pf1`..`pf50` and `pf3` parses.
- The country door keeps refusing `--source hrrr --lead-hours` (the hrrr row's forecast block is the regional door's).
- The MPAS rank gate prices one context's stochastic arrays (it predates this release).
- The renderer family is built from the paired engine's tag (`rw_wrfbatch` and `rw_ensbatch` together, with
  `rw_hex_points`, `rw_soundings`, `rw_wxtiles` and `rw_mpas_columns`; `rw_hexpath` and `rw_s2s` keep their bytes),
  so the REFS ensemble maps draw every postage stamp with its member's field and title; the launcher line of
  `rw_wrfbatch --abi-version` names the engine commit it was built from.
- `products --ensemble` keeps each member's provenance whole in the ensemble manifest (it kept a fixed list of keys and
  dropped the rest), and the family products split members by `provenance.parent_family` when a member names one.
- `products --ensemble` refuses in one line an `rw_ensbatch` whose `rw_wrfbatch` beside it is not from the same build
  (`rw_ensbatch` draws its postage stamps through that program; with a mismatched pair every stamp came out empty,
  with exit 0).
- `products --ensemble` draws no postage page for `temperature2_below_freezing`: its member planes are the 2 m
  temperature, so its page repeated the 2 m temperature page. Its mean, probability and paintball
  maps are unchanged.
- Each postage stamp's title names its member and the cycle it started from (`m001 12Z`; a lagged member
  `m003-l06 06Z`; a cycle on another day `m004 07/18Z+18h`).
- `ensemble-products.json` names the two renderers that rendered the maps, `ensbatch_exe` and `renderer_exe` (the
  `rw_wrfbatch` that `rw_ensbatch` launches for the stamps), each with its sha256.

New (experimental, off by default): a region starts from one NOAA REFS member.
- `woof hex regional --source rrfs-ens --member m003 [--lead-hours L] --cycle C`: any of m001-m005, any 00/06/12/18Z
  cycle from 2026-09-09 12Z, any lead to f060; the member's own hourly leads are the boundaries by default
  (`--boundary-source rrfs` or `gfs` otherwise). `--start-condensate companion` lends the deterministic RRFS clouds to a
  member, which otherwise starts dry; `--source-cache DIR` shares the deterministic companion between members. Both
  physics routes (hrrrv5 / rrfs_* and the MPAS-A / WOOF-ArWen suites). Needs gpuwm 3.0.13 (the member compose), refused by
  name on an older engine. A member differs from the deterministic RRFS only below 250 hPa: docs/refs-members.md.
- `--lead-hours` now starts `rrfs` and `hrrr` at a later lead too (rows declare the leads they post); a time-lagged start
  fetches only its own leads. `--boundary-interval-hours` on a row read hourly through its own door (rrfs, rrfs-ens, hrrr)
  is refused, as it was ignored.
- Measured on the 3 km 41.5N 75.0W r220 km region (30,120 cells), 6 h, one 32 GB card: m003 00Z hrrrv5 card peak 8,570 MiB
  (the deterministic start 8,510), m003 18Z +6 h hrrrv5 8,494 MiB, m003 00Z WOOF-ArWen 9,720 MiB, m003 18Z +6 h WOOF-ArWen
  9,850 MiB, m003 00Z hrrrv5 with the companion condensate 8,576 MiB (its compose peaks at 21.7 GB host against 10.7-11.6
  GB for a plain member); a plain rrfs run writes the same values, bit for bit, as before (29 files, 2,917 variables) and the same 398
  maps.

New (experimental, off by default) in `--ocean-mode coupled`:
- The MPAS physics route couples too (`mesoscale_reference`, `convection_permitting`), with the same ownership,
  exchange and books as the gfs_v17 and WOOF-ArWen routes.
- `--coupled-ocean-sea-ice mevp` runs the ocean's 5-category mEVP sea ice and hands its concentration, thickness and
  surface temperature to the atmosphere (default: hex's held sea ice).
- `--coupled-ocean-start-currents geostrophic` starts the ocean with currents. gpuwm-global 0.5.2's `ocean build-init`
  writes u = v = 0 (the 1 degree RTOFS start of 20 Nov 2026: sea level -2.04 to +1.43 m, no current), so a coupled run
  spent its first day spinning them up. With the option, where the start file carries no currents the coupler gives
  the ocean the surface geostrophic current of the start's own sea level on its C-grid faces, decaying with depth
  (500 m e-folding), zero within 5 degrees of the equator and ramped in over the next 5, capped at 2.5 m/s, on all three
  physics routes; a start file with its own currents keeps them. Default `none`: the start is the file's own, byte for
  byte. test_ocean_coupled_start_currents.py (CPU tier). Measured on 120 km gfs_v17 with the 1 degree tripolar ocean
  (RTOFS start 2026-12-07 00Z, held ice, dt 450 s, 24 h): the start's surface current is 0.062 m/s on average, at
  most 1.02 m/s; at 24 h the open-water SST between 60S and 60N against OISST v2.1 of 7 Dec (8 Dec not yet published)
  has bias -0.146 K and RMSE 0.517 K with the option and -0.142 K and 0.513 K from rest (the start: -0.188 K, 0.492 K).
  From rest the currents reach the same mean speed within the day (0.133 against 0.129 m/s); no SST gain is claimed.
- That sea ice in brackish coastal water is held on the path a coupled run takes on a card, the fused tripolar step
  of gpuwm-global (>=0.5.2 bounds new ice salinity there): one 900 s step at 5.57 and 2 psu under -15 C air grows
  under 5 cm of ice (`tests/test_ocean_coupled_mevp_fused_brackish.py`, card tier; with the fused bound taken out of
  the installed package it fails).
- Wind stress and surface currents are rotated between the mesh and the tripolar grid; land runoff is routed to the
  nearest owned coastal sea; the gfs_v17 non-solar flux takes the water emissivity on the downward longwave.
- The books gate each window on the gross flux (it cannot cross zero in a day), print at the start what is coupled to
  what and at the end the run's totals; a run split over several cards on one machine gathers the surface fluxes to
  the ocean's rank.
- Measured on 120 km gfs_v17 with the 1 degree tripolar ocean, `GPUWM_FWD_SPEED=1`, 5 days: 480 couplings on one
  16 GB card in 344 s held, card peak 13,076 MiB; heat and water handed over against taken 1.1e-17 and 0 of the gross
  flux over the run (worst window 3.0e-16 and 1.3e-16); the ocean's heat content recomputed from its daily state files
  changed by the books' total ocean heat sources to 3.8e-8 over the 5 days; resumed from its 48 h checkpoint, the run
  wrote a 54 h history file byte for byte the uninterrupted run's. The MPAS route at 120 km, 24 h: 96 couplings, books
  to 0 of the gross flux. mEVP sea ice at default numerics, 5 days: books and heat content as closed, no non-finite
  value; one cell with almost no ice cover kept a sliver of ice whose thickness rose to 47 m (not yet cleaned up).

New (experimental, off by default) in the adjoint doors:
- `--reverse compiled --compiled-model regional-moist` on `adjoint-test` and `sensitivity`: the compiled reverse of a
  regional moist step on one card, in binary32. The step is the v841 dynamical core on a limited-area mesh with the
  eight TEMPO scalars transported, then TEMPO v3.2.5 with GFS v17 settings (the woof engine's twin, not hrrrv5's
  RRFS-fork TEMPO), its heating handed to the next step's dynamics. The whole lateral-boundary zone (specified and
  relaxation rows) is held at the driving states of `--case` (a forecast's history files, interpolated in time):
  clamped, with its cotangent zero, which is not MPAS's relaxation. It has no boundary layer, land, radiation or
  convection; it differentiates its own forward, not `woof hex forecast`. `adjoint-test` on it is a
  finite-difference check of the gradient block by block at three perturbation sizes (the model has no
  tangent-linear). On the 30,120-cell 3 km case (15 minutes, dt 20 s, J the mean theta_m of levels 1-20, a 32 GB
  compute capability 12.0 card, 23,860 MiB): rho, rho_theta, rho_w, qv and the whole state agree with finite
  differences to 0.98-1.00 at three sizes along each block's gradient; rho_u reads 0.85 there; the condensate
  0.80-0.90; the hydrometeor numbers are not resolved by that J. Forward 6.9 s, reverse 19.6 s. The door asks for
  about 27,020 MiB of free card memory on that case (the measured peak scaled by cells x levels, plus 10 %) and
  refuses a card with less by name before the model is built (a 16 GB or 24 GB card there); a step that still runs
  out of card memory stops with the door's named error. A second check from
  a separate run of the same start (other measures, smooth random directions as well as gradients) read rho_u 0.98
  along the same J's gradient, the dynamics blocks 0.96-1.03, and the moisture blocks weak: qv 0.80 along the
  gradient of a rho_u-squared measure, the condensate 0.82-0.85 and 1.21-1.23 under two measures; switching the
  lagged heating off made it worse, not better. Weak, by name: the moisture blocks, and rho_u on one start; the
  cause is not found. docs/differentiable/COMPILED-REVERSE.md says what it is and is not, with both checks.
  Without the option nothing changes: on the 30,120-cell 3 km case (REFS 2026-12-07 00Z, hrrrv5, 30 min) the forecast
  writes the same values (941 variables, 310,754,582 values, 0 differ), the compiled route still refuses the
  limited-area mesh with the same text, and the window route's 12 km example row writes the same sensitivity.
- `--inner-physics simplified` (with `--inner-physics-keep radiation,boundary-layer,land`): SIMPLIFIED linearised
  physics for an inner loop, run after TEMPO every step, each scheme a hand-written binary32 forward kernel with its
  exact reverse: a grey broadband radiation, a bulk Louis surface layer with a K-profile boundary layer (implicit
  mixing of theta, qv and the edge wind), and a two-layer force-restore skin and soil temperature on land. These are
  NOT adjoints of RRTMG, MYNN-EDMF, the MYNN surface layer or the RUC land model; the model they make is a different
  forward from the hrrrv5 forecast. `tskin` and `tsoil` join the state (two more adjoint-test blocks and
  sensitivity fields), and `--metric t2m`, `q2m`, `u10`, `v10` come from its 2 m / 10 m diagnostics.
  On the 30,120-cell 3 km case (dt 20 s), with all three on, every state block's gradient agrees with finite
  differences within 10 % except the condensate and the numbers (as on the model alone): J = t2m over 15 minutes,
  whole state 0.993, rho 0.979, rho_theta 0.985, rho_u 0.95, rho_w 1.000, qv 0.90-0.95, tskin and tsoil 1.000;
  over 30 minutes, whole state 0.96. Started cold from the init file, qv reads 0.58-0.65 (weak, documented). With
  the sun up (the same state, its clock moved to local noon) t2m over land reads qv 1.10-1.15 (weak, documented),
  the other blocks 0.94-1.01. The condensate and number gradients are not checked: the reverse gives condensate a
  sensitivity where there is none (the TEMPO twin's derivative at zero condensate). `--inner-physics-keep` with
  land but without radiation is refused by name: its 15-minute gradient left its finite difference (rho_theta
  0.035, qv 0.0002). One coupled step and the 2 m / 10 m diagnostics match centred differences in double to
  1.4e-7 on the real case.
  docs/differentiable/COMPILED-REVERSE.md has the tables, and what the schemes are and are not. Two defects were
  fixed on the way in. The local Richardson number is now smoothed over three interfaces: with each interface's
  own, the reverse grew a two-level theta mode and the 15-minute gradient was 20 to 1,000 times its finite
  difference. The boundary-layer kernels keep the K-profile and the Thomas solvers out of line, because NVRTC 12.9
  miscompiles them inlined.
  Without the option nothing changes. On the same case, the 30-minute hrrrv5 forecast writes the same values (941
  variables, 310,754,582 values, 0 differ). The regional moist model's sensitivity, accumulated in binary64, is the
  same bytes in every field.
- The gfs_v17 adjoint test's per-species transpose pairs take the generated rule for the temperature's reverse and
  tangent (T = theta x exner) in their multi-seed batches, as the single-seed reverse does; they kept a hand chain
  rule.

New (experimental, off by default) in the compiled reverse (`--reverse compiled`):
- `--compiled-dycore-kernels hoisted` on `adjoint-test` and `sensitivity` (engine:
  `run_dycore_uncheckpointed_adjoint(..., dycore_kernels="hoisted")`): faster binary32 reverses of ten kernels of
  the dry dynamical-core step (the theta and w edge fluxes, the vector momentum, the transport edge values and
  finish, the acoustic column sweep and post-sweep w, PV/APVM and the terrain w recovery). Each thread holds 4 or 8
  levels of an edge or cell and adds to its neighbours with atomics; every other kernel keeps its gather reverse.
  With host offload, only the inputs those reverses read are copied to the host. It is the same derivative, not
  byte-equal to the default and not bit-repeatable: adjoint-test judges its repeat by relative difference (bar 1e-4)
  and prints the default reverse's gradient beside it. It needs `--reverse-precision f32` and a gradient type of f32
  (taken when `--ad-grad-prec` is absent) and is refused by name with f64, on several cards and on the window route.
  Measured at 120 km (`x1.40962`, 45 levels, dt 60 s, GFS 2026-12-04 00Z, one 32 GB Blackwell card of compute
  capability 12.0, shared with other work):
  against the default reverse 1.4e-7 to 2.3e-6 by state block; adjoint-test PASS (dots 1.7e-7 and 7.8e-7, repeat
  2.3e-6 relative); over 15 minutes against centred finite differences, the same ratios as the default reverse to
  4 digits in every block; one step's backward 166 ms against 150 ms in the card tape, 5.15 s against 3.20 s in host
  offload with 16.7 GB against 11.3 GB copied to the host; each of the ten kernels 1.16x to 2.02x faster a call.
  At 60 km (`x1.163842`, 55 levels, dt 300 s, 15 minutes, host offload with the snapshots on disk, through the
  engine on the same 32 GB card): against the default reverse 9.4e-7 to 3.7e-5 by state block; against centred
  finite differences the same ratios as the default reverse to 4 digits (rho 0.9974, rho_theta 1.0002, rho_u
  1.0006, all blocks 1.0019 at their best size; moisture 0.92 to 0.93 in both reverses); card peak 10.9 GB; the
  three steps' reverse 1,774 s against 3,342 s. The door still refuses 60 km at 55 levels on a 32 GB card (its
  host-offload price comes from an earlier build). The 3 km regional check waits for the regional compiled model.
  Not shipped: the hoisted reverse of the theta finish (slower than its gather reverse, 1.315 against 1.019 ms a
  call), and three reverses in the source this came from (acoustic rs/ts, acoustic ru, divergence damping) that were
  never dispatched or run there.
- `tools/ad/compiled_reverse_fd_check.py`: the compiled gradient of the sensitivity metric against centred finite
  differences of the forward, state block by state block, at three perturbation sizes, through the step-checkpointed
  reverse. At 120 km over 15 minutes (default reverse), AD/FD at its best size of the three: rho 1.0002, rho_theta
  0.9960, rho_u 0.9973, rho_w 1.0005, all blocks together 1.0011; moisture 0.93 to 1.07 (in the dry step the metric
  barely depends on moisture, and the binary32 forward's rounding dominates its difference). A size whose perturbed
  forward the engine refuses is kept in `fd.json` as a refused row and the other sizes run (on a 120 km start of
  2026-12-08 the forward refuses eps 1e-2 on rho). The tool is in the source package (sdist) and the repository,
  not in the wheel.
- Python calls with no door yet: `freeze_fct_limiter_ad=True` on `run_dycore_uncheckpointed_adjoint`,
  `run_dycore_revolve_adjoint`, `halo_ad.run_multi_rank_dycore_adjoint` and `NativeCompiledAdjointEngine` holds
  the flux-corrected transport limiter fixed in the reverse: the forward is unchanged, the reverse of the transport
  with the limiter's weights as the forward computed them is kept, and no derivative is taken through the limiter's
  bounds and ratios (scale in, scale out, minimum, maximum) in the five FCT gather kernels. It is for windows of
  many steps, where the derivative through those bounds can grow without limit. It needs the gather reverse
  (`use_fast_gather=True`; refused by name without it). With the flag absent the reverse is the one before it.
- Host offload of the compiled reverse (`offload_intermediates=True`), two switches read when the engine opens, so
  every door that opens one takes them from the environment: `WOOF_HEX_AD_DEAD_TAPE_PRUNE=1` (or `dead_tape_prune=True`)
  copies to the host only the primal inputs each gather reverse reads (`PRIMAL_READ_INDICES`, a row for each of the 77
  gather kernels), and `WOOF_HEX_AD_TAPE_ARENA_GIB=G|auto` (or `tape_arena_gib`) keeps those snapshots in one
  card-resident arena of G GiB instead of host memory (`auto`: 55 % of free card memory on a card of 40 GiB or more;
  the run says in one log line why the arena is off). A gather kernel with no row, and a row that leaves out an input
  its reverse reads, stop by the kernel's name; a kernel with no gather reverse keeps every input and is listed in the
  run's info. The reverse kernels are the same ones. Measured on 120 km `x1.40962` (55 levels, 3 steps of 600 s,
  binary64, a 32 GB Blackwell card, 8 Dec 2026): record plus backward 17.88 s a step with both off, 4.19 s with
  pruning, 2.63 s with pruning and an 8 GiB arena; the gradient 0 differing words in every block against both off
  and against the build without the switches; the forward with them off the same bytes. On 60 km `x1.163842` (55
  levels, 3 steps of 300 s, binary32, one 96 GB Blackwell card): 99.5 s a step with both off, 28.9 s with pruning
  (3.4x), the gradient 0 differing words of 99.3 million against both off and against the build without the
  switches. docs/differentiable/COMPILED-REVERSE.md.

New (experimental, off by default) on the compiled reverse's regional moist model (`--reverse compiled
--compiled-model regional-moist`; docs/differentiable/COMPILED-TEMPO.md):
- `--compiled-tempo zero-tape`: the same TEMPO v3.2.5 forward (bit for bit the generated twin's) with a faster
  reverse: a hand-written reverse of the semi-Lagrangian sedimentation in place of its mini-tape (pinned to the
  generated text it was checked against; refused by name on any other), one record a step, binary32 hand-over
  arithmetic and the sedimentation scratch kept between steps. On every column of the 30,120-cell 3 km start
  (RRFS 2026-12-07 00Z, a 24 GB Ada card of compute capability 8.9): 0 forward values differ from the generated
  twin, the reverse is within 3.2e-6 (relative L2) of the generated reverse and is its equal in the dot test against the generated tangent (worst
  field 5.9e-6 for both), and TEMPO's forward and reverse take 46.3 ms a step against 100.9 ms.
- `--compiled-tempo-smooth [Q]`: the derivative of a SMOOTHED TEMPO, not of TEMPO: qc, qr, qi, qs and qg enter TEMPO
  as `q r^3/(1+r^3)`, `r = q/Q` (Q 5e-6 kg/kg by default, qi at least 1e-5), the rest passes it untouched, and the
  theta-change clamp becomes `lim tanh(d/lim)`. It changes the inner model's forward. Its reverse is the
  transpose of the tangent of its own forward (dot test worst 2.2e-6 on the same columns).
- Over a 15-minute window of the regional moist model on that region (a 32 GB Blackwell card of compute capability
  12.0), zero-tape gives the generated gradient (relative L2 at most 9.7e-5 per block) and its reverse takes 10.1 to 10.4 s against 17.4 to 20.1 s. Against
  centred differences of a theta_m mean, both hold for rho, rho_theta, rho_u, qv and condensate scaled as blocks (AD/FD
  0.986 to 1.003 at 1e-3 and 1e-2; condensate 1.05 at 1e-4) and fail for rho_w, the number concentrations and value-by-value random
  perturbations; the smoothing does not change which hold (docs/differentiable/COMPILED-TEMPO.md).
- Either option is refused by name off the regional moist model (the window route, `--dycore-only`). With neither
  option, the model, its forward and its reverse are as before.
- The options together on `--compiled-model regional-moist` (docs/differentiable/COMPILED-REVERSE.md, "The options
  together"): `--compiled-dycore-kernels hoisted` now runs on the regional model's step engine as well (refused by
  name there with `--ad-grad-prec f64`), and `--compiled-tempo` / `--compiled-tempo-smooth` reach the model through
  the door. On the 30,120-cell 3 km case over 15 minutes (45 steps of 20 s, a 32 GB card of compute capability
  12.0): hoisted and zero-tape take the reverse from 15.5 s to 8.9 s (forward 4.9 s and 4.6 s), and from 16.0 s to
  9.4 s with `--inner-physics simplified`; with the simplified physics, hoisted and zero-tape the door's
  finite-difference check passes on theta_m (rho 0.995, rho_theta 0.993, rho_u 0.90, rho_w 1.000, qv 0.99, tskin
  and tsoil 1.000, whole state 0.995) and on t2m (whole state 0.993). Weak, by name: `--compiled-tempo-smooth`,
  whose 15-minute gradient fails on theta_m (rho 0.71 with the simplified physics, 0.39 without; it holds over 5
  minutes), and the door says so on a window longer than 300 s. Under strict numerics the regional model's
  binary32-accumulated reverse parts by up to 1.1e-3 from one reverse to the next (2e-6 under the default fast
  numerics, the same bytes with `--ad-grad-prec f64`); documented, cause not found. With every option off the
  regional model's binary64 sensitivity is the same bytes as before they were joined.
- Fixed with gpuwm 3.0.14: on a card of compute capability 12.0 with CuPy for CUDA 12, 9 of the 24 cases of
  `tests/test_ad_compiled_tempo_fast_gpu.py` failed: NVRTC 12 built woof's generated TEMPO reverse wrong for compute
  capability 12.x (its own tangent's dot test missed by up to 4.0e-3 in theta, the smoothed reverse by up to 3.9e-3
  in qc). woof hex builds its zero-tape module by the engine's compiler rule
  (`tempo325_ad_fast.twin_compile_target`), which gpuwm 3.0.14 carries: compute_89 PTX under NVRTC 12 on compute
  capability 12.x. With gpuwm 3.0.14 on a 32 GB card of compute capability 12.0 with CuPy for CUDA 12 (NVRTC 12.9),
  24 of 24 pass on the real 3 km start and 24 of 24 on the built columns.
- Known issue: with CuPy for CUDA 13 (NVRTC 13.5) on the same card, 23 of 24 pass on the real start: one z_interface
  dot test misses by 1.13e-4 against its 1e-4 bar.

Fixed in an experimental option, off by default:
- `--physics config_tempo_math=mixed` on the `hrrrv5` route (hex's own TEMPO column, v3.0.3 and v3.2.5, with its
  saturation, condensation, snow-moment, gamma, nucleation and reflectivity arithmetic in binary64) wrote NaN in 18 to
  21 % of `refl10cm` on a 3 km forecast, and was refused by name from 0.7.0 on. The binary64 `tempo_pow` went in
  after the fast column's generic mixed-kind `tempo_pow` template, so a call with a binary64 base and a binary32
  exponent (the rain and graupel intercepts of the reflectivity, the snow number) took the template, which then
  called itself without end, and NVRTC deleted the code. The binary64 maths now go in before the template, and the
  option runs again: on a 3 km hrrrv5 region (558,999 cells, 59 levels, GFS 2026-10-31 12Z, 1 h, one 96 GB card)
  0 of 9,523,271,420 values in its 10 history and diagnostic files are not finite, and its reflectivity and
  precipitation maps show the default run's bands. It changes forecast values and has not been compared with
  observations; strict numerics refuses it, and `WOOF_TEMPO_MIXED_PRECISION=1` selects it on this route too. With
  it unset, the default and strict TEMPO kernel sources are byte-identical to before (12 of 12).
  `tests/test_tempo_mixed_refl_gpu.py`. docs/physics-suites.md, "Column arithmetic options".

Known issues:
- On a coupled-ocean run ten lake and Arctic cells keep the skin temperature in the coupled `sst` (Great Bear,
  Great Slave and Balkhash lakes, the north Caspian, a Labrador lake, the Ob/Taz gulf and two Canadian Arctic cells,
  among the inland lake and unmapped sea cells the coupler leaves alone): two small spots near 0 F on the SST map at
  120 km; the rest of the ocean is the coupled ocean's.
- The door prices a coupled-ocean global run as it prices the same run uncoupled, so the ocean's card memory is
  not in the estimate: a 120 km `gfs_v17` run coupled to the 1 degree ocean held 13,674 MiB on the card against
  11,573 MiB predicted plus a 1,539 MiB margin (GFS 2026-12-07 00Z, 1 h). A card with little room beyond the
  estimate can run out of memory on a coupled run.
- In the first 10 minutes of a `tempo_edmf` cold start the 2 m specific humidity dips slightly below zero (down to
  -0.0012 kg/kg) and reflectivity reaches 59 to 67 dBZ in places; both have settled by 1 h (60 km, GFS 2026-12-08
  00Z, 150 s step, history every 5 minutes).
- Whole-globe sea-surface temperature and sea-ice maps (`var:wrf_sst`, `var:wrf_seaice`) show a thin horizontal
  line in the land colour across the Arctic near 80 N, edge to edge, on every mesh size: it is drawn by the
  renderer's land mask, not missing data, and the field on either side of it is the model's; other maps, and
  regional views that do not reach 180 W, are not affected.
- `gfs_v17` runs warm over dry-season afternoon land, in the binary32 default and in the binary64 state
  (`WOOF_HEX_GFS_V17_FAST_DEFAULT=0`) alike: on a 60 km run (x1.163842, 55 levels) from GFS 2026-12-08 12Z, at 16Z the 2 m
  temperature reached 42.5 C at 13.5 S 43.2 W (north-east Brazil), against 38.1 C in NOAA's GFS 4 h forecast from the
  same analysis; at the station cells it read 45.1 C at Teresina (38 C observed) and 42.7 C at Imperatriz (31 C
  observed), and the skin reached 84 C at 16.3 S 43.8 W; the two states agree there to 0.1 K. The latent heat flux
  stays near 20 W/m2 against about 230 W/m2 in NOAA's GFS, because the land model's canopy resistance (the Jarvis
  form, which uses leaf temperature) closes transpiration once the leaf passes about 323 K in the first hour. Measured
  on this case only (docs/gfs-v17.md).
- On cards of compute capability 8.6 and 8.9 (the Ampere and Ada families, the 48 GB class
  among them) the `gfs_v17` derivative commands (`tangent`, `adjoint-test`, `sensitivity`, `param-grad`) stop at the
  TEMPO twin's first record with cudaErrorIllegalAddress and write no numbers (gpuwm 3.0.13, a real 120 km start, a
  24 GB card of compute capability 8.9: 40 of 41 blocks of columns stop); a card of compute capability 12.0 runs
  every cell of the same start. The forecast itself is not
  affected.
- On `--physics-row mpas`, in correct and exact modes alike, the history's `q2` and `qsfc` can be negative over high
  snow and sea ice, as in native MPAS-A v8.4.2 (120 km globe, hours 1 and 2: `q2` below 0 in up to 58 of 40,962
  cells, `qsfc` in up to 423).
- Regional runs label some figures inconsistently: the plan prints a 20 s step where the forecast runs 18 s,
  soundings and maps give different spacing ranges for the same mesh, the map brand omits the init source, a 3 km
  run's event row is tagged `point-937m`, the kernel warm cache prints up to five `warm artifact bypass` warnings,
  and nest maps carry the engine's `WOOF 3.0.13` label; no forecast value is affected.
- On a machine with an empty kernel cache, the first `gfs_v17` run compiles the `gfs_v17` engine kernels that the
  kernel packs do not carry (the SAMF T16 convection modules among them) through NVRTC once, on one host thread,
  while the other ranks wait: about 4.7 minutes (282 s) on an 8-card 60 km run (x1.163842, 55 levels, GFS
  2024-05-21 00Z, one 96 GB card a rank). Later runs on that machine read the cache; no forecast value changes.

The 0.7.5 known issues stand (as 0.7.5 measured them, with gpuwm 3.0.10 or 3.0.11; not measured again on
0.7.6):
- `gefs` starts carry GEFS's cloud water only: cloud ice, rain, snow and graupel start at zero, because GEFS v12 posts
  none of them.
- `icon` starts: the deepest soil layer (1 to 2 m) wets in the first hours (land mean 0.340 to 0.385 over 6 h, 4 Dec
  2026 00Z); the upper three layers move less than 0.001.
- Top soil under snow warms 5 to 10 K in the first hour, from every source, `gfs` included (60 km, GFS 2 Dec 2026
  18Z: 4,364 land cells change more than 5 K in hour 1, nearly all under snow).
- `era5` starts carry ERA5's own snow analysis, which over the Tibetan Plateau puts snow on 89 % of non-glacier land
  above 3,000 m where the GFS analysis has 33 %: at 6 h the 2 m temperature there is up to about 12 K below a `gfs`
  start of the same time (120 km, 27 Nov 2026 00Z; 81 % of land cells within 2 K elsewhere).
- `cfs` starts: CFS's own snow depth is zero or missing on 559,823 donor points that hold snow water; the start gives
  them depth at 100 kg m-3 (2 Dec 2026 18Z).
- The `gfs_v17` adjoint test: every pair passes at 240 km, one step; at two steps and at 120 km some pairs read over
  the bar.

## 0.7.5

Pairs with gpuwm 3.0.10 (the installation minimum). gpuwm 3.0.11 adds the two engine fixes named below; on 3.0.10
everything here runs, with those two gaps.

Default changed: 0.7.4 made `gfs_v17` the plain `woof hex global` default from GFS starts; it is now the default
from every init source that has a `gfs_v17` start, ensembles included (no suite, namelist or physics option named, a
row whose physics names no overrides):
`gfs` (the default source) and `gfs-rrfs` from the GFS analysis itself, and `ifs`, `ifs-0p1`, `ifs-gfs-top`,
`ifs-ens`, `aifs`, `aifs-ifs-soil`, `aifs-ens`, `gefs` (one member or `--members`), `icon`, `cfs`, `gfs-gdex`, `era5`
and `era5-cds` through the shared start builder below. Its first line says so, names what `GPUWM_FWD_SPEED=1` changes
(binary64 to binary32 column physics, faster and with less card memory) and names the mesh's earlier default suite as
the way back. A source with no `gfs_v17` start (the generated `earth2-*` rows, regional sources) and a run with local
time stepping keep the mesh's earlier default suite, and the first line says why. A named suite always wins
(`--forecast-arg=--physics-suite=NAME`). Without `GPUWM_FWD_SPEED=1` the suite needs more card memory than the earlier
default on the same mesh: the plan of a plain 15 km run now asks eight 96 GB cards where it asked four. The other
doors (`forecast`, `regional`, `moving`, `s2s`) are unchanged.

New:
- The `gfs_v17` start from init sources other than GFS: one shared builder (`woof.hex.gfs_v17_builder`). Each source
  is a row in its own file (`woof/hex/gfs_v17_rows/`: `ecmwf.py`, `gefs.py`, `icon.py`, `cfs_gdex.py`, `era5.py`),
  named by the new `gfs_v17_start` column of `init-sources.v1.json`. The builder puts the source's own surface, soil
  and ozone into the two inputs the engine's start reads (a surface file shaped like the GFS surface analysis, and an
  ozone file): fields are remapped by surface type, soil layers go to GFS's four by depth overlap, and soil moisture
  keeps its place between wilting point, field capacity and saturation of the source's land model and of the target
  Noah-MP soil type. For the fields a source does not have it uses only the substitutes its row names (the GFS
  analysis of the start time or up to 6 h before, the suite's ozone climatology, Koren frozen-soil liquid); the start
  stops if a field has neither, and the run's first lines list every substitute used. gfs and gfs-rrfs starts are
  unchanged: same engine command, and a byte-identical start file.
- Starts before 22 Mar 2021 12Z (the first GFS netCDF surface analysis in NOAA's bucket) take GFS's fixed land fields
  and surface diagnostics from the same month, day and hour of the nearest year the bucket holds, with the NSST
  profile cold-started; the first lines name the year. `cfs` reaches back to 2011 and `gfs-gdex` to 2015. Forecasts
  of a year before 2020 need gpuwm 3.0.11 (its CO2 tables for 1957-2019); on 3.0.10 they stop at the first radiation
  step naming the missing table.
- `cfs` and `gfs-gdex` read their own surface and soil, and Zobler soil types (GFS before v16, CFSv2) with Noah's
  soil knots. `icon` fetches ICON's own soil type (time-invariant, `ICONSOIL` in `Vtable.ICON.rw`) so its moisture is
  scaled by TERRA's soil knots.

Changed on variable meshes only:
- `gfs_v17` on variable meshes (docs/gfs-v17.md, "Variable meshes, local time stepping and moving regions"): each
  cell takes the GFS drag row of its own size on a mesh whose spacing varies at least twofold, with an engine that
  carries the per-cell rows (neither gpuwm 3.0.10 nor gpuwm 3.0.11 carries them); with an engine
  without them a variable mesh keeps one row for its mean spacing, as before. A quasi-uniform mesh is unchanged:
  60 km x1.163842 L55, GFS 3 Dec 2026 00Z, 3 h, before and after gave 0 different values of 448,271,016. The
  WOOF-route drag takes the same per-cell rows.

Refused by name (0.7.4 refused every local time stepping and every moving region with gfs_v17):
- `--fullstep-local-timestep` alone (the shadow observer) now runs with gfs_v17; `--local-timestep` stays refused
  (that driver has no gfs_v17 wiring).
- `gfs_v17` under active local time stepping and in moving regions (each message says what runs instead);
  `GPUWM_HEX_GFS_V17_ACTIVE_LTS=1` and `WOOF_HEX_GFS_V17_MOVING=1` run them anyway. The code behind the switches:
  each class reads its own columns of the start; a moving member builds its own `gfs_v17` start, and a move carries
  the GFS physics state by table rows (`woof.hex.moving_gfs_v17`), where fill values and surface-type fields take one
  coherent donor column of the new cell's GFS surface type and are never averaged. The shadow observer
  (`--fullstep-local-timestep` alone) runs and writes the fixed step's history byte for byte.

Fixed (on by default):
- A plain `woof hex global` run from `--source gfs-rrfs` (gfs_v17 by default since 0.7.4) stopped at the start:
  "the gfs_v17 start needs the analysis O3MR; the init receipt names no pgrb2 URL to fetch it from". That source
  fetches the whole pgrb2 with no index, so its O3MR records are already on disk; the start now hands the engine that
  file. A `gfs` start, whose O3MR is fetched by byte range, is unchanged.
- The `gfs_v17` start's analysis-ozone fetch tries each request up to four times on a transient network failure
  (a reset, a timeout, a short read, HTTP 408, 425, 429 or 5xx). A plain 60 km run from `--source gfs` (4 Dec
  2026 00Z) had stopped at its start when one of its 41 ozone range requests was reset.
- `gfs_v17` at 60 km on one 32 GB card with the binary32 state (`GPUWM_FWD_SPEED=1` or `WOOF_GFS_V17_FP32_POOL=1`)
  is refused before the start, naming what it needs free. It had been admitted from runs made before the scalar
  sub-steps of 0.7.4: a plain 6 h run from GFS 4 Dec 2026 00Z sub-stepped its scalars and ran out of memory on
  a 32 GB card twice, at 3.4 h and 4.6 h. The same start ran 6 h on one 96 GB card.
- `gfs_v17` ensembles (`--members`, every source): each member now makes its own `gfs_v17` start (before, every
  member stopped with "none was given"), and members read netCDF variables by name inside a roster (before, every
  member stopped at its first radiation step with "'DatasetOwner' object is not subscriptable").
- A resumed `gfs_v17` run on several ranks continues the GFS-format files' averages, extremes and bucket amounts from
  its rank checkpoints, as one card does (each rank's checkpoint entry now carries its part of the stream). Before,
  they started again at the resume.
- A `gfs_v17` move no longer copies the first old class's GFS physics state into every new class.
- `cfs` inits stopped with HTTP 404 (NCEI posts CFS days late and names its index by era); NOAA's bucket comes first
  and each index name is tried in turn. `gfs-gdex`, and the `gfs` source's archive mirror, reach GDEX through OSDF
  first: data.gdex.ucar.edu sends a certificate chain that did not verify on the hosts tested.
- The `gfs_v17` builder: snow depth always agrees with snow water (depth with no snow water, at snow edges, made a
  snow layer with no ice and a NaN first step), and with `soil_below="gfs-donor"` only the source's part of a layer
  is scaled by soil type (the GFS part was scaled a second time).
- `woof hex doctor` in a build that folds the engine into this package's own distribution called that engine
  "OUTSIDE this release's range, which pip would not have installed" on a plain install (the folded engine carries
  the build's version); it now names the engine as folded, and the separate engine range as not applying to it.

Needs gpuwm 3.0.11 (the 0.7.4 known issue; on 3.0.10 these show as before):
- The `gfs_v17` history's soil (`smois`, `tslb`, `sh2o`) and snow depth follow the model's own land state, and the
  0 h frame shows the start's snow (on 3.0.10 the soil fields hold their start values and the 0 h frame shows the
  init's snow, which the ncep-gfs decode doubles; the model state itself is right on both).

Known issues (every plain run named here ran 6 h at 60 km on 55 levels with 0 non-finite cells; each item is what its
maps and numbers show against a `gfs` start of the same time):
- `gefs` starts carry no cloud: the `gefs` object decodes no hydrometeor records, so the first hour clears and cools
  (land 2 m temperature over the first hour -0.54 K, against -0.25 K from the `gfs` start of 4 Dec 2026 00Z).
- `icon` starts: the deepest soil layer (1 to 2 m) wets in the first hours (land mean 0.340 to 0.385 over 6 h, 4 Dec
  2026 00Z), towards the start's equilibrium moisture; the upper three layers move less than 0.001.
- `ifs` and `aifs` starts: the `gfs_v17` history's `icec` shows the init's sea ice, 1 wherever the source's skin over
  water is below 271 K; the `gfs_v17` physics runs on GFS's ice concentration.
- Top soil under snow warms 5 to 10 K in the first hour, from every source, `gfs` included (60 km, GFS 2 Dec 2026
  18Z: 4,364 land cells change more than 5 K in hour 1, nearly all under snow).
- `era5` starts: glacier points carry ERA5's own snow water (up to 4,984 kg m-2 above the `gfs` start's at 6 h on 126
  cells; `ifs` 8 cells, `icon` 2), and at 6 h the 2 m temperature differs from a `gfs` start by up to about 8 to 10 K
  over the Tibetan Plateau and under 2 K nearly everywhere else (27 Nov 2026 00Z).
- `cfs` starts: CFS's own snow depth is zero or missing on 559,823 donor points that hold snow water; the start gives
  them depth at 100 kg m-3 (2 Dec 2026 18Z).
- `gfs_v17` on variable meshes takes one drag row for the mesh's mean spacing with gpuwm 3.0.10 and 3.0.11 (above).
- `gfs_v17` with `--local-timestep` or active local time stepping, and in moving regions, is refused by name (above).
- The 0.7.4 known issue of the `gfs_v17` adjoint stands unchanged: every pair passes at 240 km, one step; at two
  steps and at 120 km some pairs read over the bar.

## 0.7.4

Pairs with gpuwm 3.0.10 (the installation minimum). A run that names no new option takes the 0.7.3 path apart from
the fixes listed under "Fixed". With the installation minimum at gpuwm 3.0.10, whose binary32 `gfs_v17` host has no
shape list of its own, the lift 0.7.3 added for gpuwm 3.0.9
(`woof.hex.turbo_controls.lift_engine_fwd_speed_shape_list`) changes nothing on a supported install.

Default changed: a plain `woof hex global` run from a GFS start (`--source gfs`, the default source) runs the
`gfs_v17` suite (GFS v17 physics), and its first line says so. A plain run names no suite,
namelist or physics option, takes a row whose physics names no overrides and is not an ensemble. From any other
source a plain run keeps the mesh's earlier default suite and its first line says why (gfs_v17's start reads the GFS
pgrb2 file, its index and the sfcanl surface analysis; `gfs-rrfs` gives the pgrb2 file whole, with no index, so it keeps
the earlier default too). A named suite always wins:
`--forecast-arg=--physics-suite=NAME`. Without `GPUWM_FWD_SPEED=1` the suite's column physics runs in binary64, which
needs more card memory than the earlier default on the same mesh. The other doors are unchanged.

Refusals that named no breakage, removed. Each case below ran into a refusal in 0.7.3; it now runs, with one line
where what it does was not measured. Runs that were admitted before take the same path as before.
- `woof hex forecast` on an MPAS mesh of the user's own (MPAS-Tools, JIGSAW, NCAR x1/x5 meshes, a centre's grid): a mesh that is
  not a registered row is described from its grid, static and init files and bound like any row.
- A registered mesh with a rebuilt grid or static (own init_atmosphere, other geography, a netCDF rewrite), and a
  regional row on a re-cut grid: the byte and bdyMask digests are recorded, not refused. A file that is not readable
  netCDF is still refused by name.
- `woof hex regional`: the contract deck no longer runs in front of the forecast (`--stage contract` runs it on
  request, and its failure is a line); a physics namelist `config_dt` other than the row step runs with one line.
- `--init-source` defaults to the init file's path.
- A cull whose parent has no row runs; the missing lineage is printed.
- Compiled adjoint (`--reverse compiled`) on any card and any mesh size; the host offload above 60,000 cells is priced
  on the card in hand; the orographic-drag parameter evaluator runs off sm_120; a `sas_pgcon` tangent runs (it is
  zero).
- Derivative doors: a card that can load an image runs it (CUDA binary compatibility, not string equality); images
  rebuilt for the card or toolchain in hand run with their digest recorded; sm_90 rows and doors outside the measured list, meshes
  above the largest window class, the coarse gradient route off its shown targets, rank splits above 8 cards and the
  live tape above 2,000,000 nodes run with one line each; the 3 km limited-area class needs 13,312 MiB (it was an
  unsourced 16,384); limited-area gradient maps are no longer silently coarsened. A window longer than one
  measured failing on such a card is still refused for the gradient doors (adjoint-test runs it).
- `param-grad --gradient-mesh NAME` runs on the companion mesh itself, labelled as the companion model's number.
- `--hrrrv5-rules experimental` runs on whole windows, with its measured dot-test drift printed.
- The fast gfs_v17 adjoint runs on `adjoint-test` (sensitivity and param-grad still refuse it).
- TEMPO over an WOOF-route suite at an explicit `--dt` above 150 s runs sub-stepped; the 150 s default stays.
- Decimal timesteps (7.2, 4.8, 3.6, 2.4, 1.8 s: MPAS's 6 s per km below 2 km) run: the step clocks allow a few ulps.
- The advective Courant estimate (an assumed 125 m/s wind) is a line; the acoustic bound still refuses.
- Meshes whose worst dvEdge/dcEdge is between 1e-3 and 0.02 run with one line.
- Ensembles: members per card and roster size have no upper bound; past the co-tenancy table the priced memory
  decides; S2S takes any member count; LTS members, per-member physics and mixed-card grants are packed on the
  measured peak plus margin.
- MPAS device admission: a price from no measured row is a line, not a refusal; co-tenant ranks take
  `--memory-margin`, and their fixed per-rank term is no longer scaled by levels.
- Local time stepping on a forked dycore row (RRFS) runs with one line; LTS stage counts follow the schedule, so
  RRFS's four acoustic sub-steps run.
- Chemistry on a limited-area mesh runs on both routes: the scalar rows past the boundary series (the chemistry
  tracers) take zero (clean-air) inflow in the specified and relaxation zones; a plume entering from outside the
  domain is not represented.
- An init made by the other RRFS producer pin runs with one line (strict numerics still refuses it).
- WSM6, Thompson and aerosol Thompson take any number of levels (the 256 cap was a capacity).
- An engine whose radiation helper files are no measured set runs its published radiation path; any CUDA glacier
  label is accepted; YSU's shared math header digest is recorded; HAILCAST runs kernels that are no compared set as
  the generation its launcher takes.
- Installing beside any gpuwm 3.x: the range is `gpuwm>=3.0.10,<4`. No hex-side NVRTC or numcodecs ceiling.
- Warm starts and cycles with SST and sea-ice update on.
- Fast acoustic on regional multi-card runs and above 127 levels (both fell back to the slow path without a word).
- `--horiz-mixing 2d_fixed` (zero coefficients) runs as no mixing, with one line.
- TC diagnostics on a regional cold start; TC member runs for inland, coastal or weak storms (only no low at all
  refuses); TC surface exchange under local time stepping.
- gfs_v17 on a limited-area mesh over several cards runs with one line.
- Mesh planning: `--card` prices four more card models from their published properties (derived); zones finer than 50 m, backgrounds coarser
  than 480 km and outlines to 90 degrees build with one line; the transition-band pre-check is skipped with its reason
  when the dry run cannot decide it (the build applies it).
- Swaths above the policy's cell ceiling are planned and priced on the granted card.
- Topology placement above 8 cards keeps rank order; the partitioned two-card tool admits any architecture NVRTC
  compiles for.
- No caps on verification receipt size, SPPT scales, kernel-pack entries or ERA5 chunk size; a speculative class with
  no measured finest edge runs; the full-step LTS observer's driver-source pin is a line; the moving-region height
  remap's 128 eps roundoff bounds are a line up to 2^15 times them (a corrupted map still refuses).
Kept, with the failure named: tangent and param-grad split across cards (they have no gather of rank outputs; only
sensitivity does). Kept: a pinned timestep that does not divide the radiation interval (the engine's own integer
cadence counter, woof.core.mpas_column_batch, refuses it after the card is reserved). Kept: the sm_120 pin of the
FTZ, dual-run and x1 proof harnesses, which refuses only parts newer than sm_120: those files' bytes are held by
recorded evidence (dual-run capsules, FTZ transcripts, FROZEN_TOOL_SHA256, EXPECTED_RUNNER_SHA256), so editing them
would void that evidence (tests/test_arch_admission.py names the four).

Experimental, opt-in (off by default):
- `--ocean-mode coupled` on `forecast` (and `woof.hex.ocean_coupled.forecast`) couples hex to gpuwm-global's dynamic ocean (`pip install "gpuwm-hex[ocean]"`): the 1440 x 1080 x 75 tripolar ocean at its 900 s step, or the 1 degree ocean, every 900 s, on the atmosphere's card or on `--coupled-ocean-device K`. The exchange is gpuwm-global's conservative remap (hex is its `mpas_voronoi` row; the ocean's wet mask is the one coastline; only hex's open-sea cells exchange). Every window prints and asserts the books: heat and water handed over against taken, below 1e-12 relative. Sea ice stays hex's (held cover); restoring is off in the coupled ocean; the WOOF-physics route only (the MPAS route refuses it by name); one rank for the atmosphere. Off by default: nothing of it is imported without the flag. Doc: `docs/coupled-ocean.md`. Heat and fresh water are remapped with the coastline spread (the difference between hex's own cell areas and their overlap with ocean water spread evenly over the wet ocean, ArWen Global's rule), so the books close on what hex itself lost and the ocean takes all of it; the spread's size is printed every window. A mesh that does not cover the ocean (a regional mesh) is refused by name. Needs gpuwm-global 0.5.0 or later, whose exchange carries the spread (`Exchange(atm_area_m2=)`); an older one is refused by name.
- `--hrrrv5-rules experimental` runs every window on the double-precision cloud tangent (`latest/img/ti2.tlf.cubin`,
  the 120 km rows' own, already in the row file every door fetches) in place of the 3 km and 12 km rows' float32
  tangent, the one the 0.7.0 3 km window with the switch failed the drift bar on (8 of 8 directions one-signed).
  Where the 3 km storm box runs a `--cloud-derivative` rule (gated, number: the default), the switch runs that
  rule's own double-precision tangent (its `tlfd64` image, in the same pinned file) in place of its float32 one.
  `adjoint-test --hrrrv5-rules experimental` prints the verdict on every hrrrv5 row; `tangent`, `sensitivity`,
  `param-grad` and `SensitivitySession` print one line on a row whose table entry names no passing `adjoint-test`
  with it, and refuse by name a row whose entry names a failing one. The 3 km storm box's row names its pass: on a
  96 GB card, 3 steps, 8 directions, the whole-state dot read 2.4e-09 relative (+0.02 roundings, bar 4).
- `--cumulus cu_grell_freitas` runs on the adjoint doors: the Grell-Freitas derivative (the five kernels of
  `gf_mpas_v842`, generated from the forward's own source) is built into a copy of the 3 km storm box's kernel set
  with those five rows added, a pinned download of its own (release `ad-assets-v0.7.4`), which the 3 km storm box and
  its 12 km cut run in place of their own set when the word is given. `adjoint-test` runs it and prints the verdict;
  `tangent`, `sensitivity` and `param-grad` print one line on a row with no passing `adjoint-test` with it; any
  other row refuses it by name. Known limit: on the 12 km cut (2024-05-21 15Z, 15 steps, a 96 GB card) the recording
  with it stops after about 12 minutes with "pair cannot seal" (432 kernel arguments unresolved); no run with it has
  passed yet on either row.
- `adjoint-test` and `sensitivity --reverse compiled --cards A,B,...` run the dry dynamical core step as one rank on
  each card through the multi-rank halo adjoint (`woof.hex.ad.compiled.halo_ad`), with the one-card door's tests plus
  the halo transpose test; each rank's memory share is priced and each card's architecture is named against
  `ARCHS_CHECKED`. `--ad-grad-prec` with more than one card is refused by name. One card runs as before. On a 120 km
  start (a 24 GB card of compute capability 8.9, two ranks on one card) its tangent and adjoint dots equal the direct `halo_ad` calls to the float
  (dot 1.385e-15, halo transpose 1.393e-15); on a 96 GB card of compute capability 12.0, dot 4.8e-14.
- `param-grad --reverse compiled` gives the gradients of stated scalars of one call of the MYNN surface layer, GSL
  orographic drag, GFS SAS and UGWP non-orographic drag on a real start's columns to ten scheme constants
  (`woof.hex.ad.compiled.param_ad`); `--knobs`, `--columns`, `--reverse-precision`, `--check`. `sas_pgcon`, asked for,
  is one line (no released output depends on it); the orographic constants off sm_120 run with one line. The default
  `--reverse window` is unchanged.
- Compiled reverse records: sm_89 in `ARCHS_CHECKED` (a 24 GB card, 120 km, host offload: f64 worst dot 1.604e-14, f32
  1.104e-05, repeat 0 B, zero 0) and the 210,178-cell variable 60-15 km mesh in `SIZES_CHECKED` (a whole-step door
  run in card tape on a 96 GB sm_120 card, 55 levels, dt 90 s: f64 worst dot 2.54e-15, card peak 61.4 GiB).
- One regional or large-eddy forecast across the cards of one host: `--devices 0,1` on `woof hex regional` and
  `woof hex forecast` (the same option as `--samehost-devices`). The forecast door now builds the partition itself, so
  no layout file is needed. Each named card is checked against its free memory before any CUDA context opens; a
  domain that does not fit is refused by name with the card, its free memory and the number of cards it needs.
  Two-process regional `hrrrv5` runs on 80 GB cards are priced from measured ranks.
- The MPAS physics route supports `3d_smagorinsky` and `prognostic_1.5_order` on ranks of one host. With varying
  surface fluxes, each rank sends the owned fluxes for the columns shared with its neighbors. It also sends the owner
  eddy viscosities and the completed mixing tendencies.
- `--samehost-partition balanced-halo` chooses among work-balanced layouts by halo size, and
  `--samehost-column-cost-model tempo-start` weights the cut by the microphysics work in the start state. Without
  these options the layouts are byte-identical to 0.7.1.
- `WOOF_HEX_CACHE_BOUNDARY_FORCING_INDICES=1` reuses the regional boundary-forcing indices on split runs.
- `GPUWM_HEX_PHASE_MEMORY_PEAK=1` reports the highest sampled CUDA memory reading and the live and idle CuPy pool
  sizes at that sample in each forecast rank's receipt.
- Regional speed switches, each off by default and with no speed claim in this release: `GPUWM_HEX_MYNN_CADENCE_SECONDS=N`
  (MYNN called every N seconds instead of every step; fields change), `WOOF_HEX_FAST_REGIONAL_ACOUSTIC=1` (a
  regional acoustic path for an untaped one-card step), `GPUWM_HEX_MYNN_HRRRV5_COLUMNS=1` (a MYNN kernel specialized
  to the `hrrrv5` columns), `GPUWM_HEX_INLINE_SCRUB=1` (regional host and word-copy fast paths),
  `WOOF_HEX_ASYNC_CHECKPOINT=1` and `WOOF_HEX_ASYNC_OUTPUT_CHECKS=1` (checkpoint writes and output checks
  on a worker thread).
- `WOOF_HEX_HALO_STATIC_TEMPLATE=1`: each halo round layout's pack and unpack table is uploaded once and the fields'
  addresses are passed at launch, so rotating scratch buffers no longer miss the address-keyed cache. The same bytes
  move.
- `WOOF_HEX_FAST_TR_OVERLAP=1`, with `GPUWM_FWD_SPEED=1` on several cards: the first limiter pass's old-level source
  and min/max run while the stage-3 scalar exchange is in flight, and the stage-3 flux sums while the state exchange is
  in flight. The same kernels on the same inputs.
- `WOOF_HEX_MOVING_BUDGET_GPU=1` computes the moving-region balance's column budget dot products on the card instead
  of with NumPy. The sums are taken in a different order, so the balanced state is not word-identical to the default.
- `woof hex forecast --preflight --no-card` reads a start on a host with no card and leaves the card's questions to
  the host that runs the forecast (exit 0 when the start reads).
- The start gradient of a split window read as one gradient. A start field's gradient is every copy of the field
  summed, plus on one card the start cell winds folded into dJ/du; `python -m woof.hex.ad.start_gradient compare`
  reads a one-card and a split window field by field, and `sensitivity --keep-gradient` writes one card's u.npy by
  the same rule. `python -m woof.hex.ad.rank_map` writes a split recording's rank maps from the recording's own
  boundary record. `adjoint-test` stays on one card.
- Segmented checkpointed window training (`woof.hex.torch_bridge.segmented`): a long window trained as segments, one
  segment's tape on the card at a time, the gradient equal to the whole window's to rounding. The torch bridge
  imports without PyTorch.
- The surface-flux slot (`WOOF_HEX_SURFACE_FLUX_TABLE`), the exact derivative overlay of the binary32 upper damping,
  `--cloud-derivative number-taped` on the 3 km storm row and `--boundary-layer training-live` on generated hrrrv5
  rows.
- `--ad-grad-prec {f64,f32,auto}` on `adjoint-test` and `sensitivity` with `--reverse compiled` (before, the compiled
  route read the word but no parser registered it). f64 stays the default; without `--reverse compiled` the word is
  refused by name. The compiled doors write the gradient type, as asked and as resolved, into `receipt.json`.
- `--branch-judge` on `adjoint-test` and `param-grad --suite gfs_v17`. Each comparison forward also records its
  discrete branch choices (convection top and trigger, boundary-layer and surface switches, microphysics branches, the
  transport limiter's floors); where the +h and -h forwards switch branches in some columns the check is also judged
  on the columns that kept theirs, at most 5 per cent of the region set aside, each set-aside column named in the
  receipt. A result offered that way reads `AGREES ON N OF M COLUMNS`; multipliers that set aside different columns
  are judged again on the columns common to all. `tangent` and `sensitivity` refuse the word by name. Without it the
  four doors run as in 0.7.2.
- Experimental, opt-in: training a correction through the native forecast (docs/differentiable/TRAINING.md).
  `python -m woof.hex.torch_bridge.training.train_case` takes the gradient of a METAR 2 m temperature and dewpoint
  loss with respect to the surface-flux correction's weights through a recorded window, after replaying every
  boundary against the forecast; `smooth_step`, `ordinary_step`, `check_direction`, `bowen` and the other modules
  of `woof.hex.torch_bridge.training` propose, judge and check updates. The forecast door's `--training-smooth
  capture|replay --training-decisions DIR` (and `--training-cloud-onset hold-radius`) fix the cloud decisions of a
  training trajectory; `--tempo-image f08-active` on the derivative doors runs live boundary-layer cloud inputs.
  `python -m woof.hex.torch_bridge.column_tendency encode --steps N` writes a trained column-tendency checkpoint for
  `WOOF_HEX_EXTERNAL_TENDENCY`. Without these options and modules every forecast and derivative command runs as
  in 0.7.1. Fitting new column-tendency weights (`native_column_gradient`) is refused by name in this release: it
  needs a change to ad/external_tendency.py, one of the files gpuwm 3.0.9 pins.
- Experimental, opt-in: `WOOF_HEX_PREPARE_OVERLAP=1` starts the background kernel compiles before the physics
  init step on every run, so they overlap (unset, this happens in fast mode only, as in 0.7.1; `0` keeps 0.7.0's
  order). It reorders work only.

Fixed (on by default):
- `mesh:` maps of a global mesh, drawn on a whole-globe map, were coloured only in a band around the equator.
  Toward the poles they showed only dark cell outlines. The map stretches each cell east-west toward the poles, so
  those cells were wide enough to be outlined while still too short to show any colour under the outline. A cell
  is now outlined only when its smaller side has room for it. The renderer (`rw_wrfbatch`, with `rw_hex_points`
  and `rw_wxtiles` built from the same source) is now at release `engine-bridges-v0.7.4`.
- `tree/ad/phys/mynn/build_v611.sh` looked for the sources one folder too high (`tree/tree/src`) and stopped with
  "No module named 'hexcore'" before generating anything; it now takes the repository root.
- `mesh-plan`, `regional` and `add-nest` plans on the WOOF-ArWen route now ask at least the card memory the forecast door
  asks for the suite: on one card the door's one-card price, on several the price of the card holding the largest rank.
  Before, a `gfs_v17` plan was priced from the route's other suites only, so it could pick a card the door then refused.
- A checkpoint seal now returns the card blocks its downloads left idle in the memory pool before the next step.
  The 180 m Kentucky LES (1,379,066 cells x 59 levels, one 180 GB card) ran out of card memory on the first step after
  its hourly full-state checkpoint, with the pool holding 189.1 GB against an estimate of 173,535 MiB. Not yet
  re-run at that size.
- `--physics-suite arwen_mpas_column --physics-backend mynn_ruc_gsl_column` could not run: with no suite profile
  the door said the run reads no drag statistics and refused `--orographic-statistics` as unread, while the
  backend, given none, refused to run its GSL drag on zeros. The door now reads the statistics the backend's own
  profile row names, and finds or builds `<mesh>.ugwp_oro_data.nc` beside `--grid` as for every GSL-drag run.
- The adjoint with host offload of its inputs (`WOOF_HEX_GFS_V17_OFFLOAD=1`) grew on the card every round: each
  reverse restored the mesh connectivity at a new device pointer, so the transpose cache, keyed by pointer, built
  and kept a new table set each time (+25 MiB per adjoint at 240 km; at 120 km memory grew about 380 MiB per
  adjoint). The cache now keys on the arrays' bytes, so a restored copy finds the tables of the first.
- `--reverse compiled` in host offload (chosen where the card tape does not fit, such as 120 km on a 24 GB card)
  stopped in its first gather reverse with `AttributeError: '_BufToken' object has no attribute 'device'`.
- The SAS parameter evaluator compiles against gpuwm 3.0.9 and later (`identifier "sas_real" is undefined`).
- The SAS parameter evaluator's column workspace has the installed SAS's slot count (56 from gpuwm 3.0.8; it was 54,
  so its kernels wrote past it, and its reverse failed its checks: joint dot rel 1.45 at 120 km). With it the SAS
  constants pass `--check` against gpuwm 3.0.9 (120 km, all 40,962 columns, sm_120: joint dot rel 5.7e-14).
- The compiled gather reverses keep their loaded functions per card: keyed by name only, the second card of a
  multi-rank reverse in one process launched the first card's function.
- Fast mode (`GPUWM_FWD_SPEED=1`) was admitted on a card's memory priced as default numerics. On the 3 km regional
  hrrrv5 route it holds about 1.45 times as much (four cards: 43.0 to 43.8 GB a card against 30.2 to 30.7), so a
  558,999-cell 1100 km mesh was admitted on one 96 GB card and ran out of memory. Both memory gates now price fast
  mode from a measured row per route, suite and configuration (`device_admission.FWD_SPEED_MEMORY_ROWS`); a shape
  with no row is priced as before.
- The regional contract deck (`woof hex regional --stage contract`, and the cycle's deck) started eight deck
  processes on one card whatever their size, so a CONUS 3 km cull (2,295,995 cells) ran out of a 96 GB card's
  memory. It now runs the first deck alone, prices the others by the memory it held against the card's free
  memory, and runs a deck that still runs out of memory beside others again alone. `--workers N` keeps a fixed
  count.
- Global runs on one card move their scalars in sub-steps when a model step's scalar vertical Courant number passes 1
  (MPAS-A's split transport takes the whole step at once, and its limiter is monotone only at or under 1). A step at
  or under 1 is unchanged.
  One card, the global route; `WOOF_HEX_SCALAR_SUBSTEP=0` turns it off. docs/gfs-v17.md.
- A run on several hosts (`--hosts`) now prices each host's cards on the ranks that host runs. The memory admission
  took each host's ranks in rank order, but the run places ranks on hosts by the halo plan (`plan_ranks`), which is
  not rank order, so a host could be admitted on ranks it does not run; and a host joined over ssh was priced as
  host 0. Four hosts of eight cards (32 ranks) are pinned by `tests/test_multihost_four_hosts.py`.
- A checkpoint seal no longer holds the model's pools twice. Each seal copied every pool on the card into host
  memory that nothing else uses, and that memory stayed held for the rest of the run, as did the freed seal copies.
  A seal now reads the card's values straight into its own copy and gives the memory back once the seal is written.
  The sealed values are unchanged.
- Regional rim winds: the regional transfer's mass-continuity projection rewrote the prescribed edges at the cut,
  which gave spikes in the forced rim. It now acts on unforced interior edges only. On a 21,759-cell, 59-level, 180 m
  HRRR replay the rim wind's 99th percentile and maximum went from 18.75 and 27.91 m/s to 5.17 and 6.67 m/s, the rim
  equal to the direct parent transfer, dry-mass error 3.2e-11.
- Regional memory, with no change to any field: in allocation replays the TEMPO phase workspace went from 3.36 to
  0.84 GB and the MYNN-EDMF arena from 2,146 to 537 MB, and at 1,445,511 x 59 the start-up upload, history packing and
  checkpoint publication staging from 2,928, 651 and 325 MiB to 11, 16 and 0 MiB. Physics sources are built at their
  padded stride, which removes the 4,230,978,048-byte allocation that stopped a 1,379,066-cell start.
- The regional door keeps the row's own suite when `--forecast-arg` sets MPAS namelist options or the MPAS backend
  without naming a suite (0.7.1's first known issue: the forecast ran the forecast door's default suite and the
  large-eddy closure stopped at startup). A large-eddy dynamics argument keeps that suite and adds the boundary-layer,
  convection and drag schemes off unless the caller named them. MPAS physics with large-eddy closures: the LES and
  scalar mixing settings now work under `--physics`, and an explicit `mpasphys` backend keeps MPAS cold
  initialization through the regional door.
- After initialization the regional door stamps its generated mesh rows with the start file's `nVertLevels` and
  `nSoilLevels` (59 and 9 for `hrrrv5`) instead of the generator's 55 and 4, so the WOOF-ArWen route no longer stops on
  `rho shape (59, N) != (55, N)`. An init without the two dimensions is refused by name.
- RUC soil levels: the forecast door sets a suite row's soil width from its land surface before the mesh bind compares
  it, so a nine-level row binds `mynn_ruc_gsl_column` (before, it was refused with "column physics requires 4", and a
  four-level row stopped at host preparation). A limited-area row with four soil levels is refused for
  `mynn_ruc_gsl_column` before any file is read or CUDA opens, naming the nine-soil producer row as the remedy.
- A region cut from a kept `hrrrv5` run with `woof hex regional --parent-*` takes the parent start's vertical grid
  (L59 to 25,878.7 m) and its nine soil layers: before, the child took the row's L55 / 30 km capsule and four soil
  layers, and the init stage stopped. `--vertical-spec` is accepted with a producer suite when a parent is given.
- A `hrrrv5` region cut from a kept hex run (`woof hex regional --parent-*`) could not start: its start is the
  parent state moved onto the nest, which carries no `landusef`, `soilf` or `lai12m`, and the forecast refused it
  ("start files must carry the Registry dimensions nlcat ... nscat"). The producer's own static is now built on the
  nest grid and the fields the suite reads are added to the start (6 s for 205,292 cells).
- A nest whose parent was only a little wider than itself stopped at its boundary stage: the parent cut around the
  nest (a 120 km cap plus seven rings) reached the regional parent's outermost ring. The cut is a speed-up only; the
  boundaries are now remapped from the whole parent there, as with `--parent-subset off`.
- The conservative remap refused a 180 m nest at its start ("declared spherical areas differ beyond FP32 metric
  rounding: 9.77e-07"): the double-precision area of a 143 m cell is not exact to FP32 rounding. The bound is now
  the larger of FP32 rounding and eight double-precision units over the smallest cell's solid angle; kilometre
  meshes keep the FP32 bound.
- The rank gates of a same-host run passed the fast-mode shape gate a bare request, so every same-host regional
  `hrrrv5` run was classified as "suite=unspecified, domain=global, levels=-1" (in 0.7.1 that refused fast
  numerics on two cards). The gate now reads the suite, init and boundary from the run's arguments.
- Two-card regional `hrrrv5` ranks on 96 GB compute-capability-12.0 cards are priced from a measured row (three runs,
  138,269 to 371,985 local columns per card); the global row priced them 30-38 % above what the cards held and refused
  regional domains two cards hold. Outside the measured range the general rows still price the rank.
- The start-up peer-to-peer byte check wrote its test words on a different stream from the copy it checked, so it
  could report wrong words and turn card-to-card halos off on a working link. The writes are now ordered on the copy
  stream.
- Multi-card halo rounds refuse, by name, two fields whose storage overlaps so that a halo received into one would
  land on the other's owned values (before, such a round overwrote them: 1,024 of 1,024 owned words on each of two
  ranks in the audit case). Rank-process (shared memory) and NCCL halo transports hold a round's buffers and fields
  from before its first copy is queued, and a failed transport waits for its copy streams before it releases pinned
  host memory or the round's buffers. The halo descriptor cache of a round with more than 16 fields is keyed on the
  packet layout as well as the field addresses.
- `gfs_v17` on several ranks writes the GFS-format files: every rank folds its own cells and the forecast process
  writes one `gfs-sfcf.<valid>.nc` beside each history frame, as a one-card run does (before, a run on several ranks
  wrote none). A resumed run on several ranks starts the files' averages, extremes and bucket amounts again at the
  resume. A fault in the gather or the writer stops the stream with its reason, never the forecast.
- Native `hrrrv5` and other MPAS-suite forecasts use `--radiation-seconds` for both longwave and shortwave radiation.
  A different interval given in the same command or namelist is refused by name.
- `--convection` on the MPAS suite route was accepted and not read (the receipt said `config_convection_scheme =
  'off'`). An explicit `--convection` now becomes `config_convection_scheme` (`gf` is `cu_grell_freitas`, `ntiedtke`
  is `cu_ntiedtke`); `auto` keeps the suite's choice; a different `--physics config_convection_scheme` beside it is
  refused by name.
- HRRR starts on RUC-land suites carry HRRR's live land from the start hour's surface file: green cover, canopy water,
  and snow water with its depth as one pair, the depth held in RUC's density range. Before, the start kept its init's
  snow water at 200 kg m-3, half HRRR's depth (16 Jan 2024 12Z over Iowa: 2 m temperature +2.2 K at +1 h where HRRR
  held -0.9 K), and at snow edges the pair read up to 1.8e10 kg m-3 and RUC's first step stopped. The door prints
  `LAND SOURCE` and writes `land_source` in its receipt. `WOOF_HEX_HRRR_SURFACE`: `carry` (unset), `table` (the
  init's own land), `rrfs` (RRFS's whole land; a failure stops).
- GF-Li's mid-level plume was switched on or off for every column by the spacing of the first cell of each rank's
  partition. Correct mode (the default) gives each column the decision of its own spacing (fork correction `GL1`;
  `--physics-correct-skip GL1` turns it off). Exact mode and a mesh whose cells are all on one side of 4.5 km run the
  single native launch as before.
- A Hex with Regional nest (`add-nest`) was forced every hour whatever its parent wrote, so a storm moving along the
  nest's edge showed a 40-55 dBZ band in its edge rows. Its boundaries now come at the parent's history spacing;
  `--cadence-minutes` or `--cadence-hours` picks a coarser whole multiple.
- A RUC soil replay took the start time of the last cycle initialised on the same mesh, and the forecast then refused
  its own start. The replay keeps its source init's start time.
- The queued observation scorer, still fetching observations after its run ended, wrote into the run folder after
  the folder was removed, and the next forecast into that folder stopped on "output root must be absent". The scorer
  now stops and writes nothing when its run folder was removed or replaced.
- `--preflight` on a host whose card is missing or too small stopped before the start was read. The card's questions
  are now reported beside the start's, and the driver's read of the start always runs.
- `woof hex regional` with `hrrrv5` samples the 15-arc-second land-use grid more densely on meshes finer than the
  data. At 250 m, the old sampling left cells without land-use fractions and the forecast stopped at the first RUC
  step.
- The default host-preparation cache evicts old entries before a write and keeps at least 10 GiB or 10% of its
  filesystem free, whichever is larger. `WOOF_HEX_PREP_CACHE_MAX_GB` still sets an explicit cache policy.
- Same-host rank threads stage the namelist and the stream inputs whole (write and rename): a thread that found the
  file while another was still copying it read a short file and refused it as different.
- WOOF-ArWen route step receipts: the phase-one provenance and source manifest named one fixed engine commit and its
  source hashes whatever engine ran. They are now hashed from the woof tree the process imports.
- An init stage run again (it reuses the products it downloaded the first time) wrote a receipt with no index
  address for the GFS pgrb2 file, so a `gfs_v17` start from it stopped with "the init receipt names no pgrb2 URL"
  before fetching the analysis ozone. A reused or staged product now records the addresses its plan names.
- `gfs_v17` with `GPUWM_FWD_SPEED=1` or `WOOF_HEX_FAST_IO=1`: the GFS-format (`gfs-sfcf`) writer's prefetch
  handed the history encoder each field on cells with the wrong transposed flag, and each binary64 field from a
  copy, so the encoder dropped every prefetched job and queued it again. Once a frame had more fields than the
  encoder's window (3 per worker) the writer stopped: on a 24-core host a 60 km run stopped at hour 1 with the
  hour-0 file never closed. The prefetch now hands over the buffer the writer writes.
- The engine seam record (the sha256 of the 16 woof files the ArWen physics route reads) is measured again on
  published gpuwm 3.0.9, whose seam bytes gpuwm 3.0.10 carries unchanged (`tools/repin_source_tables.py`,
  `verification/engine-verdicts/repin-309-20261204.json`). 12 of the 16 had not been recorded again since 2.9.7, so a
  seam check of an installed 3.0.x engine named them as moved.
- `woof hex doctor` on a fresh install exited 1 because the mesh-static geography was not yet fetched. The absent
  archive is now reported as the first-run step with its command (`woof fetch-geog --datasets mesh`) and does not set
  the exit code; a dataset folder present without its index (an interrupted extraction) is still a required gap.
- Moving regions: on the CPU remap path a source column with 256 layers took the surface interface value for its top
  samples (a uint8 layer index wrapped); on CUDA a remap's target-area copy could be read by a product on another
  stream before its upload finished. Both are fixed. `woof hex moving check` now fails, with reasons in the receipt,
  on evidence it cannot grade (negative, non-finite or overflowing peaks, a missing arm, a short window, move budgets
  with missing or repeated timestamps, a substituted tracer list) where it passed or stopped with an exception. The
  balance's column solver works in 4,096-column tiles with 11 work planes instead of 17 full-width ones; its words
  equal 0.7.1's.
- Derivatives, default path: the tangent of the binary32 vertical theta flux formed one coefficient as the difference
  of two products of about 300 K, while its reverse formed it in binary64. The tangent now runs that rule in binary64.
  `adjoint-test --suite gfs_v17` at 240 km, one step: the end-of-window ice-number pair went from -195.53 to -1.89
  roundings (bar 4); the forward is unchanged.
- Derivatives, default path, `gfs_v17` window: the window's tangent now runs in binary64. Each tangent rule that has a
  binary64 form runs it and keeps its tangent buffers in binary64; the scalar transport and its flux limiter keep the
  binary32 rule, so their branches stay the binary32 forward's. Before, the binary32 tangent's own rounding, built up
  over the dynamics, was larger than the bar against a reverse that adds up in binary64, although each launch alone
  passed. `adjoint-test --suite gfs_v17` at 240 km, one step: end-of-window snow went from -25.32 to -0.29 roundings,
  graupel from -22.08 to +0.23, rain from -6.04 to -0.32 (bar 4); every pair the door reads is inside the bar (worst
  0.89); the forward is unchanged. New engine word `NativeCompiledAdjointEngine(tangent_precision="f64")`; other
  routes keep the binary32 tangent.
- Derivatives, `gfs_v17` doors with host offload (`WOOF_HEX_GFS_V17_OFFLOAD=1`, which the door also turns on when the
  step's tape does not fit the card): every reverse stopped on "'_BufToken' object has no attribute 'device'"; the
  engine now restores every recorded array before it hands a reverse rule its arguments (240 km, one tangent and one
  adjoint, offload off and on: all 9,022,872 adjoint output words equal). The offload spill is priced from its
  measured size (0.0028 MiB per cell-level, was 0.0012).
- Derivatives, `adjoint-test --suite gfs_v17`: the batched seed adjoints are sized from the card's free memory as well
  as the host's, and on a card out-of-memory the unfinished seeds are retried at half the width. With the analytical
  route asked for and no compiler for its fast convection kernels, the doors refuse by name before anything is built.
- Derivatives, `gfs_v17` window: the interface TKE the boundary layer hands the convection and the host temperature
  take derivative rules generated from their forward kernels (`tools/ad/gen_window_rules.py --check`) in place of
  rules written by hand; a moved forward kernel is refused by name.
- `adjoint-test --suite gfs_v17`: when a squares pair cannot be judged (both sides exactly 0) and none fails, the line
  names it (`NOT JUDGEABLE: rho_w`) instead of saying `(over the bar)`. `sensitivity --suite gfs_v17` lists, or on a
  check that did not pass renames, only the PNGs it rendered (before, every PNG under its output folder's `map-*` folders,
  another writer's included). A split window's rank gather keeps a field's relocated and reused copies across steps.
- The helper licence notice generator names the engine's public commit (the tag of the declared engine version) for
  the observation scorer by default, instead of the commit of the checkout it ran in.
- The window runner's reverse on the direct-to-disk checkpoint tier no longer holds whole copies of a
  checkpoint in host memory: store, restore and the redo check go through 16 MiB buffers. On the 3 km storm box's
  one-hour reverse (240 steps, 10.61 GB a checkpoint) host memory had reached 75.01 GiB and the run was stopped at
  reverse step 119; with this change it finished all 240 steps at a 35.01 GiB peak with every forward digest
  matched (docs/differentiable/RUNNER.md, section 5). `AD_BOUNDED_DISK_CHECKPOINTS=0` restores the earlier path.
- The history writer no longer runs out of memory on a large mesh. The bundled `rw_mpas_stream` (gpuwm 5c0788584,
  release engine-bridges-v0.7.4) keeps every NetCDF-4 chunk at or under 4 MiB. Before, a field was chunked along its
  last two axes only, so the North America 3 km ozone climatology (13.45 M cells x 59 x 12, 38.1 GB) was two 20.7 GB
  chunks, and the compressed history write was killed at a 56 GiB memory limit with no file. It now writes in 30.9 s
  holding 9.4 GiB. A conus3km-shaped hrrrv5 frame encodes in 23-42 s on every core, where it took 72.6 s. Every
  value, dimension and attribute is the same; a compressed file's chunk layout differs for fields whose chunks were
  larger than 4 MiB. On by default.

Changed (faster, same output):
- The regional blend (`init-source --outside-init`, the step `regional` runs on a limited-area start) cuts the
  outside init once instead of twice (the second, identical cut is a hard link), and on a classic-format init reads
  and writes only the cut's cells on threads, copies the outside init in parallel pieces and matches cells by sorted
  keys. On NOAA conus3km (2,341,818 cells, 32.4 GB start, 12 threads) the blend stage went from 1,055 s to 444 s and
  the whole start chain from 2,654 s to 1,172 s; the blended `init.nc` is the same bytes. A netCDF-4 init takes the
  old route.
- The bundled `rw_mpas_mesh` (gpuwm 96eedf6efa, release engine-bridges-v0.7.4) cuts a parent by mapping it instead of
  reading it whole, and copies on every core in batches bounded by `RW_MPAS_CULL_BUFFER_GIB` (default 8). The cut of
  the conus3km start held 8.36 GiB instead of 36.95 GiB, with the same output. `woof hex cull` and the blend hand it
  the parent's digest when this host has already hashed that file, so the parent is not read again for the receipt.
- The rank layouts of a same-host run are built per partition over its own cells (6.0 GiB instead of 8.3-8.8 GiB at
  40 ranks on conus3km); the layout files are the same bytes.
- The products door finds a mesh's fine regions in one pass: 397.8 s to 2.8 s on conus3km, the same regions.
- `adjoint-test --dot-redraw` no longer passes a dot test whose redraw windows are incomplete (a missing dot, a
  nonfinite reverse or an invalid window); under the strict bar each size is judged at that bar.

Docs:
- Four passages that described less than ships were rewritten from the code: the full-physics rows run on all four
  adjoint commands (COVERAGE-BY-SUITE.md); Hopper (9.0) runs the 3 km storm box with its own images (FIRST-HOUR.md,
  differentiable/README.md); RRFS v2's own namelist imports with no refusal, `config_mynn_mixaerosols = 1` admitted
  (physics-suites.md); the column-suite seam carries New Tiedtke at 20 km and coarser (physics-suites.md).
- The sensitivity pages match the code: the transpose pairs are checked for each of the ten scalars; the engine's
  column check runs the after-microphysics and TEMPO twins; the SA-TKE-EDMF twin comes from this package's live tape.
- `docs/gfs-v17.md` and `docs/differentiable/COMPILED-REVERSE.md` name the derivative rules of the `gfs_v17` window
  and the compiled step that are still written by hand, and the test that checks each.

Corrected:
- The 0.7.1 notes said the frame transport's shared host-memory pool runs only in fast mode; it runs in every run with
  rank processes (the 0.7.1 entry below is corrected).

Refused by name:
- `--cumulus cu_grell_freitas` on a compute capability 9.0 card stops before any download: the Grell-Freitas kernel
  set holds 12.0 images only.
- `gfs_v17` with local time stepping (`--local-timestep`, `--fullstep-local-timestep`): the local-time-stepping driver
  has no gfs_v17 wiring yet. `woof hex moving` with gfs_v17 in `--physics-arg`: a move does not carry gfs_v17's own
  state yet. Both stop before anything is built.
- `WOOF_HEX_HALO_OPT=1` (skipped scalar exchanges and trimmed state exchanges) stops the run with its three open
  faults named.

Known issues:
- `--ad-grad-prec f32`, or `auto` where it picks f32: the gradient's words differ from run to run (cause not yet
  traced), so the door's repeat test reads FAIL. On x1.163842 (45 levels, one step, a 96 GB card of compute capability
  12.0) the dot read 1.8e-07 and 4.5e-07 (bar 1e-4) with about 105 MB of the gradient differing between two runs; f64
  read PASS (dot 8.0e-08, repeat 0 bytes).
- `adjoint-test --suite gfs_v17` on the default path passes every pair at 240 km, one step, but not beyond it yet: at
  240 km, two steps, the random whole-state pair reads +178.17 roundings (bar 4) while every species pair and square
  is inside the bar; at 120 km, two steps, start-of-window snow reads +9.41 and the random pair +5.99. A sensitivity
  through those pairs is not checked to the bar.
- `--branch-judge` at 120 km (x1.40962, 55 levels, two steps): with the TKE, theta or cloud water perturbed alone,
  every one of the 40,962 columns changed branch between the +h and -h forwards, so the judge reads NOT JUDGEABLE
  there.
- `gfs_v17` history with gpuwm 3.0.10: every frame carries the start's soil moisture and soil temperature, and the
  hour-0 frame the init's snow depth doubled (60 km, GFS and GEFS starts, 6 h). The model's own land state is not
  affected; the write-back to the history fields is the engine's, and its fix is in the engine.
- Kain-Fritsch with Kessler microphysics still stops at the start (60 km, one card): 'MPAS coupling missing
  species ['qs']'; the convection coupling asks for species Kessler does not carry. The check is in a file
  gpuwm 3.0.10 pins, so it moves with the release that re-pins it.
- A chain of `gfs_v17` tangents and adjoints with host offload kept more card memory after each adjoint. The mesh
  transpose tables behind most of it are fixed (above): at 240 km, one step, the card memory in use after each of
  five adjoints reads 5,050 to 5,054 MiB, where it grew 25 MiB a round before. About 1 MiB a round is still kept,
  cause not yet found. The 120 km chain that grew about 380 MiB a round (9,219 to 12,569 MiB over nine adjoints)
  was measured again over ten adjoints of a 120 km two-step window with host offload on: once settled it keeps
  about 2 MiB a round (11,525 to 11,534 MiB over the last six).
- On one machine, four-card 15 km `gfs_v17` runs with the binary32 state ended in a host reset three times while the
  host's other cards were busy, and completed with those cards idle; the cause is not yet found.

Tests:
- GPU tier: the nine tape-free reverses of the horizontal mixing, each the transpose of its tangent and equal to its
  taped reverse on a synthetic edge-case mesh and on x1.40962 in binary64 and binary32 gradients, and no binary64
  instruction in the binary32 module (tests/test_ad_mixing_fast_gather.py).
- GPU tier: the binary64 tangent of the vertical theta flux (tests/test_ad_tangent_binary64.py).
- GPU tier: the split theta edge flux in binary64, and the binary64 window tangent, each the transpose of its
  reverse on a synthetic mesh where the binary32 tangent is not (tests/test_ad_tangent_binary64_edge_flux.py); the
  flux limiter's tangent at a limiter ratio the binary32 forward rounds to exactly 1: +0.21 roundings kept in binary32,
  +1,676,272.67 in binary64 (tests/test_ad_tangent_binary32_transport.py).

## 0.7.3

Requires gpuwm>=3.0.9,<3.1.

Fixed:
- Experimental, off by default: with gpuwm 3.0.9 installed, `GPUWM_FWD_SPEED=1` still refused every `gfs_v17` run but
  three shapes ('refused for unproven GFS v17 shape'), because that engine carries a shape list of its own; 0.7.2
  removed only the list on the woof hex side. The drivers now replace the engine's shape check, in the process that
  builds the GFS v17 host, with one that keeps the strict-numerics refusal and nothing else. Later engines carry no
  such list and are left untouched. Shapes outside the measured ones have not been measured by this release.

## 0.7.2

Requires gpuwm>=3.0.9,<3.1.

Changed:
- Experimental, off by default: `GPUWM_FWD_SPEED=1` (and `WOOF_HEX_FAST_DYCORE=1`) no longer refuses a run for its
  shape. 0.7.1 admitted five named combinations of suite, mesh, level count and card count and refused every other
  with 'refused for unproven shape'; the list recorded what had been run, not what was known to fail. Fast mode now
  runs on any suite, mesh, level count and card count, global and regional, with or without local time stepping.
  Strict numerics still refuses it. Shapes outside the five have not been measured by this release.

## 0.7.1

Requires gpuwm>=3.0.9,<3.1 (3.0.9 carries the engine half of the forward-speed work that this release's fast mode
calls).

Added:
- Experimental, off by default: `GPUWM_FWD_SPEED=1` admits two more shapes, each from a run on record: global
  `gfs_v17` at 55 levels on x1.2621442 (15 km) on four cards of one host, and `hrrrv5` at 59 levels on the
  2,341,818-cell CONUS 3 km mesh on eight cards of one host. 30 km on one card stays refused, as in woof
  3.0.9. The shapes admitted in
  0.7.0 stay admitted; any other shape, `--numerics strict` and local time stepping are refused by name, as before.
  Fast mode now also uses faster dynamics, acoustic and scalar-transport kernels and a start-up that compiles kernels
  while the physics initialization runs. With the switch unset none of these run, and the start-up keeps the 0.7.0
  order. Each rank process's frame transport now keeps its frames in a few large shared host-memory arenas (one pool
  per rank, growing from 64 MiB to at most 4 GiB an arena, `WOOF_HEX_FRAME_ARENA_MAX_MIB`); this pool is not part of
  fast mode: it runs in every run with rank processes, with or without the switch. (Corrected in 0.7.4: these notes
  first said the pool ran only in fast mode.)
- Experimental, off by default, only with `GPUWM_FWD_SPEED=1`: `WOOF_HEX_P2P_HALO=1` sends a same-host multi-card
  run's halos straight from card to card (CUDA peer-to-peer IPC) instead of through shared host memory.
- Experimental, off by default: `gfs_v17` start fields can be kept in `~/.cache/gpuwm-hex/gfs-v17-start-cache/`,
  keyed by the sha256 of every input, and reused by a later run from the same inputs. `WOOF_HEX_GFS_V17_CACHE=1`
  turns this on; `GPUWM_FWD_SPEED=1` turns it on unless that variable is set to 0.
- Experimental, opt-in (the derivative commands on `gfs_v17`): `adjoint-test` checks each moisture species on its
  own transpose pair, at the window end and on the returned start gradient; before, the species shared one pair, so
  vapour was not checked apart. `sensitivity` checks `dJ_dqv`, `dJ_drho`, `dJ_drho_u` and `dJ_drho_w` by default,
  each along its own direction, and offers each field whose check passes; a field that does not pass goes to
  `sensitivity.UNCHECKED.nc` with its reason.
- Experimental, off by default: a second `gfs_v17` tangent (record and replay) with `WOOF_GFS_V17_ANALYTICAL_AD=1`;
  `tangent` runs with it and checks its result. Its reverse pass does not yet match the tangent, so `adjoint-test`, `sensitivity` and
  `param-grad` refuse the switch by name, and 60 km over 2 steps is refused by name on a 96 GB card.
  `WOOF_AD_STABILIZE=1` adds damping meant for long windows.

Fixed:
- The large-eddy closure (`config_les_model`) on a limited-area mesh: the first dynamics step stopped with an
  array shape error, because the closure wrote one column too few into the regional arrays. It now runs.
- Python 3.11: a run whose ranks are separate processes on one host (the multi-rank frame path) stopped when rank 0 read
  another rank's frame, with "a bytes-like object is required, not '_SegmentToken'". The object that hands rank 0 the
  frame's shared memory only worked on Python 3.12 and later. It now works on 3.11, the oldest Python this package
  supports, and the frame's memory is still handed back when its last array is dropped.
- `gfs_v17` derivative checks (`tangent`, `sensitivity`): some fields have ratios inside the house's 2 % band of 1 at
  three or more sizes over a decade, but those ratios vary by more than 2 % from size to size, and no resolved
  smaller size reads against them. Such a field now reads NOT JUDGEABLE: it is withheld, with its reason. Before,
  it read FAIL. So the same derivative read NOT JUDGEABLE or FAIL depending on whether that variation fell just
  under or just over 2 %. On the 120 km two-step tangent, `rho_w_tl` varied by 1.90 % on 0.7.0 and by 2.11 % on
  0.7.1. The command then printed FAIL, exited 3 and withheld `theta_m_tl` and `rho_tl`, though both agree to first
  order. The bar and the 2 % band are unchanged, and a derivative 3 % off still fails.
- `woof hex regional` with `GPUWM_FWD_SPEED=1`: the contract stage's strict class mint and deck inherited the
  fast-mode switches and stopped, since fast mode refuses strict numerics. They now run without them.
- `gfs_v17` at 60 km with `WOOF_GFS_V17_FP32_POOL=1` on one 32 GB card: the door asked for 31,642.6 MiB free,
  all the free memory an idle 32 GB card shows, and refused such cards by a fraction of a MiB. It now asks for
  30,548 MiB, the largest whole-card peak of the four runs on such a card.
- Runs on several ranks of one host: frame buffers are unregistered and released as their frames are written, so
  less pinned host memory is held at the end of a run. `WOOF_HEX_BOUNDARY_SERIAL=1` (off by default) collects
  the boundary fields one rank at a time, for a host short of memory.
- Runs on several ranks with an empty kernel cache: each kernel module is compiled once, under a file lock in the
  cache folder, and the other ranks read that copy. Before, ranks compiling the same module at the same time could
  get different bytes and stop the run. `WOOF_HEX_NVRTC_FLOCK=0` turns the lock off.
- The history writer: when the writer process dies, each unfinished frame's memory map is released at once, and a
  frame whose hand-over fails no longer keeps its slot.
- The store keeper: where a run writes durable marks, an hour is kept only when its mark names the file's own size
  and modification time; a mark that does not match is refused, with the reason.
- The kernel compile pool: a queued compile taken back by another thread no longer waits on a lock held by its own
  callback.
- The physics initialization: a soil replay refuses an input whose sha256 differs from its provenance record, and
  the new initial state is written to a private file and then renamed into place.
- Python 3.14 prints no SyntaxWarning for the package.

Known issue: the regional door refuses the large-eddy closure when it is given as a physics option
(`--forecast-arg=--physics=config_les_model=...`), with 'not RunConfig fields'. Given as a dynamics option
(`--forecast-arg=--dynamics=config_les_model=...`) it runs, with `--forecast-arg=--physics-suite=convection_permitting`
restated and the boundary-layer scheme off: a `--forecast-arg` replaces the row's own forecast arguments, and
without the suite the forecast stops at startup.

Known issue: on one machine, four-card 15 km `gfs_v17` runs with the binary32 state ended in a host reset three
times while the host's other cards were busy, and completed with those cards idle; the cause is not yet found.

## 0.7.0

Requires gpuwm>=3.0.8,<3.1 (0.6.2 took 3.0.0 and newer; 3.0.8 is the first engine with the GFS v17 physics group
that `--physics-suite gfs_v17` calls). The renderer, ensemble renderer, sounding renderer and history converter the wheel bundles are rebuilt, and the
data-tile packer `rw_wxtiles` joins them (release `engine-bridges-v0.7.0`): the renderer family from woof
5bf7ed8ca24 with renderer patches 0002 to 0025, the converter from woof f717cd5e2c with its patches, in the
publish image. Patch 0015 is rebased onto the round-5 H and L rules (0011), which it had dropped, and no longer
clears a contour-fill list that source does not have. Patch 0017 and `engine-patches/rw-mpas-globe-line.patch` carry
the engine's globe work into them (the packer's reader rule `pack --inside` and whole-Earth highs and lows, contour
planes read between grid points, the store's `--keep-profile globe` and `--keep-planes`, the six named-only chart
rows, one style a plane for a run's tiles, the converter's `--views`), and four programs join the wheel:
`rw_mpas_levels` and `rw_mpas_keepplan` beside the converter, `rw_mpas_columns` and `rw_hexpath` beside the
renderer; `woof hex levels` finds them in the wheel. The other engine bridges are the ones 0.6.2 pinned.

Added:
- Experimental: the derivative commands on NVIDIA cards of compute capability 9.0 (Hopper), for one row, from images compiled for that family (one more pinned download, fetched only on such a card). Read from one run of each on one 140 GB card of compute capability 9.0, single precision, each from a plan recorded on such a card (`--init`, with `--case` on a limited-area row, or `--plan` naming one): `adjoint-test`, `tangent`, `sensitivity` and `param-grad` on the 3 km storm box (`--row hrrrv5-q3.96.38278.n40.60w91.30`) over windows of up to 15 steps (`adjoint-test`), 15 steps (`tangent`), 15 steps (`sensitivity`), 2 steps (`param-grad`): `adjoint-test` 1 step: whole-state dot -0.02 roundings against a bar of 4, card peak 110,292 MiB, 386 s; 2 steps: whole-state dot -0.12 roundings against a bar of 4, card peak 117,766 MiB, 517 s; 15 steps: whole-state dot -0.62 roundings against a bar of 4, card peak 125,482 MiB, 1577 s; `tangent` 1 step: whole-state dot -0.02 roundings against a bar of 4, card peak 72,150 MiB, 77 s; 2 steps: whole-state dot -0.12 roundings against a bar of 4, card peak 117,766 MiB, 234 s; 15 steps: whole-state dot -0.62 roundings against a bar of 4, card peak 125,482 MiB, 752 s; `sensitivity` 1 step: whole-state dot -0.02 roundings against a bar of 4, card peak 85,386 MiB, 201 s; 2 steps: whole-state dot -0.12 roundings against a bar of 4, card peak 92,880 MiB, 237 s; 15 steps: whole-state dot -0.62 roundings against a bar of 4, card peak 102,028 MiB, 823 s; `param-grad` 1 step: whole-state dot +0.01 roundings against a bar of 4, card peak 118,252 MiB, 165 s; 2 steps: whole-state dot +3.08 roundings against a bar of 4, card peak 118,274 MiB, 216 s; window lengths run: 1, 2 and 15 steps (a length between them is admitted and was not run by itself). These are runs of the row's default routes; no other route (`--boundary-layer`, `--cloud-derivative`) was run on such a card. On this family the 3 km storm box runs the launch-fused kernel set with six rewritten dynamics reverse rows, without the rewritten backward kernels the 12.0 default route of the 3 km box names, and the drag's direct image is left out by name. Of its 164 derivative images, 128 carry 9.0 code assembled from the shipped image's own PTX with a byte control (the same PTX gives a shipped family's code byte for byte), 16 from their own PTX without that control, and 12 were rebuilt from their recorded source with a byte control; 4 are built, with a control, from another shipped image of the row that the set's record names, and 4 carry code from the first build on such a machine, of which the row launches one (`moist_edge_coefficients_v841_f32`, the image of another kernel set); 5 run another shipped image than the set's own (listed in the table as stand-ins). Every image was assembled with the options its shipped image records. `SM90-IMAGES.json` in the set lists each image. `param-grad` runs the parameter bundle, whose boundary-layer and sea-ice images were built for this family from the recipes of the shipped 12.0 images (the sea-ice recipe gives the shipped 12.0 image byte for byte; the boundary-layer recipe gives other bytes that read the same numbers on a 12.0 card); its other images carry code from the first build on such a machine. On this family a command asks for the card memory its run of that window length held on the 143,771 MiB card (up to 141,818 MiB: about 2 GB to spare), so a smaller card is refused before the window starts; no smaller 9.0 card was run. Every other row (the 12 km box and the 120 km global mesh among them) and a longer window are refused by name before any download. The door admits a card family only from a table entry that names the rows, doors and window lengths run on such a card (`arch_packs` in `woof/hex/data/ad-doors.v1.json`, written by `tools/ad_arch_pack.py`, which also checks each image against its shipped twin). The 12.0 doors run as before; on every card a derivative recording (`--init`) on a mesh finer than 4 km now leaves the hail diagnostics out, which have no derivative rows and kept a 3 km recording from sealing.
- Experimental, opt-in: `--physics-suite gfs_v17` (on the global door `--forecast-arg=--physics-suite=gfs_v17`) runs
  GFS v17's physics on the hex engine's MPAS dynamics: the schemes and call order of ufsatm's
  `suite_FV3_GFS_v17_p8_ugwpv1_tempo` (UFS develop) with the RRTMGP radiation group, called each step as GFS's
  physics group (`physics_order = "gfs_v17_group"`) from woof's CUDA ports of ccpp-physics 8b1a00854f. That is the
  radiation group every hour, the two-pass surface loop (surface layer, NSST, Noah-MP as GFS runs it, sea ice),
  SA-TKE-EDMF, UGWP v1 with the GSL drag suite, ozone and water-vapour photochemistry and SAMF deep and shallow
  convection, with TEMPO at GFS v17's settings after the dynamics. It is the TEMPO and RRTMGP configuration of that
  suite family, not the operational GFS v17 (Thompson, RRTMG). Its settings are one table row, each value with its
  source (`docs/physics-suites.md`, `docs/gfs-v17.md`), and its radiation runs every hour unless `--radiation-seconds`
  says otherwise. Measured on one card per run: 60 km at 55 levels held 40,923 MiB at its peak on a 96 GB card (hours 2 to
  6 took 6.82 to 7.07 s each, median 6.94 s), and with `WOOF_GFS_V17_FP32_POOL=1` (the GFS physics state in binary32; values change) 60 km ran
  on a 32 GB card that had 31,642.6 MiB free (four runs, peaks 26,668 to 30,548 MiB); the door admits that shape
  only with at least that much free, so it refuses a 32 GB card with less; `docs/gfs-v17.md` gives every measured shape, what each card class holds and the restart commands.
  On several cards of one host (`--devices`), two, three and four ranks wrote the one-rank history value for value
  at 60 km, and 30 km ran 6 h on two and on three 96 GB cards (28.74 and 19.64 s a forecast hour); a resume on
  several ranks continues the run in the same work directory or another one. Known issue under investigation:
  on one machine, four-card 15 km runs with `WOOF_GFS_V17_FP32_POOL=1` ended in a host reset three times while the
  host's other cards were busy (twice at the last step of a six-hour run, once at step 3 of a one-hour run); the
  same one-hour run completed alone on two sets of four cards. `GPUWM_FWD_SPEED=1` is not offered at 15 km in this
  release.
- Experimental, opt-in, with `gfs_v17`: the init door writes `<physics-init>.gfs_v17.nc` beside the unchanged init
  (GFS v17's surface, land, sea-ice and ozone start fields, made from the GFS analysis), and the prepare stage builds
  the drag suite's orographic statistics on the mesh and fetches NOAA's fix files and the MERRA-2 aerosol months into
  `~/.cache/woof/gfs_v17/`, each checked by size and sha256, before a card is taken (`WOOF_GFS_RADIATION_DATA=DIR`
  reads a local copy; `WOOF_OFFLINE=1` never fetches). No NOAA file is inside a wheel.
- Experimental, opt-in by name: `--vertical-spec gfs-v17-l127`, GFS v17's 127 layers to 79.3 km as an MPAS height
  grid (MPAS's 30 km hybrid transition, with a top sponge). `gfs_v17` has run 24 h on it at 120 km on a 32 GB card and
  at 60 km on one 96 GB card (84,199 MiB at its peak; hours 2 to 24 took 17.63 to 18.14 s each, median 17.87 s).
- Experimental, opt-in, with `gfs_v17`: a GFS-format history stream, `gfs-sfcf.<valid>.nc` beside each history frame,
  with GFS's names, units and time operations, written off the forecast thread (`WOOF_HEX_GFS_HISTORY=0` leaves it
  out). One-card runs only in this release: a run on several ranks writes the ordinary history and prints a line
  saying the GFS-format files are a one-card output.
- Experimental, opt-in: `--physics gfs_v17_drag=true --physics config_gwdo_scheme=off` runs GFS v17's drag (UGWP v1
  with the GSL drag suite) on an WOOF-route column suite in place of the engine's orographic drag; asking for both
  drags is refused by name.
- Experimental, opt-in: `adjoint-test --ad-backend livetape` also checks SA-TKE-EDMF as `gfs_v17` runs it. Its
  tangent-linear and adjoint kernels are generated from the engine's forward source and pinned to it, with two held
  forms as named options (`gfs_v17_tempo_heldk`: diffusivities held; `gfs_v17_tempo_held_massflux`: diffusivities and
  mass fluxes held). The same twin is the SA-TKE-EDMF piece of woof's column check of the `gfs_v17` step
  (`woof adjoint-test --suite gfs_v17`) and of the derivative commands' `gfs_v17` window (next entry).
- Experimental, opt-in: the four derivative commands on `gfs_v17`, `woof hex tangent | adjoint-test |
  sensitivity | param-grad --suite gfs_v17 --mesh MESH --init RUN`, where RUN is the folder of a `woof hex global`
  run made with `--forecast-arg=--physics-suite=gfs_v17`, its analysis files still in place. Each runs the coupled
  step (the MPAS dynamics, transport and horizontal mixing with their derivative rules, and the GFS v17 physics
  group's tangent-linear and adjoint twins, generated from the engine's forward source and pinned to it) over a
  window of the forecast's own steps from that start, on one card, the physics in column chunks. Each ends with
  its own check: the derivative against the window run again from the start nudged by +h and -h along a
  direction, on a ladder of sizes down to the measure's noise floor, plus the tangent against the adjoint and a
  zero direction (`adjoint-test` reads one transpose pair a field; the moisture species share one, so vapour is not
  checked apart; `sensitivity` offers `dJ_dtheta_m` and writes the rest to `sensitivity.UNCHECKED.nc` unless
  `--check-all`). It prints PASS, AGREES TO FIRST ORDER (the measured agreement is stated; exit 0), FAIL (exit 3)
  or NOT JUDGEABLE (exit 4; the result is not offered and its files are kept as `NAME.NOT-JUDGEABLE`); `--proof`
  offers a result only on PASS. One limit is known: the adjoint of the step that hands the microphysics' precipitation to the land surface of the next step fails an independent transpose check over the forecast window (read at one and at two steps; its matched pair passes), so a sensitivity that passes through that hand-over is not verified to the transpose bar in this release. Read on this release's code at 120 km (x1.40962, 55 levels, 720 s steps, GFS
  2024-05-21 00Z) over 2 steps, one 96 GB card each: `tangent` AGREES TO FIRST ORDER (centred ratio 0.995308 to 1.001971 at
  7 sizes, h 1 to 0.001; 25,206 MiB on the card, 82 min); `sensitivity` AGREES TO FIRST ORDER (0.995475 to
  0.999564 at 4 sizes, h 0.00316 to 0.0001; 68,766 MiB, 86 min). `adjoint-test` and `param-grad` did not
  complete their check on this release's code before it was cut; on earlier builds of the same window
  `adjoint-test` read AGREES TO FIRST ORDER (woof engine af58fd3b2e) and `param-grad` AGREES, with the vapour
  and turbulence-energy multipliers NOT JUDGEABLE and not offered (woof engine 9628f11f60). Not offered: the tangent's `qv_tl`, `rho_u_tl` and `rho_w_tl`
  (NOT JUDGEABLE, written to `tangent.UNCHECKED.nc`) and the sensitivity fields other than `dJ_dtheta_m` (not
  checked, written to `sensitivity.UNCHECKED.nc` unless `--check-all`). The
  window's plan-route words (`--row`, `--plan`, `--case`, `--cumulus`, `--boundary-layer` and the like), several
  cards or ranks, `--physics-mode correct` and a measure other than `theta_m`, `theta`, `qv` and `ps` are refused
  by name before any card is taken, and so is a card or host too small for the window. No `gfs_v17` derivative
  command was run on a card of another family than compute capability 12.0. With the commands unused no
  forecast changes (`docs/gfs-v17-sensitivity.md`).
- Experimental, opt-in docs tool: `docs/mesh-studio/index.html`, an offline page that draws refinement regions, counts their cells with the mesh generator's own rule (geometry 2 and 1) and exports the `custom.json` that `mesh-plan --spec` takes; nothing in the package reads it (`docs/mesh-studio.md`).
- Experimental, off by default: `GPUWM_FWD_SPEED=1` (with gpuwm 3.0.8's own switch of the same name; sub-switches `WOOF_HEX_FAST_DYCORE`, `WOOF_HEX_FAST_IO`, `WOOF_HEX_WARM_PARENT_INCLUDES`) runs a faster forward on the three shapes below: fast MPAS dynamics kernels, a faster lossless history writer and warm header caching, and on `gfs_v17` the engine's binary32 GFS physics and radiation (values change). It runs three shapes only, each with fast numerics: global `gfs_v17` at 55 levels on x1.163842 (60 km) on one card and on x1.655362 (30 km) on two cards of one host (`--devices`), and `hrrrv5` on one regional mesh, a 59,419-cell California variable mesh (3 km over Los Angeles to 6.8 km) at 59 levels on one card; `--numerics strict`, other suites, meshes, level counts and rank counts, and local time stepping are refused by name. With the switch on, the per-step check of the model state runs at the first step and at history steps only. Measured on one 96 GB card, hourly history, after the first step: 3.2 s a forecast hour over 24 h against 6.73 s over 6 h with the switch off, 44,025 MiB at the peak, 0 non-finite values; at hour 6 against the run without it, surface pressure differs by 5.38 Pa RMSE and 2 m temperature by 0.264 K RMSE. At 30 km on two 96 GB cards, hourly history and radiation, 2 h, after the first step: 16.3 s a forecast hour against 26.0 s with the switch off, 64,826 MiB at the peak on a card against 83,479 MiB, 0 non-finite values; with the switch unset its 3 of 3 files are the same, byte for byte, as those of the code before this shape was admitted. On the `hrrrv5` mesh, one 96 GB card, 15 s steps, 1 h: the hour from the first history file to the hour-1 file took 24.3 to 25.9 s against 34.2 to 42.6 s with the switch off, 22,723 MiB at the peak against 16,527 MiB, 0 non-finite values; at hour 1 against the run without it, 2 m temperature differs by 0.040 K RMSE and composite reflectivity by 1.23 dBZ RMSE; with the switch unset every variable of its 5 files is the same as before the shape was admitted (636 of 636). With the switch unset, against the same code before the switch was added: `gfs_v17` (60 km, 6 h) and `tempo_edmf` (60 km, 2 h) wrote every file the same, byte for byte (14 of 14 and 3 of 3 files); `hrrrv5` (a 3 km region, 1 h) wrote every variable the same (626 of 626 variables in its 4 files, each variable's values compared by sha256), while none of its 4 files is the same byte for byte.
- Experimental, off by default: `adjoint-test --dot-redraw` measures whole-window rounding at three sizes of each direction and prints it as a diagnostic beside the fixed bar, which stays the verdict (a reading outside the measured rounding fails the check, one inside it passes nothing); it also checks each end field separately against the fixed bar. See `docs/differentiable/GUIDE.md`.
- Experimental, opt-in: `woof hex globe-store RUN --out STORE_DIR` (and `woof.hex.globe_store.write_store`) writes a finished run's globe store, every field in a frame with the derived set and pressure levels on every level and hour in rw-store's native-mesh layout, the store the globe page reads, with the engine's own writer (`rw_mpas_store` and `rw_store_mesh` from engine 06099559ba, now in the wheel), on both history routes and on global, variable and limited-area meshes; each hour file is read back whole (`validate --deep --cross`). No forecast and no other door changes. With `--previews` (experimental, off by default) it also writes the store's low-detail level, `rw_store_preview` (now in the wheel): a look of the whole-Earth cube texels to their mesh cells and, an hour, every map record's own codes at those cells, made from the file it names and checked code for code, from which the globe page draws a whole-Earth first picture before the whole map is read.
- `woof hex lbc-wait LBC_DIR` waits until every scheduled boundary hour of a regional run is complete (each admitted by its ready receipt, in order) and exits 1 naming a failed producer or the timeout, for callers that read the boundaries outside the forecast while the background producer is still writing them.
- On the suite route with the engine's prognostic sea ice, a column whose ice melts or forms during the run is reclassified before the step's physics (melted ice to open water, new ice to sea ice), and that classification is what the Noah-MP census is checked against; before, a melted column ran as glacier over open ocean and the census check stopped the run. A rank process whose step raises now exits, so the other ranks stop with its error instead of waiting on their halo exchanges.
- A `tempo_edmf` (WOOF-route) run writes its vertical grid once beside its history, `meta/zgrid.nc` (zgrid, ter, land mask, vegetation type and the vertical coefficients the run read; the frames are unchanged), so `store`, `globe`, `products` and `levels` make height-based products from a kept run without its init. `--history-field` on that route takes `cldfrac` (the radiation's own cloud fraction), `swdnb` and `snownc`; `cldfrac_bl` is taken with the MYNN boundary layer only, and any other name is refused by name.
- `--profile NAME` on `globe`, `tiles` and `redraw --tiles` draws a named product set from the table `woof/hex/data/globe-profiles.v1.json` (`globe-demo`: sixteen layers opening on simulated infrared, the six chart rows drawn only when named, vapour transport out). `woof hex globe-check DIR` is the publish gate an uploader runs before an upload and after its files and its manifest: every plane decodes, no listed fill is blank, no listed hour is missing, no published key gets new bytes, every checksum matches. The native levels log is written to the folder's private state, not the published `levels/` folder.
- Resident pointer tables and one shared read-only zero plane are reused across steps instead of rebuilt (0 bytes at 60 km, tempo_edmf and the default suite, default and strict numerics; `WOOF_HEX_CACHE_PTR_TABLES=0` rebuilds them every step).
- Experimental, opt-in speed words (`woof/hex/turbo_controls.py`), each 0 bytes on its own at 60 km (`tempo_edmf`, default and strict numerics, where the code runs): `GPUWM_HEX_GLOBAL_ACOUSTIC_FUSION=1` (one cell-local acoustic kernel on global meshes up to 144 levels), `WOOF_HEX_FCT_TRACER_HOIST=1`, `WOOF_HEX_PV_APVM_HOIST=1`, `GPUWM_HEX_FUSED_DAMP_RU_MULTI=1` (the fused damping/ru pair on several ranks), `WOOF_HEX_RRTMGP_CHUNK=auto|engine|N` (RRTMGP's column chunk widened on cards of 64 GiB and up, as the legacy RRTMG chunk already is). These drop a protection and stay off: `WOOF_HEX_DEFER_HEALTH_LEDGER=1` (non-finite checks read later, after the step has been committed), `WOOF_HEX_NO_ROLLBACK=1` (no boundary export, so a refused step cannot restore the last committed state and `--stop-on-refusal` has nothing to write), `WOOF_HEX_VALIDATE_CADENCE=N` (the recovered-state and finite-scalar checks skipped between history steps), `GPUWM_HEX_SINGLE_PASS_CLAMP=1` (the WSM6 carriers are clamped in the pass that validates them, so a refused step has already been partly clamped), `WOOF_HEX_DEFER_RUC_SYNC=1` (RUC's error word read only on step 1).
- Experimental, off by default: `--ngw` on `forecast` (the same switch as `--physics config_ngw_scheme=true`,
  MPAS's own key, also read from a namelist) adds UGWP v1's non-stationary (non-orographic) gravity-wave drag to the
  `tempo_edmf` suite, the one suite it was run on; the frozen default row `arwen_mpas_column` refuses it by name.
  It is the tree's own CUDA port of the drag the `hrrrv5` route runs (NOAA-GSL UGWP, Apache-2.0), added to phase one
  after the orographic drag; on its replay columns at 55 and 127 levels the added tendencies match the native Fortran
  word for word. Launch flux: `--physics config_knob_ugwp_tauamp=PA` (default 0.13e-3, MPAS's). With it off the
  forecast is byte-identical (120 km, 127 levels: 7 frames, 1,033,384,324 words; 60 km, 55 levels, from the
  installed wheels: 7 frames, 1,821,265,684 values; 0 differ in either); with it on, two same-host ranks write the
  one-card forecast word for word (120 km, 55 levels, 2 h). On an MPAS suite route the switch, in any of its
  spellings, is refused unless the UGWP drag suite runs (`config_gwdo_scheme=bl_ugwp_gwdo`), since MPAS would switch
  it off; `--ngw` beside a namelist or `--physics` that says it is off is refused as two values. Device admission
  now prices the drag's local-memory store (its per-thread frame times the card's resident threads, once per rank
  process on a card, and never under the member's measured run alone with the drag when several rank processes
  share a card), so a run that cannot hold it is refused by name before the forecast starts. Measured on one case
  (120 km, `l127-v2`, GFS 2026-11-25 12Z, against the GFS analyses), it does not fix the fast top-level winds it was
  built for: the 1.5 hPa wind-speed bias at +12 h stays at +1.70 to +1.71 m/s from 0.13e-3 to 3e-3 Pa (off +1.71)
  and its RMSE rises with the amplitude. Cost at that shape on one 32 GB card, read from two paired runs: 15.8 to
  16.2 ms of card time a step, a median step 3.7 to 6 % longer (0.492 to 0.511 s, 0.498 to 0.530 s), a card peak
  4.3 to 7.1 GB higher (a local-memory store of about 8.5 GB at 127 levels), and a first call that compiles the
  kernel for the run's level count (8 to 500 s in these runs, under a second once the kernel store holds it). A
  restarted run's first drag call has no rain (the previous step's is not carried); restart and local time stepping
  have not been run with it on. docs/physics-suites.md, "Non-orographic drag".
- Experimental, opt-in: `--physics config_mynn_math=fast` on the `hrrrv5` route runs MYNN-EDMF v6.1.1's
  double-precision operations in single precision, with FMA contraction and CUDA's fast exp, log and pow, and keeps
  its compiled image on disk (`$XDG_CACHE_HOME/gpuwm-hex/mynn-fast`). It changes forecast values and has not been
  compared with observations; the default, `exact`, is unchanged, and strict numerics refuses `fast`. With woof
  3.0.8, `--physics satmedmf_precision=single` and `--physics gfs_sas_precision=single` do the same for the
  `tempo_edmf` suite's SA-TKE-EDMF and GFS SAS columns. docs/physics-suites.md, "Column arithmetic options".
- Experimental, opt-in: with gpuwm 3.0.8, `--physics tempo_precision=mixed` on the `tempo_edmf` suite runs the
  engine's TEMPO with its work area, lookup tables and process rates in single precision and its saturation,
  condensation, snow-moment, gamma-function, nucleation, autoconversion, reflectivity and freezing-rain arithmetic in
  double precision. It changes forecast values and has not been compared with observations; the default is
  unchanged, and strict numerics refuses it. `--physics config_tempo_math=exact` on the `hrrrv5` route runs the exact
  double-precision TEMPO column in fast numerics, for comparison runs; `config_tempo_math=mixed` there is refused by
  name (its reflectivity was not finite on a 3 km forecast).
- Experimental, off by default: `--history-codec deflate-fast` on the forecast doors (both hex routes) writes
  history with libdeflate level 1 streams under the same filters (shuffle plus deflate, HDF5 filter 1), chunks and
  attributes. Every value is the default file's; the bytes differ. Every netCDF-4 reader opens it unchanged.
  `WOOF_HEX_HISTORY_CODEC` is the same switch; a codec the build lacks is refused by name. On the MPAS physics
  route (`hrrrv5`, the default suite) the history writer is the stream bridge `rw_mpas_stream`, rebuilt for it
  (below); the door asks the bridge's own `--abi` line whether it writes the codec, and a bridge without it is
  refused by name before step 1 (before, a default-suite run started and stopped at its first history write,
  and an `hrrrv5` run wrote its history as zlib level 1 with no word).
- The bundled stream bridge `rw_mpas_stream` (the MPAS physics route's history and diagnostics writer) is rebuilt
  from gpuwm 5bf7ed8ca24 with the engine's direct encode and the `deflate-fast` codec (release
  `engine-bridges-v0.7.0`): a compressed frame goes to the writer straight from the handoff, with no spool file and
  no second copy, and its files are the files of before byte for byte (`RW_MPAS_STREAM_COMPRESSED_SPOOL=1` keeps
  the spooled path); it compiles in libdeflate (MIT) for the opt-in codec.
- The engine-column (WOOF-physics) route runs across hosts with `--hosts` (process ranks): each joined host starts
  its own ranks, each rank takes its request from rank 0 over TCP, halos go over NCCL with rank 0's id, and rank 0
  writes every output. Before, `--hosts` refused the route ("its ranks share one host's memory"). One host is
  unchanged.
- `--memory-margin FRACTION` on the forecast and global doors replaces the one-card admission's 10 % margin over
  the measured peak; the door prints a warning whenever it admits under the default.
- Derivative rules for the four CuPy elementwise kernels TEMPO's fast-table conversion launches once, at its table
  setup (absolute value, a float64-to-float32 copy, copysign by a host scalar, and select), and the recorder's
  coverage of them. A broadcast input view to the absolute-value or select rule is refused by name: its adjoint
  would add into one word from many threads in no fixed order, so two runs would differ. No plan shipped with this
  release records these kernels; a plan that does needs this release's runner, and the adjoint door names the
  kernel when an older runner would meet it.
- Experimental, opt-in, off by default: `--reverse compiled` on `adjoint-test` and `sensitivity` (and
  `SensitivitySession(..., reverse="compiled")`) runs the tangent and adjoint of the dry v8.4.1 dynamical core step
  (dynamics and scalar transport, no physics) through compiled derivative rules, one per kernel of the step (NVRTC
  only), on one card, started from a real grid and init file with `--dycore-only --grid G --init I`. `adjoint-test`
  prints the whole-step dot test, the repeat and zero tests and the count of kernels without a rule; `sensitivity`
  writes the gradient of a mean of `theta_m` or `rho_theta` over a region. Scope: compute capability 12.0 only (every
  other, 8.9 included, is refused by name before any card); meshes up to 60 km. At 60 km the recording stays on the
  card and needs about 55 GiB free at 55 levels (its measured whole-card peak, 51,532 MiB, plus 10 %), so a smaller
  card is refused by name with that need. 30 km, the
  variable meshes and every larger mesh are refused by name, as are more than one card or rank, a row or plan
  (physics), every physics word and `--ad-backend livetape` with it. The default `--reverse window` is unchanged, and
  the forecast imports nothing of the compiled reverse. Checked at 120 km on the built wheel (45 levels, dt 60 s):
  f64 dots 5.8e-16 and 0, f32 dots 9.2e-8 and 4.8e-7, repeat 0 B and zero 0 in both; the true-double whole step at
  55 levels reads 1.83e-14 with the forward untouched. At 60 km (55 levels, dt 360 s, one step) the door's whole-step
  check passed on a 96 GB card: worst dot 8.980e-16 in double precision, 0 bytes differ between two adjoint runs, the
  adjoint of zero 0.0, no kernel without a rule. Every FCT limiter takes its branches from the forward's float output. Where the default
  forecast fuses dry-step kernels, the observed step runs the separate kernels, which give the same output words.
  [docs/differentiable/COMPILED-REVERSE.md](docs/differentiable/COMPILED-REVERSE.md).
- Experimental, opt-in, Python calls with no door yet: on the compiled reverse, `woof.hex.ad.compiled.halo_ad` gives
  the exact transpose of the dynamical core's halo exchange and the tangent and reverse of the dry step over several
  ranks (`build_partitioned_dry_dycores`, `run_multi_rank_dycore_adjoint`). The halo transpose's dot test reads
  1.9e-15 to 9.8e-15 at 60 km and 30 km on 2 and 4 ranks; at 120 km on 2 ranks the forward equals the one-card
  forward to the bit and the whole-step dot reads 1.8e-14 in double. Known limits: on 2 ranks the gradient of the
  scalars differs from the one-card gradient (relative L2 6.4e-3 at 120 km, the dynamics fields 1e-6 or less), not
  yet explained; the multi-rank reverse has no memory plan, so 60 km on 2 or 4 ranks does not fit one 32 GB card.
  `woof.hex.ad.compiled.param_ad` gives tangents and reverses with respect to ten physics constants of four schemes
  (the MYNN surface layer, the GSL orographic drag, GFS SAS and the UGWP non-orographic drag; `PARAM_SPECS`,
  `ParamTLContext`) over one scheme call's arrays: their dot tests pass in double and single precision on a real
  60 km start, and the tangents agree with finite differences on its smooth columns. Refused by name: a tangent on
  `sas_pgcon` (no output of the SAS depends on it), the MYNN surface and SAS evaluators under strict numerics, and
  the orographic drag evaluator off compute capability 12.0. `run_rrtmgp_chunked` is a radiation forward with no
  gradient, whose cloudy fluxes do not depend on the chunk size.
- Adjoint doors, `--hrrrv5-rules experimental` (opt-in): the switch's recording route `hrrrv5-rules` (the derivative forms with the forecast's fused pair add and two-month ozone, `WOOF_HEX_OZONE_MONTHS=pair-always`) is in the tree, and in this release every door refuses the switch by name before any card (next entry); `--record-route hrrrv5-rules` without the switch is refused by name. Defaults unchanged.
- Experimental, off by default: `--hrrrv5-rules experimental` on `tangent`, `adjoint-test`, `sensitivity` and
  `param-grad` (and `words=["--hrrrv5-rules", "experimental"]` in `SensitivitySession`) gives the recording and the
  window exact rules for the forecast route's paired tendency add (`add_pair_inplace_f32`), the two-month ozone
  interpolation (`ozone_time_pair`) and MYNN's correct-mode moisture conversions (`mynn_pre_rp1`, `mynn_post_rp1`),
  and identity rules for the six HAILCAST diagnostic kinds. Without the switch every recording and window is what it
  was. The published rows record the plain pair add and the twelve-month ozone, so the paired-add and ozone rules are
  reached only by a recording on the forecast's own kernel forms (`--record-route forecast`), and the RP1 rules only
  by a correct-mode plan, which the doors refuse. A plan sealed with the switch is refused by a door run without it.
  [docs/differentiable/HRRRV5-RULES.md](docs/differentiable/HRRRV5-RULES.md). In this release the doors refuse the
  switch by name for whole windows: the one whole 3 km window run with it failed the dot test's drift bar (8 of 8
  directions one-signed), so its rules are checked at kernel level only.
- In the source tree only, built into no image and wired into no door: Grell-Freitas cumulus derivative kernels
  (generator, `ad.entry/v1` specs and kernel-set rows) and build recipes for the MYNN v6.1 sources. A recording with
  `--cumulus cu_grell_freitas` is refused by the recorder, which names the Grell-Freitas kinds; correct mode stays
  refused by the doors.
- An experimental physics suite, `tempo_edmf`, off by default (`--physics-suite tempo_edmf`): TEMPO v3.2.5 with the
  scale-aware TKE moist EDMF boundary layer (SA-TKE-EDMF) over the revised MM5 surface layer, GFS SAS deep and NSCV
  shallow convection, Noah-MP, the GSL orographic drag and RTE+RRTMGP. Every scheme is an existing engine port with
  its own parity record; the combination has not been compared with any reference model or scored against
  observations. It runs on the engine's generic column seam and needs an engine that admits SA-TKE-EDMF at a positive
  boundary-layer cadence: gpuwm 3.0.8, this release's floor (3.0.7 and older refuse it, and `physics resolve` says so
  in the engine's words). Two hex spellings come with it,
  `bl_satmedmf` and `cu_gfs_sas`, and one pairing: SA-TKE-EDMF over the GFS or MYNN surface layer is refused by name,
  because those layers do not publish the `fm` and `fh` its closure divides by. A suite row may now name engine
  settings (`settings`); they are typed and judged as a `--physics` override of the same key would be, and an
  override of the same key wins. No other suite resolves differently.
- An experimental second adjoint back end, `--ad-backend livetape` (off by default; `plan` stays the default and is
  unchanged): the tangent-linear and adjoint of the SA-TKE-EDMF column kernels of `tempo_edmf`, generated from the
  engine's own column source by operator overloading (`python -m woof.hex.ad.livetape.generate`, with the sources'
  sha256 and notices in each file), compiled through NVRTC, and checked by `adjoint-test --ad-backend livetape` on the
  arguments a real forecast passed, captured through the engine's launch observer. It offers no
  whole-step adjoint: `tangent` and `sensitivity` refuse it by name. `docs/differentiable/livetape.md`.
- `woof.hex.storm_regions` (`python -m woof.hex.storm_regions`): storm-shaped fine regions for one global mesh from
  guidance fields (24 h rain, wind and gust maxima, lowest pressure, 850 hPa vorticity, CAPE, land mask): finds the
  storms, fits each an oriented ellipse, ranks them toward land and coasts, adds them while the generator's own
  geometry-2 count stays within a cell budget, and writes the halving-ladder spec `mesh-plan --global-mesh --spec`
  builds; `follow` moves each storm to a later window's guidance for the next mesh.
- The `icon` start row reads DWD's current open-data tree (`/weather/nwp/v1/`), one uncompressed object a field,
  and two limited-area start rows are new for the regional door: `icon-eu` and `icon-d2`, each with a coverage
  window (a region outside it is refused before the mesh is built) and GFS above the source's top. A global mesh
  or a country region refuses them by name.
- Experimental, opt-in: `woof hex ensemble --analysis PATH --recenter-humidity relative` (and
  `woof.hex.ensemble.recenter(..., humidity="relative")`) recentres water vapour, condensate and snow on the ground
  as a ratio to the members' mean, so a drier analysis under a moister member spread stays non-negative where the
  additive form refuses the member; the members' mean is still the analysis, a negative vapour value in a start is
  read as zero, every other field stays additive, and the default (`additive`) is unchanged
  (docs/hourly-ensemble.md).
- Experimental, opt-in: `WOOF_HEX_HISTORY_STATIC_ONCE=1` makes MPAS-route history streams write the ozone
  climatology (`ozmixm`, `pin`; no Time axis) in their first file only: later hourly files leave it out and name
  the first in the global attribute `static_fields_file`; every field they write is the whole file's word for word
  (`woof/hex/mpasphys/history_static.py`). At North America 3 km that is 38.1 GB of a 166.4 GB frame no longer
  copied, gathered or compressed each hour. `=all` writes every field without a Time axis once except
  `latCell`/`lonCell`; any other value is refused by name. Unset (the default), every history file carries every
  field, as in 0.6.2; exact mode writes native's list in every file.

Changed (written values):
- **The hour-0 2 m temperature and humidity are the model's own first diagnosis.** On the 120 km globe (x1.40962,
  55 levels, GFS 2026-11-20 00Z, default suite) hour-0 `t2m` differs from 0.6.2's in all 40,962 cells and `q2` in
  40,951; the hour-1 history is word for word 0.6.2's.
- **Updraft helicity is cyclonic in either hemisphere:** south of the equator the layers take the cyclonic
  (negative) vorticity, so `updraft_helicity_max` there differs from 0.6.2's; north of it nothing changes.
- The 2 m dewpoint and humidity stand-in takes its surface pressure from the hypsometric equation.
- **A state moved onto another mesh keeps its surface pressure where the ground changes.** The transfer
  (`woof.hex.analysis_remap`, `forecast --analysis --remap`, the nest's start and a cycled storm-following globe's
  next mesh) now samples each target level at its own physical height and extends each donor below its ground
  hydrostatically with its lowest theta held, then reconciles the global totals: the moving nest's own setting.
  It stretched each donor column from its ground to the target's before, so a column moved under ground 800 m
  higher kept its old column mass. On a 118,594-cell globe with two 3 km regions (Alps, Himalaya) whose ladders
  moved 100 km east, GFS 2026-11-22 06Z run 3 h on the first mesh, the moved state's surface pressure against its
  donors' moved hydrostatically to the new ground: 108.6 hPa at the worst cell (Bhutan Himalaya, ground +805 m),
  7.7 hPa RMS before; 1.9 hPa and 0.07 hPa RMS now, dry mass to 2.4e-11. `--height-remap terrain`
  (`--remap-height terrain` on the forecast door) keeps the previous map by name. The receipt says how far the move
  left each column, as `surface_pressure_step`.
  An initialized template now takes the moved state's own surface pressure and precipitable water, so the
  forecast's first frame is the start's, not the template's. The same check started a forecast from each: in the
  first three minutes the stretched start shed 41 hPa on average over the 2,125 cells whose ground moved more than
  200 m (112 hPa at the most); the default 0.07 hPa (0.7 hPa at the most). `--height-remap absolute-local` stopped at
  its first step (non-finite winds).

Changed (doors and maps):
- The product door keeps the run's store, hour by hour while the forecast runs, each cell as itself; `woof hex
  redraw` draws from the store alone and `woof hex tiles RUN` tiles a kept run cell for cell. A forecast that stops
  keeps the hours it wrote.
- Maps read anywhere on Earth: southern-hemisphere wind barbs, whole-globe maps drawn about the run's fine region,
  units by place, ladders wide enough for the planet, below-ground levels marked, soundings and summit charts by
  place, sea-surface temperature and sea ice over water only, and the 600 and 700 hPa maps only where the ground
  stands below them. The renderer and converter carry these as engine patches 0005 to 0015 and the converter
  patches beside them, built into this release's engine bridges.
- Each separate fine region is its own view, points and export grid; fine regions split on the mesh's finest
  plateau and by distance alone; tropical cyclone tracks come from the run's own fields.
- `mesh-plan --physics-suite` prices (and with `--run` forecasts) the suite the run will use.
- An hrrrv5 init on a stock install fetches the fork-static datasets its geography root lacks from their pinned
  public sources (size and SHA-256 checked) before it refuses; `doctor` reports the fork-static geography.
- A missing CuPy at the forecast and init doors names the GPU extra to install.

Changed:
- The derivative doors (`tangent`, `adjoint-test`, `sensitivity`, `param-grad`) refuse a suite with no derivative
  by name and with the reason, before any card or download: every WOOF-route column suite, and the MPAS-A suites
  other than `hrrrv5` and `gfs_v17`. `gfs_v17` runs in its own window (Added, above); with an engine that has no
  GFS v17 derivative package, or where it cannot be imported (no CuPy or no card), or whose twins leave a piece of
  the step uncovered, it is refused by name, and the reason says how far the twins go.
  The live tape refuses a capture made on another suite or with another SA-TKE-EDMF option set.
- The dry-air mass diagnostic runs one thread per column, and WOOF-route phases read their scheme health words in
  one drain before the phase returns; forecast output is unchanged.
- The history writer's queue depth (frames in flight, the bound, the step's slot wait) is a
  `forecast.output.history.queue` mark on the run timeline.
- History frames are written by one long-lived writer process per forecast that reads the assembled frame in
  place from a tmpfs frame map (no spool copy, no writer start per frame). Every chunk is compressed on every core
  ahead of HDF5. Chunks HDF5 writes inside a write go straight in, in its own order; those it holds in its chunk
  cache go through that cache with their bytes already made. So the default file is HDF5's own file: the same
  SHA-256 as the candidate's on 60 km L127 frames with and without the `xtime` clock, with ocean and wind-farm
  fields, through both writer routes, and on the real 15 km L127 frame. `WOOF_HEX_HISTORY_FLUSH_POINTS=on`
  (experimental, off by default) also writes the cached chunks straight; values, header and properties stay
  HDF5's, but the layout can move by a few KB (a 60 km frame with its clock was 1,536 B larger). The writer starts
  on the first field while the rest of the frame is still being copied into the map. A `--wind-farms` frame is
  written again (the encoder had refused its wind fields), a frame that cannot get map room fails by name at
  `WOOF_HEX_HISTORY_ROOM_WAIT_SECONDS` (it waited forever), a full disk is named with its folder and free bytes
  (it said "NetCDF: HDF error"), and a writer that dies gives its frames' tmpfs maps back. The durable
  mark follows the last byte; the whole-file SHA-256 follows the mark. Frames and boundaries leave rank processes
  through reusable shared memory and, from other hosts, a data link per rank received in parallel; fields are
  assembled one by one as they arrive. When the writer falls behind, the forecast waits with one plain line and the
  seconds land in `wall_accounting.history_slot_wait`; the output memory bound is printed at start.
  `WOOF_HEX_HISTORY_PIPELINE=off`, `WOOF_HEX_FRAME_STREAM=0` and `WOOF_HEX_BOUNDARY_STREAMED=0` restore the old
  paths. The store follower keeps an hour when its durable mark appears.
- History files reach the disk with `O_DIRECT`, through no page cache: the writer processes start HDF5 with the
  package's own file driver `gpuwm_direct` (built into the history encoder library), which keeps every rule of
  HDF5's `sec2` driver that decides a byte or an address, so the file is HDF5's own file. Compressed chunks go to
  the disk from reused aligned buffers on 8 threads; small writes are held as whole pages (at most 128 MiB) and
  written the same way at close. The driver holds at most about 1.1 GiB in the writer (one pool of 1 GiB of aligned
  buffers counted at their allocated size, and the held pages), counted in the printed output memory bound. The
  whole-file SHA-256 after the durable mark drops each block from the page cache once hashed, so a frame leaves
  none of its file there. A probe writes one file through the driver before the first frame, and each history file
  first rewrites its own first page with one `O_DIRECT` write; a build, process or disk without it writes with
  `sec2` (starting the writeback behind it with `sync_file_range` where the process has no driver) and says why in
  one line. HDF5 loads the driver only from a folder this user alone can write. A failed frame names the errno the
  driver met (a full disk with its folder and free bytes; any other disk error by name) where it said "NetCDF: HDF
  error". A write with no memory for its aligned buffer goes through the page cache as `sec2` writes it (the same
  bytes, said in one line) instead of aborting the writer process. The hidden temporary file of a writer that died
  is removed when the next writer on the host writes in that folder. The MPAS
  route's stream bridge does not write through HDF5's file driver, so it refuses `gpuwm_direct` by name and takes
  the writeback route. `WOOF_HEX_HISTORY_DIRECT=behind|off` chooses the `sec2` routes;
  `WOOF_HEX_HISTORY_DIRECT=image` (experimental, off by default) has HDF5 write a tmpfs image that is copied to the
  disk with `O_DIRECT` (it holds the whole file in memory). A real 15 km L127 frame (13.5 GB) is written in about two thirds of the previous writer's time, with the same SHA-256.
- **A large start spends less host time before the cards work, and builds the same words.** Measured on the 15 km
  globe (x1.2621442, 55 levels, four same-host ranks) with the job held to 8 cores of a busy 192-core host, three
  alternating pairs of runs: from the command to the launch of the rank processes 94.7, 104.4 and 89.5 s before,
  87.0, 94.7 and 74.5 s after; the payload projection 27.6 to 38.0 s before, 17.5 to 20.8 s after; host CPU
  418 to 504 s before, 366 to 440 s after. `woof hex init` on the same mesh: the door's work outside the init
  engine 64.7 s before, 36.3 s after (condensate balance 29.7 to 12.1 s, the output's SHA-256 27.6 to 18.3 s); the
  engine's own 139 to 189 s is not changed here. One card at 60 km shows no measurable change in time to the first
  step (one run each on a shared card: 35.6 s before, 38.3 s after): that start is card work. What changed:
  - the classic netCDF reader swapped each 16 MiB block with `ndarray.byteswap`, which keeps the interpreter lock
    for the whole call, so blocks read on many threads were swapped one at a time; they are swapped by NumPy's
    byte-reversing copy, which releases it;
  - `cpu_budget.available_cpus` re-read the container's quota files for every blocked host copy (3.3 s of the
    main thread at 15 km); a reading is reused for five seconds, and affinity is still read every time;
  - the payload projection opened a worker per field up to the host's core count (about 150 threads on 8 cores)
    and sorted every partition's id list under the lock to look for a repeated id; its pool follows the CPUs the
    process may use, and the repeat check marks flags instead of sorting;
  - the halo tables were built twice from the same layouts, and two pool hydrations that start together each
    hashed every payload file (30 GB at 15 km, twice); each is done once;
  - the kernel plan's compile pool is held to the container's CPU quota, which affinity does not show;
  - the init door's condensate balance solves its blocks on host threads from the classic file's stored words and
    writes each block's words from its own thread (netCDF4 still serves a file that is not classic netCDF, one
    thread, and Windows); a file of 1 GiB or more is read on a second thread ahead of its SHA-256.
  Identity: every array handed to the ranks or the dycore (38,672 at four ranks, 1,114 on one card) and every
  rank pool file (586) has the SHA-256 it had, at 60 km (x1.163842) and at 15 km; the 60 km and 15 km init files
  have the SHA-256 they had.

Fixed:
- When woof's on-demand download of an engine it serves from its release bundle fails (another build served,
  an HTTP error, a SHA-256 mismatch), the refusal now names woof's own reason, the engine and the remedy
  (`woof fetch-bridges`, or `WOOF_BRIDGE_ASSET_URL_BASE`) on one line, instead of only "not found".
- A global row resumed from its own checkpoint (`woof hex global ... --forecast-arg=--restart-from=CHECKPOINT`) runs:
  the previous forecast folder is moved aside and the checkpoint is read from there. Before, the resume was refused
  because the forecast folder already existed.
- `init-source --lead-hours H` on an RRFS-GFS blend (a time-lagged start from an earlier cycle's forecast hour) was
  refused by the RRFS intermediate's hours rule, after the whole GFS half had run. One start hour at a lead is now
  admitted; a boundary series must still start at hour 0 and be contiguous.
- **A regional storm merge on `gfs` (`woof hex regional --source gfs --storm-merge gfs-pressure ...`) runs through
  to the forecast.** Three stops met it, each after the mesh: the donor was composed with no in-band surface
  supplement ("missing native_surface"), the init stage read a table-road decode receipt that a start on the
  composition road never writes, and the plan named the row's hourly table step where the composition writes a
  boundary every 3 h. The donor now takes its source's in-band role on its own files
  (`woof.fetch_routes.in_band_supplement_role`; a donor without one, HAFS, still names its roles with
  `--storm-merge-supplement`, and a role the caller binds is kept), and the TC vortex merge binds it the same way; a
  composition start builds its init on the source's own soil (`--soil-remap off`, as any start without a staged
  cold-soil donor); and the plan states the step the road writes, refusing a different `--boundary-interval-hours`
  by name. The merge program `rw_storm_merge` is in no wheel: the plan now stages it from the installed woof
  release's bridge bundle, or refuses before the mesh naming `woof fetch-bridges --partial --artifact
  rw_storm_merge` and `GPUWM_STORM_MERGE_BIN`; it had stopped after the mesh asking for a source build. The init and
  step changes hold for `--source-parameters`, which takes the same road. Plans and runs that take no composition do
  not change.
- **A region's lateral boundaries carry the driving model's water vapour on every boundary road.** A global row with
  a mapped composition (`gfs`) reaches a region through its table leads (its Vtable's RH, `use_spechumd: no`) unless
  composition is asked for, and through the composition (SPECHUMD) with that road's own first guess otherwise; the
  plan applied this to the start row only. The boundary row kept the composition road with the table road's switch,
  so on `woof hex regional --source rrfs` (its default GFS boundaries) and on any `--boundary-source gfs` split
  from the start (another start row, or another `--boundary-cycle`), every boundary file's `lbc_qv` was 0 and the
  boundary zone dried out. This was so in every release from 0.4.12, the first with the `rrfs` row, through 0.6.1;
  0.6.2 stopped these runs earlier, at the intermediate stage, until the 0.7.0 line reopened the road: `regional
  --point 46.25,-93.65 --source rrfs --cycle 2026-11-25T18 --hours 6` (the default 937.5 m point row, 57,810 cells)
  wrote three boundary files, every `lbc_qv` 0 at all 2,738 boundary cells, and the Minneapolis cell's 2 m dewpoint
  fell from 17 F to -94 F in 3 h. That road also wrote a boundary every 3 h where the plan asked for one every hour.
  Both series now go through one rule; a split boundary series takes no cold land donor. The same command writes
  seven hourly boundary files whose column water vapour at the 2,738 boundary cells is a median 1.000 of the GFS's
  own (its specific humidity integrated over pressure; 5th to 95th percentile within 0.93 and 1.07 at 18Z, 21Z and
  00Z), and the Minneapolis cell, which lies in the boundary zone, holds a 2 m dewpoint of 3 to 4 F from the first
  hour on, where the GFS boundary carries 1.09 to 1.13 g/kg at the lowest level. `lbc`, `lbc --stream`, a producer
  suite's boundaries and `init` refuse by name a first guess read with `use_spechumd no` that carries SPECHUMD and
  no RH, and the boundary door refuses, and sets aside, a boundary file whose `lbc_qv` is 0 at every cell and level.
  Plain `--source gfs` and the country door do not move: from an install with this change, a 6 h run of each
  (`regional --point 46.25,-93.65 --source gfs`, 57,810 cells; `country --point 46.25,-93.65 --radius-km 300
  --fine-dx-m 3000`, 41,071 cells; a 24 GB card) wrote every history and diagnostic variable identical to the run
  before it (1,778 and 1,757 variables; only each file's own id differs).
- The one-card door prices a `tempo_edmf` (WOOF-route) run from its measured runs at every mesh size and level
  count, drag off and on, and the same-host gate prices several rank processes of one such member on a card the same
  way. With one mesh size a level count, the door had scaled the 60 km runs through zero columns, so 120 km at 127
  levels (`l127-v2` and `l127-v3`) was priced 14,044 MiB required against card peaks of 19,428 to 19,560 MiB, and
  21,040 MiB with `--ngw` against 26,614: a card with room between the price and the peak admitted a run that then
  ran out of memory. The price is now the larger of each level count's runs and a line through the completed runs
  (9,152 MiB plus 2,098 bytes a column a level), plus the one 10 % margin: 120 km at 127 levels needs 21,516 MiB
  free (29,275 with `--ngw`), 120 km at 55 levels 15,025 (17,288 with `--ngw`; that run held 14,370), 60 km at 55
  levels 29,899 (its largest run held 27,181), 60 km at 127 levels 55,861 (the line: a 3 h run measured 45,256 MiB
  on a 96 GB card, 53,140 with `--ngw`). Two rank processes on one card are never priced under the member alone at their columns
  plus what a second process was measured to add (two 120 km 55-level ranks held 18,338 MiB, 23,251 with `--ngw`).
  A refusal names the runs and the ways on: more cards, a larger card, or a smaller `--memory-margin`.
- `mesh-plan --global-mesh` prices a run with `--fullstep-local-timestep` (the shadow, its default mode) from that
  mode's own measured runs: one card, 55 levels, both physics routes, graded globes of 14,090 to 227,074 cells on
  32 GB cards and of 14,090 and 56,610 cells on 16 GB cards (1 h from GFS 25 Nov 2026 12Z). It had priced the
  shadow as the fixed step, whose curve for the GFS cold-start recipe (`convection_permitting` with
  `hrrr-like-aerosol`) carries one 96 GB run's ratio to the plain suite down to every smaller size, so a 32 GB card
  was asked 23,720 MiB for the 240 -> 60 km globe (14,090 cells) whose forecast held at most 4,266 MiB, a smaller
  card refused or queued it, and one card refused the two 60 -> 15 km globes outright (asked 52,251 and 65,113
  MiB; their runs held 20,434 and 23,992 MiB at 180,994 and 227,074 cells). The price is now straight between
  the shadow's measured sizes, from the runs measured with the card memory nearest the card's from above, plus the
  one 10 % margin; never under device admission, what the forecast door asks at its start or the fixed step's own
  runs (the next entry), and, more than 1 % past the largest run, never under the fixed step's price. On a 32 GB
  card the 14,090-cell globe asks 7,919 MiB (the door's own ask at its start), 120 -> 30 km (56,610 cells) 11,335
  (the door's ask there, which prices the shadow with the card's legacy row), and the two 60 -> 15 km globes 22,477
  and 26,393; on a 16 GB card 7,919 and 11,335. On the WOOF-ArWen route (`arwen_mpas_column`) the shadow held more than
  its fixed-step price at the smaller globes and is now priced over what it held: 11,722 MiB at 14,090 cells on a
  32 GB card (held 10,656; the fixed-step price was 8,353) and 5,933 on a 16 GB card (held 4,424, and 5,394 at the
  fixed step; 2,380), and 24,326 and 28,111 MiB at the two 60 -> 15 km globes on a 32 GB card, over the fixed step's
  runs there. `--fullstep-lts-mode active`, cards over 32 GB, other level counts and strict numerics keep the price
  they had.
- On one card, the fixed step on a graded globe is priced from its own measured runs, by `mesh-plan --global-mesh`
  and, on the WOOF-ArWen route, by the forecast door's ask at its start: 1 h from GFS 25 Nov 2026 12Z, 55 levels,
  `arwen_mpas_column` and the GFS cold-start recipe (`convection_permitting` with `hrrr-like-aerosol`), the
  14,090- to 227,074-cell globes on 32 GB cards and the 14,090- and 56,610-cell globes on 16 GB cards. On the WOOF-ArWen
  route the door had asked a 32 GB card for 5,183, 8,418, 14,875 and 17,224 MiB at 14,090, 56,610, 180,994 and
  227,074 cells, where the fixed step's runs held 10,656, 12,364, 22,116 and 25,554 MiB, and a 16 GB card for 2,380
  MiB at 14,090 cells, where the run held 5,394: a card with room between the ask and the peak was admitted for a
  run that could run out of card memory, and the plan was under the runs as well (8,353 MiB at 14,090 cells and
  21,884 at 180,994 on a 32 GB card). The door now asks a 32 GB card for 11,722, 13,600, 24,328 and 28,109 MiB at
  those sizes and a 16 GB card for 5,933 and 7,940 at 14,090 and 56,610 cells, and the plan the same within 2 MiB
  at its predicted cell counts; with
  `--fullstep-local-timestep` (the shadow) the door asks no less than the shadow's runs and the fixed step's. For
  the GFS recipe on 32 GB cards the plan had carried one 96 GB run's ratio to the plain suite down to every smaller
  size: it asked 23,720, 29,350, 52,251 and 65,113 MiB at those four sizes (one card refused at the two largest),
  where the runs held 4,266, 9,856, 20,408 and 23,966. It now asks 7,919, 11,335, 22,448 and 26,364 MiB, and a 16 GB
  card 7,919 and 11,335 at 14,090 and 56,610 cells (it had asked 7,198 and 13,154; the runs held 3,254 and 6,894).
  The rule is the shadow's, from runs measured with the card memory nearest the card's from above (a card's own runs
  first where they reach the size): straight between measured sizes plus the one 10 % margin, never under a measured
  run, device admission or the door's own ask at its start (read as the door reads it: with the card's legacy row
  for an experiment profile or the shadow; the plan had read a compact row there, 10,162 MiB at 56,610 cells on a
  32 GB card against the door's 11,335, and asked the shadow 10,831), and more than 1 % past the largest run never
  under the price before.
  Cards over 32 GB, other suites and level counts, strict numerics, `--fullstep-lts-mode active` and several cards
  keep the price they had. Pricing only: a 14,090-cell WOOF-ArWen leg from an install with this change wrote both frames
  byte-identical to the leg before it (16 GB card).
- A broken install, whose `woof/hex/cuda_driver.py` is not the source the full-step LTS shadow was audited against,
  is refused before anything is prepared when the shadow will run: by `mesh-plan --global-mesh` (before the price,
  the mesh, the static and the initial conditions) and by `forecast` on both physics routes (before the device
  admission and the step binding), naming the file and both digests. It had passed the plan and built the mesh,
  static and initial conditions, and refused only when the forecast built its driver on a card. The check when
  the forecast starts stays.
- **Under `--geometry 2` the mesh generator's build receipt reports each region's spacing as built.** Its
  `region_attainment` row was read on geometry 1's spacing blend, not on the ramp the mesh is built under: the
  Mesh Studio multi-hazard design (2.25 / 3 / 3 km asked) was reported at 3.071 / 3.894 / 3.966 km, unmet, while
  the built grid's median cells inside the three regions are 2.246 / 3.006 / 2.986 km. The row now reads
  2.250 / 3.000 / 3.000 km, within 0.5 % of those medians, and `rw_mpas_mesh --dry-run` prints it under geometry 2
  as well. The grid is unchanged, and geometry 1 writes the same bytes. The bundled `rw_mpas_mesh` is rebuilt
  (release `engine-bridges-v0.7.0`).
- **Soundings, the CIN maps and the composites take CAPE, CIN, LFC and EL from the parcel's dominant buoyant layer,
  and CIN is the negative area from the parcel's start up to that layer's LFC.** A parcel with no LFC has no CIN:
  "--" on the sounding, blank on the sbcin, mlcin and mucin maps; the composites read it as 0. Before, the sounding
  printed SHARPpy's sum of every negative layer below 500 hPa, the stable air above a shallow cloud's top included,
  and the maps summed every negative layer up to the topmost buoyant layer. Every sounding carries the legend line
  "CIN: below LFC of main buoyant layer" (renderer patch 0018).
- **The EL maps and planes are the same dominant layer's top, missing without an LFC.** They gave the top of the
  highest buoyant layer, often a thin one aloft. A CIN, LFC or EL map with nothing to draw says "No parcel reaches
  its LFC" ("No equilibrium level reaches 4 km" for the EL), no longer "No values to plot" (renderer patch 0019).
- **A parcel that starts saturated has its LCL and LFC heights, and a buoyant layer whose EL is not above its LFC,
  or that holds no positive area, is no longer the parcel's layer** (renderer patch 0020).
- **The skew-T shades CIN only from the parcel's start to its LFC and CAPE only from the LFC to the EL; a parcel
  with no LFC is not shaded.** Before, every stable layer of the trace up to 100 hPa was shaded as CIN, also under
  a table reading "--" (renderer patch 0021).
- **A sounding taken against the Bunkers left mover (`sm=blm`) keeps the true right mover in its Bunkers Right
  row**, on the drawn board and in the tables JSON, and the left row reads "Bunkers Left (SM)". Before, the chosen
  motion was written over the right row, so the left mover was printed in both, and the JSON gave the right mover's
  value under the label "Bunkers Left" (renderer patch 0022).
- **The mixed-layer parcel is the pressure-weighted mean of its lowest 100 hPa**: its potential temperature and mixing
  ratio, each hPa of air weighing the same, on the soundings (renderer patch 0023), the maps and point meteograms
  (renderer patch 0024) and the globe store's mixed-layer rows. Before, SHARPpy's "exact" mean averaged the level
  values, so where a column has many thin levels near the ground that air counted several times over. On the 60 km
  globe (x1.163842, 55 levels, GFS 2026-11-26 18Z, +0 to +6 h) the store's ML CAPE moved to a median 0.90 to 0.95 of
  its old value where it was over 100 J/kg; on the soundings at 202 points ML CAPE moved by a median of +4 to +5 %
  (they now average the mixing ratio itself, no longer the dewpoint), and every profile, surface-based and
  most-unstable parcel stayed the same. Of the 99 maps the front door draws for that run at +6 h, 97 are
  byte-identical, every surface-based and most-unstable map among them; the ML CAPE and CIN maps move, the point
  meteograms' ML CAPE to a median 0.85 of its old value at 52 points over 100 J/kg. Since renderer patch 0025 (next
  entry) a point reads one ML CAPE on its map, its meteogram and its sounding.
- **One parcel for every map, point sounding, meteogram and click sounding** (renderer patch 0025). The CAPE, CIN,
  LCL, LFC and EL maps and the composites built on them, the point soundings and meteograms and the click soundings
  all lift the click soundings' parcel, SHARPpy's parcel trace as sharprs `parcelx` lifts it, on the column's own
  levels, and a run's one column is no longer put on 25 hPa levels before its click sounding lifts it. Before, one
  column was lifted three ways: the maps in 10 hPa pressure steps, the point soundings and meteograms along a MetPy
  moist adiabat, the click soundings by SHARPpy's trace on 25 hPa levels. On the 60 km globe at +6 h, with the same
  native column at 202 points through the point soundings and the click soundings, the mixed-layer CAPE was a median
  84 J/kg apart at the 56 points over 100 J/kg; now the surface-based and mixed-layer CAPE and CIN are identical at
  all 202 points (within 0.05 J/kg), and the most-unstable CAPE at 181; at the other 21 the point keeps its floor of
  the surface-based or mixed-layer CAPE, which the most unstable parcel's is under (by up to 52 J/kg). With patch
  0025, 91 of the 99 maps the front door draws for that run at +6 h are byte-identical; the surface-based,
  mixed-layer and most-unstable CAPE and CIN maps, the 0-1 km EHI and the fixed-layer STP move.
- **The globe store's sea-level pressure is reduced from the model's own ground at every height** (the vertical
  grid's lowest interface), no longer from the static file's terrain, and no cell over ground above 1,500 m is left
  empty. On the 60 km globe the 7,330 high-ground cells (Greenland, Tibet, the Andes, the Rockies, East Africa,
  Antarctica) now hold 975 to 1,053 hPa, and every other cell is unchanged within one coding step (0.01 hPa).
- **The globe store leaves the surface heat fluxes out of +0 h**, as it does radiation: at lead 0 they are the land
  model's first call on the initial state, not a forecast flux. They are written from +1 h.
- **`rw_mpas_store check` (`globe-store --check`) accepts exactly the rows the writer leaves out of an hour by
  design**, by asking the writer's own rule. Before, it exited 1 at every +0 h with 0 misses, and the door let
  that set through by hand; the door now reads check's exit code as it is. On the 60 km globe every hour 0 to 6
  checks with rc 0 and 0 misses.
- **A TEMPO run whose frames have no radar field gets its radar in the globe store**: for a frame with TEMPO's
  hydrometeors and no `refl10cm` (an `hrrrv5` run without `--history-field refl10cm`), the writer computes the 10 cm
  reflectivity on every level, composite reflectivity, echo top and the column maximum with TEMPO v3.2.5's own
  diagnostic and the run's hail setting, and each row's source says it is computed. Before, such a store had no
  radar. On the 20 km TEMPO globe (1,472,532 cells, 127 levels, +12 h), whose frames do hold the model's field, the
  computed composite against the model's own reads correlation 0.99997 and RMSE 0.056 dBZ. A frame of another
  microphysics gets none: on the 60 km globe with Thompson (the default suite) the computed composite against the
  model's own column maximum read RMSE 4.6 to 5.2 dBZ and fewer than half its cells over 30 dBZ, so the default run's
  store is unchanged in its radar rows.
- WOOF-route runs with a surface service (a surface series beside the run, or `--ocean-mode prognostic` or `pwp`)
  no longer stop at their first Noah-MP call. The sea-ice hook took the step's Noah-MP census from the engine's host
  layout cache, which the engine's device-resident layout never builds, so the call ended in an AttributeError.
  The census is now the surface service's own classification, which every water or ice conversion refreshes; it
  is still checked against the census the engine publishes.
  On the column-suite rows (`--physics-suite`, e.g. `tempo_edmf`) the history frame now carries that service
  too: once ice formed or melted, the next frame was checked against the starting classification and the run
  stopped ("metadata surface classification changed"; on the 60 km mesh the sea-ice count rose by 113 columns in the first hour),
  and the frames lacked the SST, skin SST, deep-soil and ocean fields the frozen WOOF-ArWen rows write.
- `--columns` (on `levels` and `globe --levels`) works on a history of the MPAS-physics route. Its level planes take the cell-centre winds from MPAS-A's `uReconstructZonal` and `uReconstructMeridional` where the history has no `u_zonal`/`v_meridional` (`engine-patches/rw-mpas-levels-mpas-winds.patch`, built into `rw_mpas_levels`; the hour's marker names the carrier), so u, v, wind speed and the wind barbs are written for that route as well; its columns are written without reflectivity, which that route's history does not hold, and the summary line names it. Before, the columns refused "the level planes offer no u". A failed `style` or `index` step of the columns is named as that step, no longer listed as hours -1 and -2. `levels` and `--levels` take the vertical grid from the init the run's forecast receipt names when the run folder holds no zgrid file, as the store and the products already did; on a run folder of that route `globe --levels` refused every hour "ter: variable not found". The tile folder's `manifest.json` names the levels and columns once they are written after the tiles; before, a new folder's manifest, written while tiling, named neither.
- A 127-level globe with its lid at 45 km now damps the winds of its top levels. That grid's declaration (vertical-spec/v1)
  carried no runtime settings, so its forecast had no Rayleigh damping of u and no top diffusion, and its w-damping
  started at the door's 22 km instead of the declaration's 35 km. A new schema, vertical-spec/v3, carries the sponge
  alone, without the v2 block's legacy radiation, so it runs on `tempo_edmf` (RTE+RRTMGP) as well. The packaged
  `l127-v2` (`--vertical-spec l127-v2` on `global` and `s2s`) is the same grid with Rayleigh damping of u on the top
  6 levels at 5 days, top diffusion 0.2 on the top 8 levels and w-damping from 35 km. On a 120 km run of that grid
  (`tempo_edmf`, GFS 2026-11-25 12Z, against the GFS 0.25-degree analyses) the global-mean wind speed at 1.5 hPa runs
  +1.14 m/s fast at +6 h and +1.71 at +12 h, against +1.94 and +2.61 without the sponge; the temperature error from
  1.5 to 10 hPa is the same to within 0.01 K or smaller. The remaining excess is the top levels' polar-night jet speeding up faster
  than the analysis: `tempo_edmf` has no non-orographic gravity-wave drag. A v1 declaration keeps its digest and runs
  as before; the global door says in one line when a lid at 40 km or higher has no sponge. The regional door refuses
  a declaration with forecast controls, which it never ran.
- The 127-level globe has a grid whose lid does not run its top winds fast: `--vertical-spec l127-v3` (`global`
  and `s2s`). On `l127-v2` the rigid lid sits at 45 km, inside the stratopause, and reflects the waves that reach it
  (zonal wavenumber 1 first: the diurnal tide in sunlit latitudes, the planetary wave of the polar night), so the
  top ~2 km carry them about twice as strong as the analysis while the zonal-mean flow is right. `l127-v3` keeps
  `l127-v2`'s levels up to 26.3 km and spreads the other 31 to a lid at 66.3 km (1.4 km layers at 45 km), with
  the same sponge on its own top levels. On a 120 km `tempo_edmf` run (GFS 2026-11-25 12Z, against the GFS
  0.25-degree analyses) the global-mean wind speed at 1.5 hPa runs +0.49 m/s fast at +12 h (RMSE 2.68) against
  +1.71 (5.83) on `l127-v2`; the temperature RMSE from 1.5 to 10 hPa is lower at +6 and +12 h (1.5 hPa 1.65 K
  against 4.32), and the temperature bias at 3-10 hPa is 0.05-0.4 K warmer. Measured on one 120 km case over
  12 h; not yet run at 60 km. `l127-v3` is the 127-level grid the door's help and notes name; `l127-v2` keeps
  its digest, stays selectable by name and runs as before; the global door says in one line when a sponged lid lies at 40-50
  km. No damping at a 45 km lid removed the excess without slowing the winds at 3-5 hPa.
- An init for a grid whose lid is above 50 km keeps the analysis above 1 hPa. The GRIB decoder kept isobaric levels
  only down to 100 Pa (WPS's default PMIN), so GFS's levels from 0.7 to 0.01 hPa were dropped and the init
  extrapolated above 1 hPa: on the 66.3 km grid its top level started 36.6 K too warm against the analysis (global
  mean), 1.3 K with every level kept. Every grid with its lid at or below 50 km decodes as before; a source decoded
  without the isobaric writer is refused for such a grid.
- Experimental, off by default: the eddy sponge, `--dynamics config_rayleigh_damp_eddy_levels=N` with
  `config_rayleigh_damp_eddy_timescale_days` on the WOOF-ArWen route (`--physics-suite`, e.g. `tempo_edmf`; the MPAS
  suite route refuses it by name): Rayleigh damping of the top
  N levels' departure from the zonal mean (2-degree latitude bands, exact integer band sums), leaving the zonal-mean
  flow alone; same-host ranks add their band sums before damping (checked with two rank threads on the CPU, not run
  on cards). On `l127-v2` (120 km) it cuts the 1.5 hPa speed excess at +12
  h from +1.71 to +0.68 m/s with 6 levels at 1 day and to +0.06 with 12, but it also removes the analysis's own
  waves: the 1.5 hPa speed RMSE rises (5.83 to 6.02 and 6.15), and with 12 levels or more the winds at 3-5 hPa slow
  (3 hPa speed bias -0.87 against -0.18 at +12 h). Refused on a limited-area mesh.
- Same-host ranks cache the engine's device-keyed factories again. The rank scope re-cached only functools caches, so every rank copy of a `woof` `cuda_cache` factory ran uncached: RRTMGP's McICA jump tables were rebuilt for every radiation chunk (a warm radiation call 175-272 ms becomes 70-72 ms at 120 km on two ranks), and the reflectivity and MYJ surface tables were uploaded on every call. Needs gpuwm 3.0.8's `cuda_cache_parameters`; 0 bytes changed.
- Same-host ranks (`--samehost-devices`) start again: every such run stopped before its first step with "installed() got an unexpected keyword argument 'tables'" after the halo tables were handed on to save a second build.
- A 15 km 127-level history frame no longer takes about five minutes to write: the parallel deflate store no longer
  fills with chunks no one claims (on the 26 Nov 15 km frame, 450 to 527 of 707 chunks fell back to one thread);
  now every chunk is compressed ahead, with no misses and no orphans.
- **On several cards the monotonic limiter's species a pass now follows the cards, chosen before the run.** It was a
  fixed 7, so `tempo_edmf` at 15 km and 127 levels on eight 96 GB cards ran out of memory at step 2. The door now
  takes, once for every rank, the widest width up to today's 7 at which every card's price fits its free memory (the
  one-card law: whole species' transport workspaces in what the largest rank leaves free) and prices each card at
  it; where no width fits it refuses in seconds. 55-level runs keep 7 and today's schedule; the receipt names the
  width and why. On the MPAS route the ledger rows price one width, so the width stays 7 there.
  `WOOF_HEX_LIMITER_BATCH` and `WOOF_HEX_LIMITER_SPECIES_PER_PASS` still decide when set.
- **`woof hex render` on a plain pip install ends with its soundings and exit status 0.** No wheel carried
  `rw_soundings`, so a render made every map and exited 1 with "DOOR soundings missing for N hour(s): ...
  RendererUnavailable: the sounding renderer (rw_soundings) is not built or not found" (0.6.2 too). The wheel
  now bundles it beside the renderer (built with it from the same patched source, release
  `engine-bridges-v0.7.0`), and the column store the render, products and export doors write points woof at
  it (`$WOOF_SOUNDINGS` and `$WOOF_HEX_RW_SOUNDINGS` still win). `woof hex doctor` names it.
- **A run on several cards no longer stops rank 1 when its physics names an engine cumulus.** With
  `config_convection_scheme=cu_kain_fritsch` or `cu_tiedtke` on any suite, or with the `tempo_edmf` suite, the rank
  processes (the Linux default) started without what the forecast process registered when it resolved the physics,
  and rank 1 stopped with "convection request ... is not one of ...". Each rank process now registers it before its
  mesh bind. `tempo_edmf` at 60 km on 2 and 4 cards writes the same history, value for value, as on one card.
- **TEMPO in correct mode, the default, no longer makes water where its depletion limiters act** (correction TP7,
  v3.0.3 and v3.2.5): a limiter that scaled one part of the rain-snow or rain-ice collection left the other parts
  whole, so the column gained water. The whole collection is now scaled by the one ratio. Exact mode keeps the
  upstream text byte for byte; `config_physics_correct_skip='TP7'` runs the upstream limiter in correct mode.
- The 120 km adjoint row (`hrrrv5-x1.40962`) asks the host memory its own check holds, 110,592 MiB. It asked
  81,920 MiB, so a host with 82 to 100 GB free was admitted and could run out of memory.
- Every door that counts cards (the forecast door's rank admission on both routes, the plan, `mesh-plan`, the
  ensemble door's `--cards-per-member auto`) keeps 10 % over a rank's price, as the one-card door does over a run's
  peak: on empty 96 GB cards 24 km needs 2, 15 km 4, 13 km 5 and 10 km 8. A split that would fill its cards runs
  only with the explicit `--memory-margin`, which the refusal names (15 km on 3 cards, tempo_edmf at 15 km and 127
  levels on 8); WOOF-route ranks are priced at the init's level count.
- A history frame of an WOOF-route suite (`tempo_edmf`) labels every species of the run's own row with its units
  and long name, and its `refl10cm_provenance` names the run's microphysics; frames had labelled only the six WSM6
  species and named WSM6.
- `woof hex global --devices 0` (one named card) runs the forecast alone on that card. It stopped on the same-host
  path, which needs two rank devices.
- Every door that counts cards for an MPAS-route globe (the plan door, `mesh-plan`, the lease helper and the ensemble
  door's `--cards-per-member auto`) reads the rank ledger: on empty 96 GB cards the 24, 15 and 13 km globes need 2, 4 and 5 cards. The plan
  door said 3, 6 and 7.
- A rank process lets go of each halo round's fields once the round's fence is queued, as rank threads do. It kept
  them until the next step: at 60 km two ranks sharing a card held 14,516 and 14,452 MiB, now 12,040 and 12,138 MiB,
  and the forecast is the same. `WOOF_HEX_HALO_FIELD_RELEASE=completion` keeps the old behaviour.
- `tempo_edmf` (and any TEMPO selection on the WOOF-ArWen route) on several cards with rank threads
  (`--samehost-ranks threads`) stopped at step 2 with an illegal address: the engine keeps one TEMPO runtime per
  process (its device tables, compiled module and column work area), so the second card's rank used the first
  card's. Each rank now holds its own, as it already did for the other engine caches that omit a card; rank
  processes, the default, and one-card runs are unchanged.
- A generic-seam selection whose engine plan transports a scalar the microphysics selector's declared row does not
  (SA-TKE-EDMF's `tke_edmf`) sizes the scalar block from the plan's row and starts that scalar where the engine does
  (0.2 m2 s-2). It stopped at its first step ("the selection's species row ... not the scalar block ..."). Every
  other selection's block is unchanged.
- The 120 km full-physics adjoint row (`--row hrrrv5-full-x1.40962`, and rows made with `--suite hrrrv5-full` on a
  global mesh) runs the cloud scheme's tangent in double precision (`ti2.tlf.cubin`), as the default 120 km row
  does. It ran the float32 dual-number tangent against the block reverse, whose partial derivatives are double, so
  the two sides differed by a fixed rounding of each coefficient that does not change sign with the test direction:
  `adjoint-test --row hrrrv5-full-x1.40962 --steps 1 --dot-directions 8` read 6 of 8 directions positive, mean
  +0.04 roundings at standard error 0.01, and failed the drift bar (0.6.2 printed the same numbers). The limited-area
  rows keep the float32 tangent. Measured on a 96 GB card with a 0.7.0 development wheel of 30 Nov 2026 (an earlier engine revision than the
  release), the changed row passed: 4 of 8
  directions positive, mean -0.00 roundings at standard error 0.01 (864 s, card peak 76,116 MiB, host peak
  102,024 MiB), while the float32 tangent on the same card still read 6 of 8 positive, mean +0.04, and failed the
  drift bar. The full-physics rows are offered.
- `--cumulus cu_grell_freitas` on the adjoint doors is refused by name before any card is taken. It ran a recording
  of about 12 minutes on a whole card and then stopped at sealing with a message that did not name the scheme: this
  release builds no Grell-Freitas derivative into any image (3 km hrrrv5 storm box).
- A physics selection the engine refuses at every positive boundary-layer cadence is refused when it resolves, in the
  engine's words, instead of passing `physics resolve` and stopping the forecast door a few seconds later at host
  preparation (exit 2, one line naming the error, the traceback written to a file). The column seam always runs a positive cadence, and gpuwm 3.0.6 refuses one
  for the scale-aware TKE moist EDMF boundary layer (`config_pbl_scheme=ccpp-tke-edmf`) and for the UW boundary layer
  with aerosol-aware Thompson. Selections the engine runs at the seam's cadence resolve as before.
- `woof.hex.initialization.assemble_prognostic_state` is vectorised: the hydrostatic iteration and the initial vertical momentum ran Python loops over every cell, level and edge slot. At 55 levels, 40,962 cells take 1.3 s, not 31 s, and 163,842 cells 7.4 s, not 127 s (one CPU host); every output word, and the first failure reported, is what 0.6.2 gave. On a CPU whose NumPy sends float64 `power` to SVML (AVX-512), the power is taken one value at a time so the words still match.
- An `hrrrv5` zoom globe started from RRFS no longer stops at the soil handover ("nonpositive soil temperature"):
  open-water columns the export leaves unset are handed over as missing. It stopped every such globe on 0.6.2.
- An RRFS region with GFS edges no longer stops with "a mapped regional source needs --from-plan": the mapped
  intermediate road takes the cull grid the regional door passes.
- A regional rerun in the folder of a killed run stops before its forecast, naming the folder, the output files it
  holds and the two ways on (remove `forecast/`, which keeps the earlier stages, or a new `--work-dir`). Before, it
  said only "the forecast stage exited 2", and the `FileExistsError` behind it was in a timings file.
- gpuwm 3.0.8's radiation helpers are admitted (its HRRR-suite memory work moved `rrtmg_lw.py`, `rrtmg_sw.py` and
  `rrtmg_mcica.py`, and later `wrf_ozone.py` for an opt-in ozone route that is off by default); on them every
  WOOF-route forecast stopped with "unknown or mixed woof execution source set".
- gpuwm 3.0.8's HAILCAST kernels are admitted: its stone model keeps its seven column arrays in a workspace the
  launch passes (one more kernel argument) instead of each thread's local frame. Hex pinned only the older bytes, so
  on that engine every forecast with cells of 4 km or finer went on without its HAILCAST hail fields. Both kernel
  generations are checked against the same 94 Fortran storm columns.
- The regional door passes the run's physics suite to the intermediate on every road (an `hrrrv5` region from
  HRRR was built with four Noah soil layers on 0.6.2), and the HRRR `--grid` box counts edges as well as cells.
- A column-store hour that fails is written again; one that fails twice fails the door, which names the hour.
- Manual 11.10's Grell-Freitas region command carries its `--work-dir`.
- **Several-card runs on the MPAS route are admitted from what their ranks hold.** A rank alone on its card is
  priced by a ledger (`woof.hex.mpasphys.rank_ledger`) from the partition's real columns instead of a curve through
  one-card runs. The 15 km globe (x1.2621442) was refused on two 96 GB cards as needing 487.5 GB on one card (the
  whole mesh on one card was asked 265.9 GB); it is refused there as 187.7 GB a card and admitted on four, where
  it ran. Runs of 132,000 to 590,000 columns a card were priced 4 to 14 GiB under what their cards held. The door
  says on stderr when it admits a rank under its comfortable size.
- With `--no-self-dot`, `tangent`, `sensitivity`, `param-grad` and `adjoint-test` still read the answer-check verdict
  kept for the same operator: a kept failing verdict makes the receipt read `valid: false` and `passed: false` (it
  read `passed: true` with `valid: null`). No window runs; a kept passing verdict leaves the receipt not checked.
- A recording made as several rank threads on one card (`record --ranks N`, the doors' `--record-ranks N`) seals and
  is cut into its rank plans. It was refused at sealing for the selected divergence damping every rank thread runs,
  though the windows of its rank plans run that kind with the owner-reduced row the split door adds; a one-card
  recording that runs the kind is still refused by name.
- `--reverse compiled` refuses a limited-area mesh by name before it takes a card. It is the global dry
  dynamical-core step, with no rule for the lateral-boundary driving, the specified and relaxation zones or the
  regional solve, and it took a limited-area `--grid` and differentiated a model with open lateral edges. A
  limited-area gradient runs on the default `--reverse window` with a limited-area row.
- On the experimental compiled reverse, the taped rules of two FCT limiter kernels
  (`fct_horizontal_low_order_scale_elem_v841`, `fct_finish_elem_v841`) take their clamp and positivity branches
  from the forward's float output, as their tangents and gather reverses already did. They recomputed those branches
  in double, so a Python call that runs the taped rules (`use_fast_gather=False`) gave a reverse that was not the
  transpose of the tangent: on the launch arguments of one step from the real 120 km start, the horizontal scale's
  taped rule differed from its gather reverse by 3.5e-02 and the finish's by 7.2e-03 (relative, in double). Both now
  agree with their gather reverses to 3e-17 and with the transpose of the tangent to 3e-15 on those launches (a
  32 GB card). The doors run the gather reverses, which are unchanged, and the forecast is unchanged.
- An `hrrrv5` forecast (and every suite that starts from its own producer) refuses by name, before it takes a card or
  fetches its physics tables, a start whose files lack the land-category dimensions the suite reads (`nlcat`,
  `nscat`), and names `woof hex init --physics-suite <suite> --geog <dir>` as the way on. Such a start (hex's own
  init with `--land-surface ruc`, which the four-level soil refusal used to suggest) took the card and the tables,
  then stopped on `KeyError: 'nscat'`; the soil refusal now names the producer's init for these suites.
- A recording on the derivative route (`record`, and the doors' recordings) runs the dynamical-core forms its
  derivative rows are of again. The 0.7.0 speed fold made the forecast launch re-tiled and fused acoustic and
  transport kernels by default, which have no derivative rows, so a fresh recording was refused at sealing. The
  two re-tilings get their own switches (`WOOF_HEX_ACOUSTIC_RU_CHUNK`, `WOOF_HEX_VERTICAL_FLUX_HOIST`, on by
  default; 0 gives the kernel each re-tiles, with the same output words), and the recording routes set these and
  the fold's three switches to 0. A forecast's own kernels are unchanged.

- **Starts no longer carry negative water vapour.** The init takes relative humidity from the source grid to the
  mesh with the sixteen-point stencil it uses for every profile field, as MPAS's init does. That stencil is not
  monotone: beside air whose relative humidity is 0 it returns values below zero, and the column made them negative
  water vapour (`0.01 * rs * relhum`) and built the density and the hydrostatic column from it. A plain `gfs` start
  on the 60 km globe (GFS 27 Nov 2026 06Z, the default suite) held 6,548 of 9,011,310 cell-levels of negative water
  vapour, down to -0.16 g/kg, and 2,522 down to -0.18 g/kg with `--physics-suite hrrrv5`; 7,912 of its 8,772
  negative first-guess values were at or above 100 hPa. The GFS relative humidity itself is never below zero
  (minimum 0 on all 34 levels). Relative humidity below zero is now read as zero after the horizontal step, as
  specific humidity and the hydrometeors already were, in the init of every suite and the RRFS suites' boundaries
  (both from gpuwm 3.0.8), in every other suite's boundaries (the bundled `rw_mpas_lbc`, rebuilt with the same
  change; release `engine-bridges-v0.7.0`; IN6 of the boundary door's correct mode, the default) and in the batched
  member init (`woof.hex.init_gpu`). The same two starts now hold none; only the 8,162 of 163,842 columns whose
  interpolated relative humidity went below zero change, with the vertical velocity of their neighbours, and a start
  without any, such as `regional --point 34.0,-118.3 --source rrfs --cycle 2026-11-27T06`, has the same value in
  every variable. A `gfs` region at Fairbanks (`regional --point 64.8,-147.7 --source gfs --cycle 2026-11-27T06`)
  had 3,413, 1,511 and 278 boundary values of negative water vapour in its first three boundary hours and now has
  none; only those three files' water vapour, density and vertical velocity change.
- **`woof hex lbc --physics-mode exact` writes the engine's exact boundaries.** `rw_mpas_lbc` reads a missing
  `--physics-mode` as correct, and the boundary door passed nothing in exact mode, so an exact series was written
  in correct mode (IN4 and IN5; IN6 with the rebuilt engine) while its receipt named no correction. The door now
  passes `--physics-mode exact` to an engine that speaks it: at Fairbanks the door's exact series is the engine's
  exact mode word for word, its 3,413, 1,511 and 278 negative values kept. In correct mode the door's receipt lists
  only the corrections the engine's own receipt names, so an older `rw_mpas_lbc` without IN6 shows it as a named gap.

Changed (speed; the written files are the same bytes):
- **The acoustic step and scalar transport take fewer kernel launches; every file is the same bytes, in fast and
  strict numerics.** On one card the divergence damping of an acoustic substep runs inside the next substep's
  momentum update; the acoustic column solve is one kernel for columns of up to 144 levels (the four kernels above
  that); the regional scalar transport's edge values and update run 8 levels to a thread; the vertical scalar flux
  runs one thread per interface; the global edge-value kernel no longer launches a thread per tracer per edge that
  returns at once. On several cards the damping keeps its own kernel (a halo exchange sits between the two).
- **History and diagnostics frames of the MPAS-physics routes are written faster; every file is the same bytes.**
  On a 24 km globe over 8 cards (released 0.6.2, 6 h, hourly history, a 192-core host) the forecast thread spent
  81.6 s on history beside 80.6 s of physics and dynamics: a frame took 36 to 45 s to encode, one fell due about
  every 12 s, two were allowed in flight, and the forecast waited 63.5 s for its writer. What changed:
  - the number of frames in flight follows the host: never fewer than two, one more per eight cores the process
    may run on up to eight, and a frame beyond the second only while free host memory holds it three times within
    half of what is free. The queue is still bounded, the forecast still waits when it is full, and a frame that
    fails still fails the run. `WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT=N` sets the bound outright (1: each frame is
    finished before the next is captured);
  - a frame's raw words are handed to `rw_mpas_stream` on up to 16 threads, not one field after another
    (`WOOF_HEX_STREAM_HANDOFF_THREADS`, 1 for one by one), and the RRFS contract's writer now hands them over in
    memory (`WOOF_HEX_STREAM_HANDOFF`, as the v8.4.2 contract's does) and publishes its file by rename instead of
    writing it a second time;
  - on several ranks, rank 0 assembles the global frame straight into the files the bridge reads, so the frame
    is not copied again before it is encoded (`WOOF_HEX_STREAM_FRAME_MAPS=0` assembles in ordinary memory, as
    does a handoff folder with no room for the frame twice over);
  - a field the card does not hold (the mesh, a field with no device binding yet) is read once from the
    framework's live storage, several at a time, into storage the writer reuses, where every frame copied it
    twice, one field after another, on the forecast thread.
  The run receipt gains `output_stage_seconds` (what the forecast thread waited for and what the writer did, by
  stage) and each `output_capture` and `streams` row its own stage seconds; `publish-and-streams` rows gain
  `synchronize_seconds` and `write_seconds`.
- The repository's top-level `engine-patches/rw-mpas-stream-direct-compressed.patch`, which the bundled bridge
  does not carry, makes `rw_mpas_stream` hand a compressed frame to its writer straight from the handoff, with no
  spool file and no second copy; the same bytes. It takes effect only when the bridge is rebuilt with it and its
  pins are moved.

## 0.6.2

Requires gpuwm>=3.0.0,<3.1. The kernel packs are new (release `kernel-packs-v0.6.2`): the TEMPO fix below changes
three of their modules, and the 0.6.1 packs would leave a correct-mode TEMPO run compiling those at every run. The
mesh generator `rw_mpas_mesh` and the history converter `rw_mpas_convert` are new (release `engine-bridges-v0.6.2`);
the other engine bridges are the ones 0.6.1 pinned.

Changed:
- **The meshes the doors generate are built under the generator's geometry 2 by default.** It grows the spacing by
  one rate per cell from each fine zone's own line, builds every spacing as asked (no halving ladder), and hands out
  no mesh with an obtuse triangle; the same ask is more columns, and the plan counts them: a few per cent on a zoom
  globe, and on the 3 km storm box over eastern Iowa (`woof hex regional --point 40.6,-91.3 --radius-km 300
  --fine-dx-m 3000 --background-km 96`) 51,671 columns against 38,278, whose forecast took 27.5 s of step loop a
  forecast hour against 20.8 s (2 h, one 96 GB card of compute capability 12.0). The 3 km CONUS zoom globe (1,959,938 cells) is one command,
  `mesh-plan --global-mesh --point 38.5,-96.5 --fine-dx-m 3000 --radius-km 2100 --background-km 96 --card
  rtx-pro-6000 --cards 4 --generate`: grid and static in 110 s on a 24-core host, with no obtuse triangle and no cell
  of four edges.
  `--geometry 1` (or a row's `"generator": {"geometry": 1}`) builds the halving ladder and the meshes of 0.6.1 byte
  for byte; a registered country row or region keeps the mesh it was made with.
- The mesh generator runs on at most 32 threads when nothing sets `RAYON_NUM_THREADS`
  (`RW_MPAS_MESH_MAX_THREADS` changes the cap); the mesh it writes is the same on any thread count.
- **Seven speed words for several-rank runs, each on unless set to 0; none changes a word written.**
  `WOOF_HEX_LIMITER_BATCH` (the multi-rank monotonic limiter carries 7 species a pass: 13 tracers take two limiter
  halo exchanges a step, not thirteen), `WOOF_HEX_HALO_PARALLEL_RECV` (each peer's halo receive on its own stream),
  `WOOF_HEX_HALO_TABLE_CACHE` (halo descriptor tables kept and uploaded from pinned memory),
  `WOOF_HEX_PUBLISH_LEAN` and `WOOF_HEX_PUBLISH_FAST` (the host pools downloaded only when something reads them,
  and transposed on the card), `GPUWM_HEX_RESTART_RELEASE` (a same-host resume lets go of the whole-globe copy once
  every rank has its share) and `WOOF_HEX_DIRECT_SHARD_RESTORE` (a resume from rank shards on the same ranks and
  partitions restores each rank from its own shard; rank 0 no longer assembles the globe). With every word set to 0
  a run is the bytes it was. They were made for many-card runs and change no speed on one card: two ranks of the
  3 km storm box over eastern Iowa on one 96 GB card of compute capability 12.0 step at 37 to 39 s a forecast hour with them on or off, as
  0.6.1 does.
- Updraft helicity on several same-host ranks is the same, word for word, as on one card: each rank sums a seam
  cell's vertex terms in one card's order (it differed in the last place at the seams).
  `WOOF_HEX_UH_RANK_ORDER=native` keeps a native MPAS rank's own order.

Fixed:
- **`woof hex regional --point` stopped at its init stage under geometry 2** ("362 of the 51671 cells ... lie
  outside the first guess", the 3 km storm box over eastern Iowa): the plan left out the width of the cut's seven
  boundary rings, so the HRRR window ended 30 km past the cut while the rings reach 66 km past it. The plan
  carries it, as geometry 1's always did, with each ring walked at its own spacing (past the cut geometry 2's
  spacing keeps growing), and the regional door draws the HRRR window over the cut's own cells.
- **A region whose cut and boundary rings leave the HRRR grid was found only after the mesh and the download.**
  The regional door now reads that circle against HRRR's grid first and refuses by name, with the side and by
  how many grid cells, before anything is built or fetched.
- **A host the door starts for `--hosts` could not resume from its seal**: it seals its shards under the run's
  `.multihost/host<N>/` folder, and `--restart-from` pointed it at rank 0's ("1 of its 2 rank shards are not on
  this host"). It resumes from its own copy.
- **Same-host ranks resumed from a seal began HAILCAST's updraft count again**, so the next hour's hail fields
  differed from the run that never stopped (1,246 words over 156 cells of the 3 km storm box on two ranks; every
  other word was equal). The carried count and maxima reach each rank.
- `--hosts` on a host with no NCCL names the pip line that installs it.
- **hrrrv5 with MPAS-A's Grell-Freitas convection runs on the GPU.** `--physics
  config_convection_scheme=cu_grell_freitas` with `--physics-suite hrrrv5` had no GPU route: the RRFS 44c0849 route
  had no GPU entry for the scheme, and with one its resident glue refused the pairing with TEMPO. The scheme now runs
  on the card beside TEMPO, MYNN-EDMF, RUC and UGWP with the port MPAS-A's convection_permitting suite uses (the fork
  compiles the same scheme file); the route table names the pairing as its own variant, "hrrrv5 + Grell-Freitas".
  A choice that still has no GPU slot (cu_tiedtke or cu_kain_fritsch with hrrrv5) stops at the door before any download (`woof hex regional` and `global` read it before the mesh), instead of
  fetching 1 GB of tables and ending on "the packaged physics manifest has no assets", and the message names the
  schemes of that slot that run on the GPU with the run's other choices, as `--physics` flags.
- **`woof hex render` given several history frames and no `--simulation-start` filed every frame as lead 0**, so
  each frame's pictures overwrote the one before, and the door still ended `failed=0`. The door now reads the run
  start every history carries (`config_start_time`) and says so in one `START` line; frames that name two starts,
  or none, are refused with the flag that settles it. One frame takes its run start the same way: a +3 h frame was
  drawn as "Init" at its own valid time and "F000".
- **`woof hex --help` stopped on Windows** with `No module named 'resource'` (and then `'fcntl'`): two derivative
  modules imported POSIX-only modules at the top, and `--help` builds every door. They are imported where they are
  used; the derivative commands still run on Linux only, and say so.
- **Ten doors' `--help` stopped on Windows when their output went to a pipe or a file** (`forecast`, `global`,
  `regional` and seven more): Python writes such a stream in the ANSI code page there, and the arrow in their help
  text stopped it with `UnicodeEncodeError`. A stream that is not UTF-8 now writes a character it cannot encode as
  a backslash escape.
- **The release build's netCDF-4 step could stop on a bad zlib download** ("zlib.tar.gz: FAILED"): one server
  sometimes answered with other bytes. The build now fetches the pinned zlib 1.3.1 from upstream's GitHub release
  first and zlib.net's fixed path second, tries each three times, and names the size, sum and first bytes of any
  answer that is not the pinned file. A wheel built from the source archive takes the same road.
- **The scorer (`hex_obs_scorecard`) and the energy tables program (`rw_s2s_energy`) built to different bytes in
  different folders**: Cargo hashes a path dependency outside the project by its whole path, so the folder entered
  the programs. Both now reach the engine through a link inside their project and remap both roots, so one source
  builds one program wherever it is built.
- **A false light echo over the oceans: TEMPO's droplet activation never took the land mask.** Upstream TEMPO
  (v3.2.5 and its main branch) calls droplet activation in `cloud_condensation` without the cell's land mask, so the
  scheme's own floor (at least 0.15 of the aerosol number activated over water and sea ice, none over land) never
  runs; CCPP Thompson, the scheme this activation comes from, passes the mask (`lsml`). Our port copied the call as
  written. On coarse ocean cells the resolved vertical motion sits at the activation table's floor, marine stratus
  activates very few droplets and drizzles, and the radar product shows a sheet of light echo where there is none.
  Correct mode (the default) now passes the cell's land mask on both TEMPO generations (fork correction `TP6`;
  `--physics-correct-skip TP6` turns it off). Exact mode is unchanged byte for byte. No floor on vertical motion is
  added: TEMPO, WRF Thompson and CCPP Thompson all activate on the resolved motion.
- A cycle's land state no longer refuses a rounded zero just below a lower bound (an `acsnom` of -3.9e-17).
- **`tests/test_moving_vertical_cuda.py` failed 12 of its 55 cases when run on its own on a card**: it compares
  the CUDA remap bit for bit with the CPU reference, which holds under strict numerics only, and it took the
  fast default outside the battery. It now selects strict numerics itself. No kernel changed.

Text corrected:
- The 12 km `adjoint-test`'s time on the README's first screen and in the first-hour page is 5 to 13 minutes (418 to
  708 s on builds of 0.6.1 and 769 s on 0.6.2's, on one 32 GB card of compute capability 12.0); it said 5 to 11.
- The guarded route's reading (0.996 to 1.000) names its step sizes and the build it was measured on, and the
  per-species check names its full setting (`AD_DOT_SELF=1 AD_DOT_PLANES=scalars`) and that it misses on rain at
  12 km.
- The User Manual's 2.2 no longer names a version for doctor's `WPS_GEOG` line.
- The moving check's jolt figures in the README and the moving-nest guide are 0.6.2's own: 12.97 to 1.014 on the
  gentle case and 152.8 to 1.029 on the steep case on a card, 19.3 to 1.04 on the CPU. They gave a first
  measurement's 16.2 to 1.01 and 21.4 to 1.04, which today's check does not print. The User Manual's *What's new
  in 0.4* gives the same figures.
- The README's local-time-stepping section says what a one-class run is bit-identical to: the option-off run on the
  option's own schedule (RK3, six acoustic sub-steps, no FCT limiter), not a default run, which takes RK2 with four
  sub-steps and the limiter on.

Added:
- **Ranks on several hosts.** `woof hex forecast ... --hosts hostA:0-7,hostB:0-7` runs one rank process per listed
  card across machines, halos through NCCL; a checkpoint is sealed as rank shards on every host and a run resumes
  across hosts from them, a joined host from its own disk. A launcher that starts every host itself sets
  `WOOF_HEX_MULTIHOST_EXTERNAL` with `MASTER_ADDR`, `MASTER_PORT` and `WOOF_HEX_MULTIHOST_TOKEN`. Off by default:
  `WOOF_HEX_PER_RANK_OUTPUT=1` (each rank writes its own cells),
  `WOOF_HEX_PER_RANK_START=1` and `WOOF_HEX_START_SHARDS=DIR` (no whole-globe start held in memory). Every host
  needs NCCL, which no gpu extra installs: `pip install nvidia-nccl-cu12` in the same environment. Shown with the
  120 km globe, 6 h with a 3 h seal, one rank on a host with a 24 GB card of compute capability 8.9 and one on a host with a 16 GB card of compute capability 12.0 on a home network:
  in strict numerics the words of two ranks on one 96 GB card of compute capability 12.0 (0 of 706,509,363 history and diagnostics words
  different) and, resumed from each host's own seal, of the run that never stopped (0 of 302,789,727); in fast
  numerics, the default, the door's ssh start and a launcher's start write the same words and the resume is exact,
  but fast words depend on the card family, so they match a one-host run only on the same families. These 0.6.2
  runs were not timed; the one multi-host speed measured since is in the 0.7.6 entry.
- A start row `ifs-gfs-top`, selected by name only: ECMWF IFS open data at 0.25 degree with NCEP GFS above 50 hPa.
- **Three surface and boundary-layer closures on the hrrrv5 suite, each off unless named, one at a time:** a
  surface-flux network (`--physics config_surface_flux_net=r4_a50`), a neural boundary layer
  (`config_neural_pbl=v1`, or `v2` with its dry-air gate) and an 8-parameter closure with no network
  (`config_autophysics_pbl=v2`, `v3_bowen` or `v2_warm_night`); the `GPUWM_HEX_SURFACE_FLUX_NET`,
  `GPUWM_HEX_NEURAL_PBL`, `GPUWM_HEX_NEURAL_PBL_DRY_GATE` and `GPUWM_HEX_AUTOPHYSICS_PBL` words take the same values.
  They act after RUC's land step and after MYNN-EDMF. Their weights and parameter sets ship in the wheel, each
  checked by its SHA-256 before the first step; the two networks need the `[torch]` extra. Two at once, the dry-air
  gate alone, a route without RUC land and the MPAS-A v8.4.2 suites are refused by name. Off, the forecast is the
  plain model bit for bit. NOTICE section 20 names what each was trained or fitted on.
- **A learned column correction on the forecast's external-tendency slot**, off unless
  `WOOF_HEX_LEARNED_CORRECTION=/path/checkpoint.pt` names a network (`GPUWM_HEX_LEARNED_CORRECTION_ARCH`,
  `GPUWM_HEX_LEARNED_CORRECTION_SCALE`); one card only. No weights ship with the package. Unset, the forecast is the
  plain model bit for bit.
- **Hail size: HAILCAST, on by default wherever the mesh is finer than 4 km.** The forecast writes HRRR's hail fields
  to its diagnostics stream under HRRR's names and units, each the largest since the last whole-hour frame (so the
  hourly frame holds HRRR's hourly maximum): `HAILCAST_DIAM_MAX`, `HAILCAST_DIAM_MEAN`, `HAILCAST_DIAM_STD` and
  `HAILCAST_DHAIL1`-`5` in mm (HAILCAST's stone model, HRRR v4.1.21's by default), and `HAIL_MAXK1` / `HAIL_MAX2D`
  in m (the size distribution's largest hail at the lowest level and in the column: TEMPO's own on the RRFS route,
  woof's `hail_psd` on MPAS-A Thompson and WSM6). The stone model is woof's, compiled from the installed engine,
  whose columns match WRF's and HRRR's Fortran; a woof whose hail kernels differ is refused with one log line and the
  forecast goes on without these fields. Runs on several cards and runs resumed from a checkpoint give the same fields
  as one card and a run that never stopped. `WOOF_HEX_HAILCAST=0` turns it off, `=1` runs it in every cell,
  `WOOF_HEX_HAILCAST_VERSION=wrf_461` takes WRF 4.6.1's stones. It costs time where it runs: on the 3 km storm box
  over eastern Iowa (38,278 cells, HRRR 2024-05-21 15Z, 2 h, one 96 GB card of compute capability 12.0) the step loop took 20.8 s a forecast
  hour with it and 18.2 to 18.4 s with `WOOF_HEX_HAILCAST=0`, as 0.6.1 does (18.2 to 18.7 s); with it off that
  run's words are 0.6.1's. `woof hex render --products hail_max_hailcast,hail_max_surface,hail_max_column` draws
  them (they are not in the default map set): the converter the wheel bundles, which the door runs before any woof
  bridge, now maps `HAILCAST_DIAM_MAX` in mm and `HAIL_MAXK1` / `HAIL_MAX2D` in m and keeps their peaks. Before it, a
  hail product named at the door was refused ("not stored: hail_max_hailcast_surface") whatever woof was installed.

Derivative engine (tangent, adjoint, sensitivity):
- Added: `--inner-model simple` on `tangent`, `adjoint-test` and `sensitivity`, a simplified inner model; off by
  default.
- Added: `--physics config_radt_mcica_seed=cell` seeds RRTMG's McICA cloud sample by cell, so a recording's
  perturbed forwards and its linear model hold the same sample; `pressure`, MPAS's rule, stays the default, and a
  door asked for one rule on a plan recorded under the other refuses by name.
- Added: recordings as several rank threads on one card (`record --ranks N`, the doors' `--record-ranks N`) and a
  made row run as N ranks (`--rank-plans`); `--cumulus` records a plan with a cumulus scheme on. All off by default.
- Added: the external-tendency slot (`woof.hex.ad.external_tendency`), a caller's tendency added to the
  boundary-layer rates once a step, with its cotangent handed out each step of the reverse (the torch bridge).
- Changed: rows made for `--mesh` offer `--boundary-layer guarded` (the live MYNN-EDMF derivative); the made
  limited-area classes run it up to 30 minutes and the held closure past it.
- Changed: every whole-state dot reading prints its conditioning beside it.
- Fixed: a plan recorded from a default forecast lost part of three recover kernels' input cotangents (the short
  array lifetimes, `WOOF_HEX_MEM_ACOUSTIC`, have them write over their own inputs; a 16-step 12 km plan read a
  whole-state dot of 0.239). The derivative route records with `WOOF_HEX_MEM_ACOUSTIC=0`, the form every example
  plan was recorded in; the forecast's own default is unchanged. Sealing refuses a plan that aliases a checked
  kind's arguments in a pair no example plan ran.
- Fixed: the window had no rules for the model-top damping NOAA's hrrrv5 deck turns on (`upper_cam_f32`,
  `upper_rayleigh_f32`); a plan whose kernels the window cannot differentiate is refused at seal, naming each kind.
- Fixed: the regional transport's density check no longer writes a float copy of the field that has no derivative
  row (a 15-minute 12 km plan failed the release's own check).
- Fixed: New Tiedtke keeps one pipeline workspace per host thread, so rank threads sharing a card do not share it.
- Fixed: `woof hex regional --source hrrr-gfs` runs the blend row on a cut, and a failed blend leaves no start a
  rerun would reuse.

<!-- fork jacobbieker/woof fixes: begin -->
Fixed (brought from github.com/jacobbieker/woof, by Jacob Prince-Bieker, Apache-2.0; NOTICE section 19):
- **Every `--local-timestep` run stopped at step 0** with `TypeError: LocalTimestepAttachment.divergence_damping_3d()
  got an unexpected keyword argument 'native_stored_inverse'`. The local-time-stepping damping now takes the keyword
  the acoustic loop passes and forms its coefficient as the shared kernel does. From fork jacobbieker/woof PR 447.
- **`--local-timestep` runs no longer go eager whatever the graph policy says.** The rate-class launches are captured
  and replayed with the CUDA subcycle graph, with the same words and the same launch counts as eager
  (`WOOF_HEX_CUDA_GRAPHS_LTS=0` keeps them eager). From fork jacobbieker/woof PR 473.
- **A registry-id microphysics or land surface stopped the forecast door with a bare KeyError** (for example
  `--physics-suite arwen_mpas_column --physics mp_physics=2`: `KeyError: 'lin-mp2'`). A selector with no
  suite-table row is now an engine-only row. From fork jacobbieker/woof PR 379.
- **Every WOOF-route forecast recompiled kernels into its own scratch.** The v8.4.1 driver now keeps its kernel
  images in the box kernel cache (`<kernel cache root>/cupy`), keyed after the numerics options, so a run in a
  fresh work dir starts from the images the last one made (`WOOF_HEX_SHARED_KERNEL_IMAGES=0` keeps them per
  run). Output is byte-identical. From fork jacobbieker/woof PR 488.
- **A blow-up on the MPAS-suite route was reported as mesh corruption.** The wind-reconstruction refusal now says
  which check failed: the geometry against its sealed copy (naming the array), or a non-finite normal velocity
  (with its count and levels). From fork jacobbieker/woof PR 495.
- **A moving run started a cold process when a move went to another member than the prepared one, and prepared
  the next segment beside the running one even when the host had no room for it.** The resident record now
  follows the move, the preparation waits for host memory to hold a second copy
  (`WOOF_HEX_MOVING_PREPARE_HOST_GATE=0` turns the gate off), and freed heap is returned at each move. Same
  words. From fork jacobbieker/woof PR 497.
- **Every regional transport step waited on the host** in the FCT target-density check. The check is now one
  device OR over a broadcast mask, with the same flag. From fork jacobbieker/woof PR 216.
- **Small regional meshes ran the slower element FCT kernels**: the hoisted forms now start at 15,000 edges
  (was 30,000), with the same words, and `WOOF_HEX_EDGE_HOIST_CHECK` no longer refuses a regional mesh over
  its garbage column. From fork jacobbieker/woof PR 224.
- **A 256-level column could not be remapped by a moving run** (the guard refused more than 255 source layers;
  the one-byte layer index holds 256). From fork jacobbieker/woof PR 137.
- **`--physics slope_rad=1` stopped at step 0 with non-finite surface fluxes, and `topo_shading=1` changed every
  frame with a shadow the column call cannot compute.** Both (and `shadlen`) are now refused by name: the hex
  column call has no neighbour terrain. Mechanism from fork jacobbieker/woof PR 302.
- **The upper-damping flags did nothing on the MPAS suite route.** `--cam-coefficient`, `--cam-damping-levels`,
  `--rayleigh-u` and `--damping-start-m` were accepted and dropped (the history was word-for-word the run
  without them); they now reach `&damping` and the route's damping operators. From fork jacobbieker/woof PR 509.
- **Regional views lacked the lightning threat and the 10 m gust maps.** They now draw from the frames already
  stored. From fork jacobbieker/woof PR 433.
- **A cold kernel compile on a crowded host took 13 to 15 GB.** The compile pool is now sized by free host memory
  as well as by CPUs (1 GiB a worker within half of what is free), as woof does; `WOOF_KERNEL_PLAN_WORKERS`
  still sets it. From fork jacobbieker/woof PR 239.
<!-- fork jacobbieker/woof fixes: end -->

## 0.6.1

Requires gpuwm>=3.0.0,<3.1. A defect release: it fixes what a first user of 0.6.0 met, adds the command that finds
the examples now in the wheel (`woof hex examples`) and one option (`--boundary-layer guarded` on the 12 km example
row). The downloads 0.6.0 pinned are unchanged (the kernel packs, the engine bridges and the derivative engine's
files).

Fixed:
- **Installing `[gpu]` and then `[ad]` left two CuPy packages, and `doctor` said OK.** `woof hex doctor` now reports
  two CuPy packages as a required gap and prints the one command that leaves one. The pages say which install a user
  of the derivative commands needs: `pip install "recast-woof[ad]"` in a Python 3.14 environment of its own, not on top
  of `[gpu]` (pip does not remove one CuPy package when it installs the other).
- **The examples were not in the wheel.** The wheel now carries `run-32gb.sh`, `run-96gb.sh`, `own_measure.py`,
  `expected.json` and their README; `woof hex examples` prints their folder and `woof hex examples --copy DIR`
  copies them.
- **Surface-station (ASOS) scoring of a global run never measured.** The station list of the whole globe takes about
  9 minutes to fetch at the archive's pace with gpuwm 3.0 (533.6 s measured), and the scorer gave it 180 s, so all
  500 surface rows of a 24-hour global run read NOT_MEASURED. The request now gets the time it needs, and a run
  fetches the list once.
- **`woof hex global` and `woof hex country` ended "done ... score" while the scorer was still running.** The last
  line, in the terminal and in the door's log, now says scoring is still running in the background, with its process
  number and the file to watch, or gives the scorecard's status and its count of measured metrics when it has finished.
- **A correct-mode forecast printed internal names**: as the owner of a gap in its list of named gaps, and in the
  record line it prints when it finishes (the gaps' owners and the surface service's unit). The printed lines now give
  each gap and its reason; the receipt files, and the record line's surface service, name the part of hex concerned
  in plain words. A regional forecast's record line and receipt also carried development remarks in the evidence
  text of the configuration class it was admitted on; that text now states the measurements only.
- **The kernel pack was fetched with nothing in the terminal.** A pinned file fetched from the network now says one
  line first: its name, its size, that it is fetched once, and where from.
- **`rw_s2s_energy --help`** printed "No such file or directory". It prints its usage and exits 0.
- **`adjoint-test` on a measure of the storm itself** (`--metric qr`, `qc` or `w`) printed FAIL on a one-sided
  reading the forecast's own roughness decides. It now reads each step size at both signs beside a probe step of
  1e-06, counts a step size only where the roughness leaves it readable, and ends NOT PASSED (UNRESOLVED) with the
  reason when it cannot tell. No PASS covers these measures, as before; `tangent`, which takes no measure, no longer
  carries the call for their line.
- **`doctor`'s engine line** said the engine "this port was measured against is 2.9.7" on an install whose range is
  gpuwm 3.0. It now names the installed engine and the range, and says the 2.9.7 is where the seam manifest was last
  measured (information, not a gate).
- **Every `window.json` the derivative commands write carried an internal note with a date** in its `approximation`
  field. The field now states the approximation only.
- **An `hrrrv5` static build that lacked two geography sets said "stage them with woof fetch-geog"**, whose default
  set leaves those two out, so the same refusal came back. It now prints the exact command,
  `woof fetch-geog --root DIR --datasets NAME,NAME`, with the root and the missing sets.
- **`global-receipt.json` said `"ran": {"mode": "exact"}` for a correct-mode run on an MPAS suite.** It read only the
  WOOF-ArWen route's mode key; it now reads the MPAS suite route's as well and records the mode the run used.
- **A scorer command that failed with nothing on its error stream gave an empty reason** (`exited 2:`). It now gives
  the command's output, or the path of its log when it printed nothing.
- **`doctor` said this distribution "has no fetch path" for a mesh**, while `woof hex global` fetches its row's
  published mesh. The mesh line now says so, and that every other door takes `--grid` and `--static`.

Added as an option, not a default:
- **`--boundary-layer guarded` on the 12 km example row.** With nothing of the boundary layer held, a low-level
  temperature measure placed on the storm cell reads 0.996 to 1.000 of the gradient's prediction (centred, at steps
  0.1 to 0.01, measured on a 0.6.0 build with this row added), where the default
  route is 2.2 per cent short. It is not the default: the README's 12 km command ends NOT PASSED (UNRESOLVED) on it
  (466 s, card peak 23,610 MiB, on one 32 GB card of compute capability 12.0, on a pre-release build of 0.6.1). `docs/differentiable/LIMITS.md` has both readings.

Text corrected:
- **The README's first install command stopped on a system Python** (`error: externally-managed-environment`, Ubuntu
  26.04). Every install the README prints now starts with the line that makes the Python environment it goes in.
- The package summary and the README's first screen say what the package is, with the install and check commands;
  "0.4 in short" moved under the earlier releases. The classifiers list Python 3.14 and no longer list Windows (the
  one wheel is Linux x86_64).
- `docs/differentiable/LIMITS.md` states the 12 km updraft reading plainly: it is the forecast's own melt-or-freeze
  switch in one column (the other 55 cells of the circle read 0.997 to 1.009), which no derivative follows.
- The 12 km example's seconds and memory on the README, the first-hour page, the limits page and the examples'
  page name the build they were measured on: 0.6.0's release builds (320 to 645 s on a first run), or a pre-release
  build of 0.6.1 (418 s). The 3 km answer checks are given against a bar of 4 single-precision roundings
  (1.786e-07 and 1.304e-07), not 1e-07. The counts of bundled programs (38 files, nine engine bridges), the engine
  versions named beside the 3.0 range and the manual's quickstart versions are corrected.
- **The global quick start stopped at its static stage on a fresh install** ("no geography root"): every static needs
  the geography, the published global meshes' included. The README's quick start and the global door's page print
  `woof fetch-geog` before the command, with its size, and the README and the first-hour page say which commands
  need it.
- GUIDE section 7 gives step 6's time and memory from an empty home, and the global door's page gives a fresh
  install's stage times, the run folder's size and how long scoring takes.
- The README no longer says that a nest under an `hrrrv5` parent stops: gpuwm 3.0.3, which pip resolves for this
  release, fixes it, and the README gives the measured run. It also gives the `woof fetch-geog` command an `hrrrv5`
  run needs on a fresh install.
- **The User Manual's quickstart stopped at two of its commands as printed.** `pip download --no-binary :all:
  woof hex` built every dependency from source and stopped in cmake's build on a machine without `make`; the page
  now prints `pip download --no-deps --no-binary :all: woof hex` and the line that copies the vertical specs out.
  Its render step named `cuda-history.*.nc`, which the default (MPAS) route does not write; it names `history.*.nc`,
  as do the forecast and render chapters and the transport products page, whose render of several frames now names
  the run's start (without it every frame was filed as lead 0 and the pictures replaced one another). The quickstart also prints the published
  mesh download and the `woof hex init-source` command that makes its met input, and says what a 0.6.1 forecast
  prints and writes. The first-hour page and the derivative engine's page say the `[ad]` line needs a `python3.14`,
  which Ubuntu 26.04 has and Ubuntu 24.04 has not.

## 0.6.0

Requires gpuwm>=3.0.0,<3.1.

Headline, each with its scope:
- **NOAA's hrrrv5 configuration, bit for bit.** A plain `woof hex forecast --physics-suite hrrrv5` runs NOAA's hrrrv5 deck, the configuration of RRFS v2. With `--physics-mode exact --numerics strict` its one-hour forecast on a limited-area mesh matches the patched native RRFS-MPAS 44c0849 reference in every stored word: on a 12 km cut of 2,890 cells through the plain door, with NOAA's 12 km cumulus on as the deck runs it, 0 of 86,751,014 words differ in 27 of 27 history, diagnostics and restart files; on a 3 km storm box of 38,278 cells through the plain door, 0 of 624,931,668 words differ in 11 of 11 files. Each hour starts from the HRRR 2024-05-21 15Z start and ran once, one process on one 32 GB card of compute capability 12.0. The reference is 44c0849 built with a strict GNU recipe plus four labelled lines where native reads a value it never set (`docs/differentiable/GUIDE.md`, section 7). The default forecast (correct mode, fast numerics) is not bit for bit, by design, and other meshes, dates and lengths are not claimed by this line.
- **The tangent-linear and adjoint of NOAA's exact configuration.** `woof hex tangent`, `adjoint-test`, `sensitivity` and `param-grad` differentiate the exact-mode hrrrv5 forecast (`--physics-mode exact`, dynamics and physics), not the correct-mode forecast `woof hex forecast` runs by default. A gradient of correct mode is refused in one sentence, because this release has no derivative of the corrected arithmetic. The derivative commands run on NVIDIA cards of compute capability 12.0 only: the 12 km example on a 32 GB card, the 3 km and 120 km examples on a 96 GB card. The forecast also runs on older families: on one 24 GB card of compute capability 8.9 the 12 km hour above matches the same reference in every word of the same 27 files (0 of 86,751,014 different).
- **How the derivative is checked, in plain words.** Two separate checks. The window check asks whether the adjoint is the transpose of the tangent-linear model: the two sides of its dot cannot agree to better than about one single-precision rounding, so a direction is inside when they agree within 4 roundings, and 8 or more directions must also not lean one way. On the 12 km example the README's direction reads +0.63 roundings, and seeds 1 to 8 read within 4 roundings with no one-signed drift (worst +2.26, mean +0.35, standard error 0.34; `adjoint-test --dot-directions 8`), through the command on one 32 GB card of compute capability 12.0 with exit status 0; twelve seeded directions of the same window with the transport limiter's derivative live (the row holds it by default) read within 4 roundings, worst 3.38, mean -0.15, standard error 0.38. The gradient test asks whether the gradient predicts the forecast: the forecast is run again from the perturbed start at several step sizes, and a direction is inside when the real change is within 1 per cent of the change the gradient predicts. On the 12 km example the temperature bump and the steepest descent are inside and near-ground moisture is about 2 to 4 per cent short (named by the command); on the 3 km example the default route ends PASS at the row's own step sizes (0.3 to 0.03): the bump is inside (3.7e-04 from 1) and the steepest descent inside (1.9e-03 from 1), and the exact route ends FAIL; on the 120 km examples, over a 1-step window, the plain row ends PASS on the bump and near-ground moisture and the full-physics row ends PASS on three directions.
- **What the derivative holds, by name.** On the 12 km row the boundary layer's seven species outputs (the tendencies of cloud water, cloud ice and snow, and of cloud-droplet, ice and the two aerosol numbers) are held in both sweeps, the fix for single-precision scatter in the window check, and the cumulus scheme (New Tiedtke) is held by name: with its derivative live the 12 km window check misses by tens to hundreds of roundings, growing with the window, so the cumulus derivative waits for a double-precision form. The 12 km row and the 120 km default row hold the transport limiter's coefficients; the 3 km row's default route differentiates the limiter (its exact derivative) on windows up to 30 minutes, the example's 59 steps among them, and holds it on longer ones; the 120 km full-physics row differentiates it. The 12 km and 3 km rows hold the boundary layer's mixing length and the plume's own speed, area and condensation, and the lateral-boundary driving data (zero tangent; the relax zone is differentiated), and the 3 km default cloud route holds two riming terms (below); the 120 km default row holds the boundary layer's turbulence closure and whole plume and also radiation and cloud fraction; the 120 km full-physics row differentiates the plume, its speed on a ramp; both 120 km rows and the 60 km class hold the mountain-drag closure. The 120 km full-physics row's boundary layer runs `floored` by default: the live mixing's turbulence-energy path is bounded where the turbulence speed goes to zero (factor q*q/(q*q + 0.25), the forecast unchanged), because without the floor its descent reads OUTSIDE. Each receipt names what its row holds (`row_what`), and `docs/differentiable/LIMITS.md` lists every measured limit.
- **Measures on the storm itself are not covered by a PASS.** The PASSes of this release are for the README's measures (low-level temperature and moisture averaged over circles of 100 to 150 km radius). Read on the storm itself with `adjoint-test --metric`: on the 12 km example a rain-water measure fails (finite difference 0.118 against 0.01; read centred on both signs, the real change is 1.036 to 1.038 of the gradient's prediction at steps 0.1 and 0.03) and an updraft measure is unresolved (0.88 to 1.05); on a 3 km storm cell an updraft measure fails along the steepest descent (1.008 to 1.023), and so does a low-level temperature measure on the same cell (finite difference 0.245 against 0.01; the descent 1.022 to 1.025). The transpose passes on each. `sensitivity`, `adjoint-test` and `param-grad` print the row's measured line before they run for `qr`, `qc` and `w`; `LIMITS.md`, "Storm measures", has the readings.

New, the forecast:
- A plain `--physics-suite hrrrv5` forecast runs NOAA's hrrrv5 deck: the rrfs-workflow `parm/hrrrv5` namelist and, on a mesh within 1.2 times one of NOAA's spacings (12 km, 3 km, 1.25 km), that mesh's step, sub-steps and radiation interval (12 km: 60 s, 2 sub-steps, 30 minutes; 3 km: 20 s, 4 sub-steps, 15 minutes). The spacing is read from the init file when no `--mesh` is given, and the door prints the row it took. Any other mesh keeps the door's own step.
- New Tiedtke convection with the TEMPO cloud scheme runs on the card on the RRFS 44c0849 route (`config_convection_scheme = 'cu_ntiedtke'` with `config_gfl_sub3d = 1`, NOAA's 12 km cumulus).
- The README has a table of card families: what the forecast and the derivative commands were measured on. The forecast's 12 km hour on NOAA's hrrrv5 deck matches the native reference word for word on a 32 GB card of compute capability 12.0 (Blackwell) and on a 24 GB card of compute capability 8.9 (Ada Lovelace); the derivative commands run on Blackwell only.
- Correct mode, the default, fixes seven inherited RRFS defects wherever the scheme it runs still has them: MY1 (MYNN-EDMF's surface vapour-flux limiter deleted every downward moisture flux, dew and frost; upstream NCAR/MYNN-EDMF f3c9d9e), MY2 (MYNN surface air density from the virtual temperature; eb5029c), SF1 (the MYNN surface layer's cold-start reset only on a cold start), TP1 (TEMPO condensation stopped above an exactly saturated level; NCAR/TEMPO 881614f), TP2 (graupel volume from rain-ice collection missed its litre factor; 92aafb9), TP3 (TEMPO's first-call initialisation in every column; 4b40a93) and TP4 (the cloud-water over-depletion limiter scales the riming graupel volume with its mass; 71588d1). On NOAA's hrrrv5 pin set correct mode already runs TEMPO v3.2.5 and MYNN-EDMF v6.1.1, whose own text carries six of the seven; this release adds TP4 to TEMPO v3.2.5. `--physics-mode exact` keeps every one of them: its source texts are unchanged.
- Correct mode also takes MYNN-EDMF's upstream fixes for the ice-branch potential-temperature tendency and the condensate return (e447691, 87af8c6) and the boundary-layer height search and surface potential temperature (27da0f0) on the pinned scheme, and TEMPO's snow-moments correction (ace0eae: the mass moment at bm_s = 2), in the forecast and in the first frame's reflectivity. Exact mode is unchanged.
- The init door names each recipe switch it ignores.
- A region on the hrrrv5 suite says at once that the geography lacks the fork static's datasets, before it fetches any source hour.
- A region given `--vertical-spec FILE` on a producer suite (`--physics-suite hrrrv5`) is refused by name before any fetch, instead of running on the producer's L60 grid and ignoring the file; the default suite keeps the file.
- Regional views draw the severe-weather set (MLCAPE, SBCIN, MLCIN, MUCIN, 0-1 and 0-3 km helicity, 0-1 and 0-6 km shear, STP, EHI), and each map's theme carries the host's colour bars beside the credit line.
- `--init` from HRRR uses its own aerosols, hands the RUC soil over node for node when the first guess carries RUC nodes, and balances condensate against the producer's vapour; an HRRR-GFS blend start (HRRR inside its grid, GFS outside).
- The blend start takes `--outside-init INIT.nc`: a limited-area blend uses the mesh's own start (built with its boundaries) as its outside half, so a start at an hour with no GFS analysis (15Z) can be blended. A start valid at another hour is refused.
- `woof hex --version` prints the installed version.
- The source package carries `CHANGELOG.md`; `tools/native_dry_reference/run_native_case.sh` takes its MPI runtime and Python from `PATH` (no default folder).

New, the differentiable engine:
- The differentiable engine: the tangent-linear and adjoint model of the exact-mode forecast step, dynamics and physics, through four commands, `woof hex tangent`, `adjoint-test`, `sensitivity` and `param-grad`. It runs on one card of compute capability 12.0; on a card of any other family the commands stop before the example downloads. Scope and limits: `docs/differentiable/README.md`.
- Three examples, fetched once on first use. Start with the 12 km cut of the storm box (row `hrrrv5-q12.96.2890.n40.60w91.30`, 2,890 cells, 15 steps of 60 s), which runs on a 32 GB card of compute capability 12.0; the README's first command is its `adjoint-test`. The 3 km storm box over a 15-minute window (`--row hrrrv5-q3.96.38278.n40.60w91.30`, 38,278 cells, 59 steps) and a 120 km global example of three steps (row `hrrrv5-x1.40962`; `--row hrrrv5-full-x1.40962` runs the same case with radiation and cloud in and the transport limiter differentiated, not held) need a 96 GB card. Install with `pip install "recast-woof[ad]"` in a Python 3.14 environment: the `ad` extra pins the CuPy and CUDA toolkit versions the examples replay.
- The answer check that `tangent`, `sensitivity` and `param-grad` print is a consistency check of the adjoint against the tangent-linear model, not a measure of how well the gradient predicts the forecast; `adjoint-test` makes that measure along its test directions. A measure built on radar reflectivity does not pass the gradient check, and the commands refuse it by name.
- Which code the derivative is of: the boundary layer's is of MYNN-EDMF c6d08709 (the code RRFS 44c0849 runs) and the surface layer's is of the MYNN surface layer v6.0.0, where a plain hrrrv5 forecast runs v6.1.1 and v6.1.0. A sensitivity in a cloud-topped boundary layer is that of the older boundary layer; the two surface layers differ only at the first step of a run.
- `adjoint-test` compares the gradient with the real model's change along four test directions (a temperature bump, the gradient's own descent direction, near-ground moisture and a smooth draw; `--directions` picks them) and prints each per step size. A PASS needs none outside the bar and two independent ones resolved; a direction the forecast cannot resolve is printed UNRESOLVED and never counts.
- `param-grad` gives a metric's gradient with respect to five physics settings; `--check` adds the parameter dot test. It prints and records the scheme bundle it runs in place of the row's (the mountain-drag closure is differentiated in it).
- Before the example downloads, a command checks the card's family and whole size, Python and the `ad` extra, and stops by name on a machine without them. A bump or region off the mesh is refused after the mesh file alone (2 MB for the 12 km cut). Free card memory, the host memory it needs, disk and, for `--init`, the recorder are checked after that mesh file and before the rest of the example (`--wait-card SECONDS` waits for card memory another job holds).
- `--strict-from` takes the strict check from a passing `adjoint-test` receipt of the same plan. `--seed N` sets the strict check's test direction in `tangent`, `sensitivity` and `param-grad`.
- The whole-state check scores the model's prognostic fields at the window end, one unit a field, where the plan's field map holds that boundary. Where it does not (a 15-step window on a plan recorded with 15 boundaries), it scores memory allocations and the command says so. `AD_DOT_SELF_UNITS=pool` asks the runner for memory allocations.
- The runner's window check has a per-species form (`AD_DOT_SELF=1 AD_DOT_PLANES=scalars`): each of the 13 scalar species is weighted and read on its own, and a species that carries no tangent is named. On the 12 km example it misses on rain (`docs/differentiable/LIMITS.md`), and no example runs it. It also names the form it ran; the independent form (a random second vector not made from the tangent, `--direction fieldxy` without `AD_DOT_SELF`) is in `docs/differentiable/CHECKS.md`.
- The per-launch transpose check of a replay builds its topology tables from the run's own mesh and refuses a stored table of another mesh by name.
- `sensitivity` draws its map over the whole globe. Every receipt names how its plan was recorded and the boundary of the plan at which the window end was read (`window_end_boundary`); `tangent` also writes the edge wind `u` at the window end.
- A perturbation that is zero on every cell is refused by name. A bump, bump level or metric region that misses the row's mesh is refused before the example downloads, from the mesh file alone (2 MB for the 12 km cut).
- On a card of another family the commands say which cards run the row (compute capability 12.0), which family the card is, and how much free memory the row needs. On the 12 km cut, as on the other examples, another Python or a missing `ad` extra is refused before any download, naming the file and what to install.
- `adjoint-test --box` takes the box as its metric region: the default circle went in beside it, and the two were refused together.
- `--card N` counts within a `CUDA_VISIBLE_DEVICES` a scheduler has already set. `WOOF_HEX_NO_LOCAL_GPU=1` stops every command before it reads a card, finds a runner or downloads anything.
- `WOOF_HEX_PAIR_ADD=plain` and `WOOF_HEX_OZONE_MONTHS=all` select the forecast forms used to record plans.
- The default and full-physics rows and the 60 km class hold the mountain-drag closure at the trajectory, because its derivative grows without bound past about an hour at 120 km; `param-grad` and rows made with `--suite hrrrv5-exact` differentiate it, and say so.
- On the 3 km storm row `sensitivity` leaves its program loaded for the next command, and a later gradient of the same forecast takes the forward of the gradient before (`--keep-forward on|off`). A command that finds a program loaded with other words stops it and names the word that differed; a later request whose start has moved is followed, and one whose start the forecast itself stops at is refused in a sentence while the program stays loaded for the next request.
- The 3 km default route's `adjoint-test` reading is in the command's `known limits`, the README and `LIMITS.md`: PASS, the bump inside (3.65e-04 from 1) and the steepest descent inside (1.92e-03 from 1) at the row's own step sizes 0.3, 0.2, 0.1, 0.06 and 0.03 (at 0.01 the descent moves the measure by only about 5 single-precision spacings of it, so that size reads rounding), read through the command on one 96 GB card, the same digits on two runs (the second on a 499 GiB host), with the number cloud route, the live transport limiter and the three double-arithmetic dynamics images; the exact route's reading is FAIL. The docs say what PASS, FAIL and NOT PASSED mean and which exit status each has.
- The 3 km storm row's default boundary-layer route (tape-free) differentiates the boundary layer's turbulence closure, the plume's heat, moisture and momentum and the returned boundary-layer height (of MYNN-EDMF c6d08709, under a weak-shear rule at 1e-5 s-2); the exact route (`--boundary-layer taped`) holds them, so the two differ by design and the command prints no fast-against-exact figure. `adjoint-test` and `tangent` run the row's boundary-layer route, the linear model a plain `sensitivity` runs, and say which (`--boundary-layer taped` tests the held form); the 12 km example row runs the same default route on each command it offers (`tangent`, `adjoint-test`, `sensitivity`; it refuses `param-grad`, which has not been run on it). The README's first command, `adjoint-test` on the 12 km example, passes with it (bump and descent inside the bar); near-ground moisture is about 2 to 4 per cent short there (unresolved at the command's step sizes; the held plume speed and condensation), and the held form fails along the descent and near-ground moisture directions.
- `sensitivity --boundary-layer guarded` on the 3 km storm row: the exact route with the boundary layer's mixing differentiated under a weak-shear guard, a named option for near-ground wind questions over short windows (not the default; the command says what was shown and what was not).
- The 3 km storm row's default cloud derivative is the number route (`--cloud-derivative number`): it holds the snow riming ratio where riming is slow and the riming fall-speed boost where a trace of cloud water would carry it to its cap, lets rain drop number and cloud droplet number follow the forecast, gives the rain-snow and rain-graupel collection tables their own slope between bins, and holds snow and cloud-ice deposition only where it would add the species' own mass within 200 s. It runs with the row's transport limiter live on windows up to 30 minutes; a longer window holds the limiter, runs the `gated` route and says so in one line. `--cloud-derivative gated` runs the first two holds with both numbers held at their forecast values; `--cloud-derivative shipped` runs the derivative without those holds. The global rows keep their own cloud images.
- `adjoint-test --plant-error KERNEL:SCALE` plants a known error in the backward code on purpose (`boundary-layer`, `acoustic` or `advection`; the adjoint side only), to show the transpose check catching it: it ends exit status 4 when the error is caught and 5 when it is not. On the 12 km example through the command on one 32 GB card of compute capability 12.0, `boundary-layer:1.01` read 66.8 roundings against the bar of 4 and `acoustic:1.01` 271.5 roundings, each exit status 4; `advection` was not run on a card.
- `examples/differentiable/run-32gb.sh` and `run-96gb.sh` end with the highest exit status of their commands. With every card hidden, `run-32gb.sh` printed three one-sentence refusals and ended 0, so a run where nothing ran read as a success; it now ends 2.
- The 12 km example row states 47,104 MiB of host memory (was 46,080): the release check `adjoint-test --directions all --dot-directions 8` peaked at 46,681 MiB on a host with one 32 GB card of compute capability 12.0.
- The bit-for-bit claim can be walked: `docs/differentiable/GUIDE.md` section 7 rebuilds NOAA's patched reference from the source distribution's `tools/rrfs_44c0849_reference/` (`make_ref.sh` fetches RRFS-MPAS 44c0849 and its submodules at their pins, `SOURCE-PINS.json` names them, `rebuild.sh` builds it, `make_deck.py` renders NOAA's deck, `compare_outputs.py` compares every stored word). Steps 0 to 5 walked from an empty folder reproduced the reference of record's binaries byte for byte; the six-hour `x1.2562` hrrrv5 run from 2023-03-31 12Z, one process, read 0 of 129,420,310 stored words different from native with NOAA's published TEMPO tables (history 25,664,457, diagnostics 3,982,153, restart 99,773,700), on one 32 GB card of compute capability 12.0 with its kernels already compiled.
- `tangent`, `adjoint-test`, `sensitivity` and `param-grad` say which forecast their linear model is of: the exact-mode one (`--physics-mode exact`, the mode every plan is recorded in), where `woof hex forecast` runs correct mode by default; each receipt names it (`physics_mode`). `--physics-mode correct` is refused before any download, because this build has no derivative rows of the corrected arithmetic. The recorder refuses `--physics-mode correct` among the words after `--` (it used to record the correct-mode forecast and label it exact), and the commands refuse a plan whose recorded forecast words end on another mode.
- The adjoint commands judge what the command asked before the machine's state: the card's family and whole size, Python and the `ad` extra, and a bump or region off the mesh are said before free card memory, host memory and disk. On a busy machine a wrong install or a point off the mesh was first told to free memory.
- On the 3 km storm row `adjoint-test`, `tangent` and `param-grad` state the host memory of their own window length on this host (they keep every step boundary, in host memory up to 0.4 of what is available) and are refused in one sentence on a host that cannot hold them: at 59 steps under 102,948 MiB available. Between that and the runner's default store (0.4 of what is available, which needs 158,958 MiB at 59 steps) they run with a smaller store in memory (`--bstore-ram-gib`, said in the output) and the rest in the run folder. `adjoint-test` there had stated 110,592 MiB and held 254,885 to 262,306 MiB on 512 GiB hosts; on a 499 GiB host it stated 303,410 MiB and held 278,824 MiB (19 of 60 boundaries in memory), PASS. A first `sensitivity --steps 59` with its answer check on that host held 240,043 MiB, its reverse sweep 191.3 s and 630.4 s in all, one 96 GB card. The row's default route asks the card for 96,600 MiB (was 96,000; a first `sensitivity` with its answer check held 96,214 MiB).
- `adjoint-test` prints the measured limits of the linear model it tests under its directions (`known limits`, each with what the run read along it) and names on its last line any direction its verdict does not cover because of one; the receipt records them as `known_limits`. The verdict and exit status are unchanged.
- New pages for the differentiable engine: `docs/differentiable/FIRST-HOUR.md` (cards, needs, the first command's output), `GUIDE.md` (a gradient of your own measure, the checks, recordings and their cost, the `libhexad-phys` C library as a variational system's linear model, exact and fast mode, the bit-for-bit claims) and `LIMITS.md`.
- `examples/differentiable/`: the 12 km example on a 32 GB card and the 120 km and 3 km examples on a 96 GB card as scripts, a Python example of two gradients through `SensitivitySession`, and the numbers to expect.
- The window check is judged in single-precision roundings of its dot. The model and its derivative run in single precision, so `<y, M x>` and `<M^T y, x>` cannot agree to better than about one rounding (2^-23 of the dot, 1.2e-07 relative). A direction is inside within 4 roundings (4.77e-07 relative), and over 8 or more directions (`--dot-directions 8`) their signed readings must not lean one way (the mean within 2 standard errors of zero). A missing or wrong derivative term reads tens to hundreds of roundings, or leans one way; rounding does neither. `--dot-bar strict` applies the earlier bar of 1e-07, which lies under one rounding. The command prints each reading in roundings beside the bar.
- On the 12 km row the boundary layer's seven species outputs (`rqcblten`, `rqiblten`, `rqsblten`, `rncblten`, `rniblten`, `rnwfablten`, `rnifablten`) are held in both sweeps of its default route, and `window.json` names them. The 3 km and 120 km rows run without this hold.
- The 12 km row holds the cumulus derivative (New Tiedtke) by name: in a 12 km plan recorded with it on, its 26 launch kinds run as identity in the tangent and the adjoint and `window.json` names them; every door on the row says so in one line. The forecast is unchanged, and the 12 km example's recorded forecast runs no cumulus scheme. The cumulus derivative is not in this release.
- The 120 km full-physics row (`--row hrrrv5-full-x1.40962`) runs its boundary layer `floored` by default: the live mixing's derivative through the turbulence speed is bounded by the factor q*q/(q*q + 0.25) of the forecast's own q, which leaves the forecast unchanged. `--boundary-layer taped` runs the row's own images, whose steepest descent reads OUTSIDE (the command names it). The plain 120 km row is unchanged.
- On the 120 km rows `adjoint-test` runs its own 1-step window (12 minutes) and reruns the real model at eight step sizes a factor of two apart; `tangent`, `sensitivity` and `param-grad` keep the row's three steps.
- `woof.hex.ad_session.SensitivitySession` runs on the 12 km row: each `gradient()` call there is the `sensitivity` command's own program for that measure, as `docs/differentiable/GUIDE.md` says (on the 3 km storm row the session keeps one program loaded between calls). `examples/differentiable/own_measure.py` ends a refusal in one sentence with exit status 2.
- A FAIL line names only what failed: each check that missed its bar, with its reading and bar (the whole-state dot in single-precision roundings, with its test direction), and the directions read OUTSIDE (with the known limit along one, where there is one); it adds the `window` known limit only when the whole-state dot failed, and says a window was not a valid derivative only when a window was not. The direction line of the whole-state check names the seed it ran (`test directions 1..8` for `--dot-directions 8`).
- `python -m woof.hex.ad.record` finds the wheel's own runner (`woof/hex/libexec/ad-binder`) without `--runner`.
- A host card queue tells a command its cards through `CARD_QUEUE_CARDS` beside `CUDA_VISIBLE_DEVICES` (and `CARD_QUEUE_RELEASE`, `CARD_QUEUE_MODE`, `CARD_QUEUE_VRAM_MIB`, `CARD_QUEUE_GPU_DONE`; `woof.hex.card_queue`); a site whose queue exports another prefix names it once in `WOOF_CARD_QUEUE_PREFIX` or `~/.config/gpuwm-hex/card-queue.json`, and hex reads both.

Fixed:
- `--point` (regional, the HRRR intermediate, the country cap) refuses a point at a pole given a longitude other than 0 and names the point it likely means: `--point -90,37.5` built a domain centred on the South Pole. A latitude out of range that reads as a longitude says so too. A core centred on the pole itself is written `--point -90,0`.
- `--point`, `--ellipse`, `--blend-core`, `--at` and `--box` take a value that starts with a minus after a space (`--point -33.9,151.2`); every point south of the equator stopped at "argument --point: expected one argument".
- A start refused because its cycle is not posted yet names the date when it is not today, and how long until it posts: a cycle typed five days ahead read "usually posts around 03:30Z, and it is 16:00Z".
- A start from ICON on the RUC-soil suites (hrrrv5 and the RRFS suites) has soil: ICON's eight soil levels are moved onto Noah's four layers before the start-state program, which reads only four layers or RUC's nine nodes. Before, every land cell started at 0 K and the start was refused.
- With `--physics-profile hrrr-like` (or `config_mynn_mixlength = 1` in correct mode) the MPAS-A MYNN's BouLac downward mixing length takes the sign NCAR/MYNN-EDMF corrected in v6.1.1 (PR 94): where two adjacent levels have exactly the same potential temperature, the length was short by twice the distance a parcel travels into that layer. Exact mode and MPAS-A's default mixing length (2), which never reaches this code, are unchanged.
- `woof hex country` builds its cold start for a profile named with `--forecast-arg=--physics-profile=...`: `hrrr-like` and `hrrr-like-aerosol` take their aerosol fields (`nc`, `nifa`, `nwfa`) from the monthly climatology, as the point and zoom-globe doors already did. Before, the region prepared, its start had no aerosol fields, and the forecast stopped at its first step with "physics profile 'hrrr-like' needs prepared init fields ['nifa', 'nwfa']", so no region could run either profile.
- IFS (`ifs`, ECMWF open data 0.25 degree) reads every archived cycle from 2024-03-18 12Z, at any posted hour. A cycle before 2024-12-02 18Z published no surface geopotential: its terrain comes from the 2024-12-03 00Z field, the same orography. The 2024 soil records (st, stl2-4, swvl1-4) decode, the 06 and 18 UTC runs before 2026-05-12 06Z are read from their scda path, and an hour past a past run's range (f240 at 00/12 UTC, f090 at 06/18 UTC, before 2024-11-12 06Z) is refused at planning. Before, a region from such a cycle started at a later hour failed at its first boundary file.
- IFS ENS (`ifs-ens`, one member) reads the same archived cycles. Its terrain donor reads the cycle's own oper or scda step-0 z, or the 2024-12-03 00Z z for a cycle before 2024-12-02 18Z, and a member selects the 2024 soil records (st, stl2-4, swvl1-4). Before, a member from a cycle before 2024-12-02 18Z failed at its first file, and a 2024 member had no soil.
- A start from IFS before the 2025-11-20 12Z run (`ifs`, `ifs-ens`), and every start from AIFS (`aifs`, `aifs-ens`), has snow on the ground. ECMWF open data published no snow before that run, and AIFS publishes none, so these starts began with none anywhere. They now take the same cycle's GFS snow water equivalent at the same lead (one 0.5 MB record). An IFS start from 2025-11-20 12Z on reads its own snow, as before.
- Hex regions from ICON (`icon`, DWD open data) get lateral boundaries through the run, and an ICON run can start at a later hour. The row reads every hour DWD posts (00/12 UTC: hourly to f078, then 3-hourly to f180; 06/18 UTC: the same to f120), each record is remapped with its own lead and the run's source cycle, and the GFS column above 30 hPa is read to f384. ICON's single-stream objects download 8 at once. Before, every ICON region was refused at planning.
- The regional door takes `--member` for an ensemble source (GEFS). The start and every boundary hour read that member, and a missing or out-of-range member is refused before the mesh. Before, every GEFS region on this door failed after its mesh was built.
- Hex regions from ERA5 take their boundaries from ERA5's own analyses, hourly. Before, both region doors refused every ERA5 region at planning ("era5 declares no forecast cadence for its boundaries"). Each boundary hour keeps only its intermediate and its receipt, so a 48 h ERA5 region no longer writes about 245 GB of downloads and composed frames.
- A region whose length is not a whole number of its source's posting steps reads the next posted hour past its end, on both region doors. Before, such a region (ICON 100 h, IFS 25 h, GFS 125 h) was refused at planning; a run past the cycle's last posted hour is still refused, and the refusal names that hour.
- A country region from ICON tells its boundaries the levels its boundary files hold (ICON's 19 and the GFS levels above them: 27). Before, every boundary hour was refused after it was decoded.
- `moving case --member N` writes the storm-following case's ensemble member, which `moving stage` reads, so a storm-following run from GEFS starts. A member on a source with no members, or one that is not a whole number of zero or more, is refused before the case is written.
- A country region reads as many source hours at once as its host has room for (half its processors, 2 to 8; `--endpoint-workers` still sets it). Its boundary files are the same bytes; ICON boundaries were ready in about half the time on a 16-core host.
- A new start row, `aifs-ifs-soil`: AIFS with the same cycle's IFS soil below 28 cm, so the RUC-soil suites (hrrrv5 and the RRFS suites) can start from AIFS. Before, such a start left every land cell at 0 K and was refused.
- Regional views draw the 2-5 km updraft-helicity tracks (the maximum over 1 h, 3 h and the run), as the WOOF-ArWen route does.
- Soundings and meteograms of a variable-resolution globe whose grid file is on the unit sphere were headed "Variable-resolution globe to 0 km"; the heading now gives the mesh's finest spacing.
- A global start whose pole cell lies a hair past 90 degrees (the x1.40962 mesh) is read as the pole instead of refused.
- `woof hex forecast` refuses, before it takes a card, a start file whose soil levels belong to another land model.
- `woof hex forecast` with a grid, its static and a start file built on that pair by `woof hex init` or `init-source` runs. Before, the start file's parent named only the static, and the forecast was refused before its first step ("static parent_id does not match grid file_id"); the manual's quickstart was one such run.
- `woof hex global` finds `rapidgzip` beside the Python interpreter when that folder is not on PATH.
- A wheel built from the source distribution downloads the nine pinned engine bridges by SHA-256.
- `pip install -e .` no longer fails while writing `kernel-set.json`.
- On a variable-resolution mesh the horizontal mixing's mesh scaling is computed with GNU `powf`, the power function native MPAS-A built with gfortran uses, in every mode. With it, in exact mode with strict numerics, one-hour hrrrv5 forecasts on a 3 km and a 12 km limited-area cut match native RRFS-MPAS 44c0849 in every word of every history, diag and restart file (the 12 km one through the plain door, and with New Tiedtke cumulus); before, the 3 km case differed from its first step. The regional kernel set is minted again at the new sources.
- In exact mode a limited-area run drives each boundary scalar from the boundary species native RRFS-MPAS 44c0849 applies in that slot (it exchanges rain number and ice number at the boundaries). Correct mode keeps each species on its own boundary field.
- A limited-area forecast with a physics suite clamps negative scalars once a step, before the cloud scheme, as native MPAS-A does. On the shared dycore driver a second clamp ran after the cloud scheme; the RRFS driver already ran one.
- A card hidden with an empty `CUDA_VISIBLE_DEVICES` (or one starting with -1) was handed to the derivative runner as card 0. Now the commands refuse in one sentence where the runner would start, and before they read a card's memory or family (`nvidia-smi` does not follow `CUDA_VISIBLE_DEVICES`).
- A 2024 IFS start can be fetched: an archive answering 429 or 503 ("slow down") is waited out on its own limit of 40 tries, at most 30 s apart; any other failure keeps the usual ten tries.
- `sensitivity.nc` and `tangent.nc` hold the latitude and longitude of each cell centre and edge midpoint in degrees (`latCell`, `lonCell`, `latEdge`, `lonEdge`), and each field names its pair in `coordinates`, so a gradient can be placed without the mesh file. `SensitivitySession.gradient()` returns `latCell` and `lonCell`.
- The `sensitivity` map of a `qv` measure draws `dJ_dqv`. Before, it showed `dJ_dtheta`. The map of a measure of a field other than theta, theta_m or qv draws `dJ_dtheta`. For every measure other than theta and theta_m, the command prints one line naming the field it draws, the level, and the measure's own levels.
- The 12 km example row has 59 levels, as its recorded plan does. It said 55, so `--level 56` to `--level 59` were refused.

## 0.5.0

Requires gpuwm>=3.0.0,<3.1.

New:
- Runs on gpuwm 3.0, released with it. On the regional, global and hrrrv5 gate cases the MPAS route gives output bit for bit the same as on gpuwm 2.9.13. WOOF-physics runs follow gpuwm 3.0's physics (its changelog), for example its new start for Noah-MP snow layers.
- Physics defaults are the latest upstream releases; every pinned version stays selectable by name, and the bitwise proofs run the pins.
- The RRFS route runs MYNN v6.1 by default (MYNN-EDMF v6.1.1 + MYNN-SFC v6.1.0). `--physics config_mynn_version=pinned` runs RRFS 44c0849's MYNN, bitwise to native.
- TEMPO v3.2.5 is the default TEMPO on the RRFS route, with the hail-hyperaware category on. `config_tempo_version = 'v3.0.3'` runs the RRFS 44c0849 TEMPO; `--physics-mode exact` runs v3.0.3 unless a version is named.
- MMM-physics moves to 550b5b4 (WRF v4.8.0) for YSU and the revised MM5 surface layer, with the KIM form-drag option (off by default). `mmm_version=a4baf7f` runs the MPAS-A v8.4.2 code.
- KIM orographic drag (MPAS PR #1409) is selectable with `--physics gwdo_version=kim2026`. The v8.4.2 drag stays the default. The KIM option builds its orographic statistics with gpuwm 3.0's static builder.
- `--physics-mode exact` runs every pinned scheme (TEMPO v3.0.3, MYNN 44c0849, MMM a4baf7f) unless the run names a version.
- Pin bookkeeping: UGWP MPAS_20261104, RUC ef5c949, GFL 873b414, rrtmgp-data v1.9.2, with identical output.

Fixed:
- The memory check for an hrrrv5 run uses hrrrv5's own measured runs. A 30 km hrrrv5 globe was admitted with about 14 GB less than it uses, on one card and split over two or four.
- The kernel-pack and physics-resource downloads retry when the release host answers with a temporary error.
- Limited-area runs and hrrrv5 runs load three more kernels from the kernel pack instead of compiling them at every start.
- WOOF-physics runs load the Grell-Freitas kernel and the engine's other physics kernels from the kernel pack. The Grell-Freitas kernel compiled for about 90 s on one core at every run that uses it, so every move of a storm-following region waited that long.
- TEMPO picked over an WOOF-physics suite loads its kernels from the kernel pack. It compiled one engine kernel for about 30 s on one core at every run.
- Two `woof hex global` runs started together on an empty cache both get the mesh; one of them used to stop in its mesh stage.
- A microphysics scheme picked over an WOOF-physics suite (NSSL 2-moment, P3, TEMPO, also TEMPO beside Grell-Freitas) runs: it gets its extra fields in the start file, on every door, and NSSL draws its first reflectivity frame. On gpuwm 2.9.13 these picks stopped before the forecast; they need gpuwm 3.0.
- TEMPO picked over an WOOF-physics suite steps at 150 s or less. A default step above that takes 150 s, and a longer `--dt` stops before the run and says why. On the 120 km globe, TEMPO at the mesh's own 600 s step stopped within its first 40 minutes, and at 300 s its rain water was still growing after an hour; at 150 s it ran 6 h with bounded fields. MPAS-A suites that carry TEMPO (hrrrv5) run on the MPAS route and are not affected.
- `woof hex score` on a limited-area run scores only observations inside the region.
- In correct mode, IAU applies every scalar increment the analysis file carries (cloud, rain, ice and graupel numbers, graupel volume, aerosol numbers), not only the moist masses. Exact mode is unchanged.

## 0.4.15

Requires gpuwm>=2.9.12,<2.10.

Fixed:
- A 60 km global run with MPAS physics starts on a 16 GB card. It was refused for memory it does not use.
- Turning on SST, sea-ice or deep-soil updating with `--physics` no longer raises the memory price.
- Shortwave radiation holds about 720 MB less at the 60 km memory peak, with the same results.
- Killed runs no longer leave their stream handoff files in /dev/shm; the next run clears them.
- The GFS source carries its dated surface forecast, and S2S runs take SST and sea-ice forcing from any source that has one.
- S2S products and energy rows run on the MPAS-physics route.
- An interrupted analysis start is rebuilt on resume, and start-source receipts are written whole.
- Global mesh-plan receipts are standard JSON: a uniform globe wrote `Infinity`, which strict JSON readers refuse.

## 0.4.14

Requires gpuwm>=2.9.12,<2.10.

Fixed:
- Native MPAS restart files now restart the dynamics on every physics suite. On the default route a restart continues the run that wrote it exactly; with `--numerics strict` it reproduces native MPAS's own restart.
- Checkpoint resumes and same-mesh resumes of storm-following regions on MPAS physics continue the run exactly, on one card or several ranks.
- Several ranks on one card use much less memory: radiation work space is shared between them and the TEMPO tables are held once per card.
- Memory admission prices MPAS-physics runs from measurements on this release: one member at 120, 60 and 30 km, co-resident members, ranks sharing a card and one rank per card. Shapes that were refused before now start.
- Same-host ranks no longer grow their memory over a long run.
- `--samehost-ranks threads` runs again on both physics routes.
- Waves run on several ranks and cards with one wave model per run, give the same numbers run to run, keep their state in checkpoints, and runs on one host download the bathymetry once.
- WOOF-physics runs with waves start on the native global meshes.
- WOOF-physics runs write the 2-5 km updraft-helicity maximum and draw its maps, on one card, with local time stepping and on several cards.
- Variable-resolution globes with a coarse background draw their "around the core" map instead of stopping the run.
- A region run no longer stops now and then with "boundary intermediate digest differs".
- Runs with observation scoring turned off finish instead of stopping after the forecast.
- RUC land: frozen-soil runoff matches native MPAS in the last bit.
- Strict runs refuse TEMPO tables that are not the strict ones, and a named table folder must hold every table.
- Prebuilt kernel packs cover NVRTC 13.5.37 and 13.4.59, so a fresh `[gpu-cu13]` install starts without compiling. The RRFS MYNN-EDMF kernel compiles to the same machine code every time.
- `recast-woof[gpu-cu12]` and `[gpu-cu13]` also install woof's extra of the same name, so the pair resolves one CUDA stack: on CUDA 13 that is NVRTC 13.4.92, the one this release was gated on (before, a fresh `[gpu-cu13]` install took NVRTC 13.5.37, which gpuwm 3.0 excludes).

## 0.4.13

Requires gpuwm>=2.9.12,<2.10.

Fixed:
- A fresh `recast-woof[gpu-cu13]` install loads prebuilt kernels again instead of compiling them for about 100 s: the extra keeps NVRTC below 13.5, which has no pack yet. A 13.5 pack comes in a later release.
- `woof hex doctor` warns when the loaded NVRTC has no prebuilt kernel pack.
- Storm-following and setup-following runs write the 0-1/0-2/0-3 km updraft-helicity maxima on every segment.
- The README, the PyPI page and the manual state this release's version, engine range and kernel packs, and the PyPI page's links work.

## 0.4.12

Requires gpuwm>=2.9.12,<2.10.

New:
- Regional forecasts start from RRFS v1, with separate boundary sources and cycles.
- HRDPS and RDPS regional starts, with deep-soil and upper-air donors.
- Held-Suarez forcing on global meshes (`ra_lw_physics = 31`).
- Opt-in hurricane line: cyclone tracking, HAFS starts and storm-following regions.
- Opt-in wave forecasts, stations and maps.
- SPPT and SKEB stochastic physics, written from the published method (opt-in).
- 0-1, 0-2 and 0-3 km updraft helicity maxima in history and on maps.
- A 10 km global mesh, with parallel download and unpack.
- An experimental AMD (ROCm/HIP) backend, opt-in. CUDA stays the default.
- Storm-following regions run on several cards.

Changed:
- RRFS conus3km transport went from 93.4 ms to 71.5 ms.
- hrrrv5 with the storm scheme runs at 1.18x the MPAS-physics step, down from 1.60x, and its final pass went from 227 s to 31 s.
- Less device memory: 120 km MPAS 10.44 to 5.49 GiB, 60 km engine 14.95 to 11.96 GiB, an hrrrv5 region 6.49 to 2.86 GiB.
- Less host memory during mesh preparation and history writes.
- Sources are prepared and maps finished across more cores, and a region's source preparation runs beside mesh preparation. Sub-area end-of-run maps went from 81.5 s to 13.5 s.
- Process-rank device memory is priced from its measured whole-run peak, and low-memory forecasts are priced before launch.

Fixed:
- Four-card MPAS-physics runs start: the process transport links only the ranks that share halo words.
- 1 km runs split across cards no longer stop at random: each card checks only the columns it owns.
- rrfs_v2_dev and every column suite without Noah-MP run again, on one card or several.
- Reflectivity maps include the rain from active cumulus schemes.
- Coastal water cells take their sea temperature by the WPS SKINTEMP rule.
- A refused cap mesh is built at another centre and turned to the requested point.
- Stale run files are recovered, MPAS device memory is checked before startup, and waiting ranks stop when the forecast coordinator fails.
- Native restarts, checkpoints and history timing are preserved.
- Runs that write checkpoints no longer write zeros for boundary-layer height, surface heat fluxes and reflectivity in their first frame.
- `--dynamics KEY=VALUE` now reaches runs on the MPAS-physics route.
- A run resumed from a checkpoint keeps its maps' start time, and frames written past the checkpoint are set aside.
- The 96 -> 3 km zoom globe is priced from its measured peak, so restarts that fit are admitted.
- Fixes to source soil layers, static culls, field units and worker refusals.

NOAA GSL UGWP is now credited under its Apache-2.0 licence in NOTICE.

## 0.4.11

Requires gpuwm>=2.9.11,<2.10.

New:
- `hrrrv5` on the 96 -> 3 km zoom globe: `woof hex mesh-plan --global-mesh ... --run --geog ROOT --forecast-arg=--physics-suite=hrrrv5` builds NOAA's RRFS start state and the GSL drag statistics itself. `--forecast-arg=--physics=config_convection_scheme=cu_grell_freitas_li` adds NOAA GSL's scale-aware Grell-Freitas on the GPU as the labelled variant "hrrrv5 + storm scheme", so the coarse cells keep their convective rain (hrrrv5 itself has no cumulus scheme); it fades out on the 3 km cells.
- `woof hex forecast|global --wind-farms uswtdb|PATH` runs Fitch wind-farm drag and turbine TKE inside MYNN on globes and zoom globes, with per-turbine and per-farm power and hub wind in history (opt-in).
- `hrrrv5` on any region: `woof hex country` and `woof hex regional` with `--forecast-arg=--physics-suite=hrrrv5` start from NOAA's RRFS init (case 7 on the region, case 9 boundaries) from GFS or IFS, on a circle, an ellipse (`--ellipse`) or a drawn outline (`--shape`, Shape row or GeoJSON), on one card or several (`--samehost-devices 0,1,2,3`).

Changed:
- A static built for hrrrv5 reads ERA5's deep-soil temperature (`soiltemp_era5_1deg`) instead of NOAA's ISLSCP-I `soiltemp_1deg`, whose licence is unclear: about 2 K warmer over land on average (docs/rrfs-init.md). `--deep-soil-temperature islscp-i` selects NOAA's by name. NOAA's own conus3km static is unchanged.
- Simulated radar during a hex forecast reads its radar columns from each committed state, and its backpressure waits follow the radar consumer's real progress, so radar keeps pace with the run.
- Hex products keep pace with a fast forecast: live frames are drawn side by side and converted once, a zoom globe's whole-globe view and its context view are converted at their pictures' pixels (no context tiles unless asked), and the frame cache leaves 10 % of its disk free. A whole globe finer than its picture is drawn on the picture's grid, so its renderer's memory no longer grows with the mesh.
- A zoom globe's `export --window global` is a stack, each region at the detail the model has there (the sphere at the outer spacing, a lat-lon box per ring, the core on its own box with the usual coordinates), and `export --follow` writes it beside the forecast. `woof hex regional` draws each frame as it lands.
- Storm-following regions on the MPAS-physics route move about four times faster: the forecast process stays on the card across moves, prepares the next region while the current one runs and hands the state over in memory (about 45 s to about 11 s per move on one 32 GB card of compute capability 12.0). Output is unchanged; `--no-resident` keeps one process per segment.

Fixed:
- GFS starts on the Noah land model (the MPAS-physics default) from cycles after 2026-10-28 no longer stop at init ('soil contract does not cover this analysis date'): the cold-soil contract is keyed on the GFS analysis itself (its model, soil layers and land model, read off the donor file) instead of an end date, so an unchanged GFS keeps the soil remap.
- No case the cold-soil remap cannot serve stops an init any more: a GFS start from a later forecast hour (init-source, regions and moving cases), a land model other than Noah (the WOOF-ArWen route's Noah-MP, RUC), a missing or late donor, a cycle before GFS v16, a GFS analysis from another land setup, an all-water region and the rest start from the source's interpolated soil, as before 0.4.10, and the init's log and receipt say why. `--soil-remap on` refuses instead.
- A limited-area region started from GFS (country and region doors, hourly boundaries) no longer stops at its first boundary hour ('this cold-soil donor row is analysis-only'): only the run's start takes GFS's cold-soil donor, as the regional door already did.
- RRFS v2 `hrrrv5` forecasts take `--stream-input invariant=FILE`: a registered input stream the run binds is read once at the start instead of being refused as inactive.
- RRFS v2 `hrrrv5` history draws maps again: its aerosol optical depth (`aod550`) declares CF units '1', so the converter no longer refuses it.
- `woof hex country --forecast-arg=--physics-suite=hrrrv5` no longer dies as its forecast starts (KeyError 'nscat'), from GFS or IFS.
- A physics-resource cache that lost RRFS or MPAS tables (a cleaned disk) fetches them again instead of failing on a missing table file.
- Map titles name the view and the spacing its picture shows ('Core zoom 1-4.1 km', 'Whole globe 1-129 km') instead of the whole mesh's range; `--view-label VIEW=TEXT` passes a caller's own words.
- RRFS Grell-Freitas-Li (`cu_grell_freitas_li`) runs on the GPU-resident route with no native library: it no longer stops at start ('init_convection for GFL / Tiedtke schemes has no ported path'), at its first step ('cached extent conflict for diag_physics.vcpool') or on its momentum carriers ('sub3d_rucuten_p is not allocated'), and its columns run in wide launches instead of 64 at a time.

## 0.4.10

Requires gpuwm>=2.9.10,<2.10.

New:
- RRFS-MPAS `hrrrv5` runs with no native library: its physics runs GPU-resident on the ported fork framework, and its history and diagnostics are written by `rw_mpas_stream` with the fork's stream contract.
- `woof hex init --physics-suite hrrrv5` (and every RRFS-MPAS suite) makes the initial condition and hourly boundaries the way RRFS does from GFS: the RRFS fork's init_atmosphere ported to Rust, with RUC's nine soil levels, the L60 grid, TEMPO aerosols, the fork static and the GSL drag statistics. Equal to the fork's own init on every stored value (docs/rrfs-init.md).
- `hrrrv5` runs the MPAS commit NOAA's RRFS v2 runs (RRFSx/MPAS-Model 44c0849): a 6 h x1.2562 forecast in strict numerics writes every history and diagnostics word equal to native 44c0849. `--physics-pin-set rrfs` keeps the previous pin.
- RRFS `hrrrv5` runs NSSL two-moment microphysics (`mp_nssl2m`) on the GPU; a 3 km step costs about 1.17x the TEMPO default.
- RRFS-SD smoke and dust run on the GPU on the default 44c0849 pin; a 3 km step with real fires costs about 1.12x the same run without smoke.
- RRFS at 3 km steps faster: TEMPO microphysics (176 -> 143 ms of a 3 km step) and the limited-area dycore's stencils and acoustic solve (about 12 % of the step), with every word unchanged in strict numerics.
- The RRFS init engines (`rw_mpas_init_v831`, `rw_mpas_gsl_oro`), which gpuwm 2.9.10 ships in its release bundle rather than its wheel, are staged automatically the first time an RRFS init needs them.
- Optional Icechunk output stores native forecast history as atomic Zarr v3 snapshots, locally or on S3 (`--output-format netcdf,icechunk` on every forecast door; needs gpuwm 2.9.10, whose writer is fetched on first use).

Changed:
- MPAS-physics history and diagnostics files are written lossless-compressed (NetCDF-4, the same values in a fraction of the disk), compressed on every core by the engine's `rw_mpas_stream`. Init, restart and boundary files keep their native format. `GPUWM_HISTORY_COMPRESSION=none` writes them as before.
- Regional GFS cold starts (zoom globe, limited area, storm-following) default to correct numerics with the `hrrr-like-aerosol` profile: aerosol-aware Thompson with `nwfa2d` initialisation, the corrected MYNN cloud merge, cold-start aerosol emissions, soil moisture mapped by relative wetness and the land carry. Forecasts on those runs change; the step costs about 1.03x the plain suite's.
- A hex region driven by a global source (GFS, IFS, GEFS) takes its boundaries from every lead the source posts (GFS hourly, IFS and GEFS 3-hourly) instead of every 6 h, can start at any posted lead, and `--boundary-interval-hours` picks a coarser step. Boundary files are written in parallel.
- GEFS member inits and boundaries download only the records the init reads, about 34 MB instead of 106-118 MB per member and lead.

Fixed:
- Limited-area runs (RRFS `hrrrv5`, hex limited-area regions) take less card time per step: the vertically implicit acoustic solve runs level-parallel around its column sweeps and the acoustic flux sums read the mesh tables in thread order. Every word is unchanged in fast and strict numerics.
- A local-time-stepping run on MPAS physics records every class step, the coordinator's work between them and the loop's own measured rate in `native-runtime-timings.json`; it used to hold only the class that finished last, so most of each step was unlabelled.
- A local-time-stepping profile run (`WOOF_HEX_LTS_DEVICE_SPANS=1`) records each class step's device time. The default receipt's per-class rows are host wall, which on one card includes the device work queued ahead of a class, and the receipt now says so.
- The zoom-globe receipt (`global-vr-receipt.json`) names the physics mode the forecast ran. A run that named a suite but no mode ran correct mode, and the receipt said exact.
- A hex run on MPAS-A physics started from HRRR (or any first guess that carries hydrometeors) starts from its cloud, rain, ice, snow and graupel and HRRR's own numbers, as the hrrrv5 route does, instead of from no condensate (no echo at hour zero); `woof hex init --first-guess-hydrometeors no`, and strict numerics, keep MPAS-A v8.4.2 case 7's dry start. Needs gpuwm 2.9.10's `rw_mpas_init`; an older engine is a named gap.
- A hex run started from GFS also starts from GFS's own cloud, rain, ice, snow and graupel (the GFS rows now decode them), instead of from no condensate.
- The hour-zero radar maps of the MPAS-A suites (Thompson microphysics) show the reflectivity of the starting state instead of nothing.
- So does the hour-zero radar map of a mesoscale_reference run (WSM6 microphysics).
- Map subtitles no longer cut a long `--model-label` mid-word: it ends on a whole word with '...', and `--label` names only the files.
- Limited-area runs with many tracers on few cards no longer crash in their first step: NOAA's conus3km RRFS domain now runs on 4 x 96 GB cards, with less device memory per card.
- Multi-card runs (same-host rank processes, such as RRFS `hrrrv5` on several cards) no longer recompile their GPU kernels in every rank process before the first step: each rank uses the forecast process's warm kernel cache, so step 1 on 4 ranks went from 11.5 s to 2.2 s, with every word unchanged.
- Multi-card limited-area runs read only their own rows of each boundary file: every rank process used to read each boundary file whole (13.3 GB a boundary hour on NOAA's conus3km) to keep its share. Each now gathers its rows from the shared page cache, with about 13x less kernel time and a fraction of the host memory per rank, and every word unchanged. Each rank's receipt also splits its CPU time into start-up, first step and stepping, with the kernel time per thread.
- DA cycles on the RRFS hrrrv5 suite accept their own soil state: soil moisture under the RUC land model is bounded by RUC's porosity, not Noah's.
- An MPAS-suite forecast refuses an RRFS init made by another fork pin's producer than its own route's, and the refusal names both ways to fix it.
- `country --polygon` gives a drawn region the grown halving ladder, so `--fine-dx-m` is the spacing it gets, and a large drawn region keeps every side of its grown bands.
- Hex starts from HRRR: 10 m wind and 2 m humidity are filled on regional boxes west of Greenwich; HRRR's own cloud, rain and ice numbers and its RUC soil nodes reach the start; the HRRR crop stops at HRRR's edge instead of refusing.
- Hex starts from HRRR with no whole HRRR file on disk download the records their decoder reads (cloud, rain and ice numbers, 2 m humidity and the analysed aerosols) instead of failing at the intermediate stage.
- On the RRFS suites the first history frame carries reflectivity (`refl10cm`, its column maximum and the 1 km level) from TEMPO's own operator instead of zeros; the exact mode keeps native MPAS's zero. On a multi-card run it is formed in column slabs (1.3 GB on rank 0's card at any mesh size; it was 8 GB on NOAA's conus3km), not from a whole copy of the global start state beside the first step.
- A regional run on the `hrrr-like-aerosol` default fits a 24 GB card of compute capability 8.9 where it fits: admission prices it from a measured run on that card instead of refusing it.
- `woof hex regional` runs RRFS `hrrrv5` end to end (`--forecast-arg=--physics-suite=hrrrv5`): RUC initial and boundary files, the resolved namelist staged, GSL drag statistics on any mesh, and no uncomputed or empty fields in the default streams; an initial file whose land soil came out at 0 K is refused by name.
- Same-host rank processes exchange halos with one socket header per field set instead of one per round, and check the round order in shared memory (output unchanged).
- Region and nest triggers on updraft (`wmax`), CAPE (`mucape`) and 2-5 km updraft helicity (`uh25`) arm and fire on both physics routes; they were refused at arm, so only reflectivity triggers worked.
- Same-host rank processes no longer each hold the whole shared mesh or a second, unused copy of the TEMPO lookup tables, so multi-card runs on large meshes use much less host memory.
- The forecast process of a multi-card run (same-host rank processes) releases the global initial state and the other ranks' inputs once every rank's inputs are cut, instead of holding them for the whole run. Each rank's launch receipt now records its own peak host memory (`max_rss_mib`); it used to show the forecast process's memory at launch.
- `WOOF_HEX_EXCHANGE_TIMING=1` records the same-host halo timings on the MPAS physics route too, for rank threads and rank processes; unset, nothing changes.
- MPAS physics forecasts no longer wait for the card at the end of every dynamics step: the step check is read at most one step later, before any output, so the host queues the next step while the card works. Output is unchanged.
- An RRFS `hrrrv5` run resumed with `--restart-from` continues the straight run word for word in correct mode, on one card, and on same-host ranks on global meshes.
- MPAS-physics runs on same-host rank processes (RRFS `hrrrv5` on several cards, global meshes) no longer crash at their first `--checkpoint-hours` checkpoint, and each rank now writes its own share of the checkpoint beside the step loop instead of rank 0 gathering and hashing the whole state while every card waits. `--restart-from` reads both the sharded and the one-file checkpoints.
- A multi-card run whose rank process dies (killed, or out of memory) now stops within seconds with that rank's failure named, instead of hanging until an outer timeout: the other rank processes are stopped at once, and a forecast process that does not stop by itself within 10 s exits with code 1.
- MPAS-physics history files open in netCDF-C again (ncdump, netCDF4-python, xarray, ncview, NCL): the lossless writer no longer puts an empty `_Netcdf4Coordinates` attribute on scalar variables such as `isice_lu`, which netCDF-C refused with "NetCDF: HDF error". Every value in the file is unchanged.
- Limited-area runs on one card on the MPAS physics route (RRFS hrrrv5) take the DA hand-offs: JEDI backgrounds and analyses, checkpoints and restarts with lateral boundaries, and IAU; a restart or an unchanged analysis continues the forecast word for word.
- Limited-area runs on several cards on the MPAS physics route take checkpoints and restarts with lateral boundaries; a restart continues the forecast and its diagnostics word for word in correct mode, including window accumulators at a checkpoint between diagnostics frames. IAU on a limited area stays on one card.
- A limited-area run on several cards whose namelist asks for IAU (`&iau config_IAU_option`) is refused when it starts, as the `--iau-*` flags already were, instead of on every rank after the whole multi-card launch; IAU on a limited area runs on one card.
- Ensemble members that share a card use less GPU memory; a single run keeps its memory use and speed.
- RRFS conus3km on 8 cards starts sooner: the limited-area inputs are read while the pools are transported, each rank receives the global mesh once, and the mesh checks run on many threads.
- A credit the start data asks for (`WOOF_HEX_SOURCE_CREDIT`, e.g. ECMWF open data's CC BY 4.0 line) is added to each map's own source line and fitted to the map's size, so ensemble member maps keep their member number and the credit is never cut.
- A finished forecast no longer hangs at exit (holding its card) when a kernel compile worker was stopped while it returned its image.
- Kernel compile workers end with the forecast that started them, however it ends (finished, failed, stopped by a signal or killed), instead of staying behind holding memory.
- Local time stepping on the MPAS physics route checkpoints and resumes (`--checkpoint-hours`, `--restart-from`); before, those options made it run the fixed step.
- A start with no kernel pack compiles every physics kernel on the parallel compile pool, Grell-Freitas and Thompson's column module included, and a run with its own cache root reads the box's kernel store and packs.
- Zoom globes and country regions keep their mesh's measured stable step when it is shorter than the MPAS suite's default step.
- Storm-following regions on a known path prepare their next regions from the start, by rotating the premade mesh, so moves land on time; the run summary names every decided move and hold.
- `--device N` on `woof hex moving run` and the moving doors is the Nth card the process already sees, so a card queue's lease holds instead of the run landing on physical card N.
- A GFS cold start whose mesh has land cells far from any GFS soil point (Kerguelen, Tahiti) starts: those cells keep the cold-init soil instead of refusing the whole init.
- `woof hex regional --shape` and `--ellipse` (drawn limited-area regions) pass the HRRR intermediate stage instead of refusing after the mesh is built.
- An init from ECMWF open data (`--source ifs`, `ifs-0p1`, `aifs`, `ifs-ens` or `aifs-ens`, any door) has sea ice. ECMWF publishes sea-ice thickness only (AIFS no sea-ice field), so every ECMWF init started ice-free; the rows now take the same cycle's GFS analysis sea-ice concentration (two records, about 130 kB) as the init's surface input, interpolated over water with its own land mask.
- `--source ifs-0p1` refuses its first cycle (2026-10-20 06Z, published without soil layers) before the mesh, the static or any download, naming the `ifs` row as the remedy, on `init-source`, `global`, `mesh-plan --run` and the regional doors; a cycle before that one is refused as predating the publication. A row declares this in its new `cycles` block.
- IFS, IFS 0.1, AIFS and IFS ENS starts download only the records the init reads, and IFS inits carry the real 2 m temperature and humidity.
- Hex with Regional nest maps are headlined `nest 3 km` instead of `d01 3 km` (with gpuwm 2.9.10).
- `woof hex render --products qpf_1h` (or any windowed product) over several history hours draws the window instead of refusing every run: naming a windowed product puts the frames in one store, as `--series` does.
- A delayed start reads hex history under its own variable names and keeps soil water and snow, so delayed-start backgrounds take their surface from history instead of the initial state.
- A regional parent run shorter than 15 steps completes: the boundary mint runs inside the boundaries the run admitted.
- `woof hex moving check --device cpu` runs in about a minute instead of 20 on one core, with the same results.
- A missing geography set or static/initial file is refused with the command that fixes it.
- `woof hex forecast` takes linked input files (`--init`, `--grid`, `--static`): it reads the files the links reach and finds the inputs staged beside the links, so an RRFS run directory of links reads its invariant file. A deck input the run reads at start and cannot find is refused by name instead of running on the initial file's land use.
- Multi-card forecasts on the MPAS-physics route run one process per card, so a plain install scales on any Python (8 cards: 0.145 s per step on Python 3.12). `--samehost-ranks threads` keeps the one-process executor.
- Multi-card forecasts on the WOOF-physics route also run one process per card, so their host work no longer shares one core on Python with the GIL (output unchanged).
- On 8 cards Thompson and the other per-card physics modules no longer reload every step: their module caches hold every card (output unchanged).
- `woof hex mesh-plan` prices a globe on the physics it will run, per card at the card count it runs on (`--cards N`), and names the fewest cards that hold it, so a 96 -> 3 km zoom globe is no longer said to fit a card it overflows.
- One-card local time stepping writes history in a child process off the step thread and no longer synchronises the card at every class step (MPAS physics 62.1 -> 58.0 s per model hour, ArWen physics 63.3 -> 57.8; output unchanged).
- Strict runs no longer compile the corrected MYNN kernel on one core at the first physics step: the kernel packs carry it, and the kernel cache is shared safely between processes.
- Strict runs on a fresh box no longer compile kernels on one core at the first step: the kernel packs carry strict images of every recorded unit (strict first step 547.6 -> 22.9 s, output unchanged), and multi-card rank threads compile their first-use modules at the same time.
- Ensemble members start faster: kernels are cached box-wide and planned once per configuration, the doors import only what the command needs, and the dycore loader reads on host threads.
- The MPAS v8.4.2 WSM6 microphysics runs on the GPU: its maths header ships with the package (it was missing since 0.4.1).
- `mesoscale_reference` (WSM6) runs about 3x faster in fast numerics: each column runs on one warp with its levels across the lanes, fast arithmetic, and the WSM6 constants initialised once per card. Strict numerics is unchanged.
- YSU boundary-layer columns run in one launch instead of 128 at a time (output unchanged): `mesoscale_reference` on a 96 -> 3 km zoom globe (149,322 cells) steps in 0.33 s instead of 1.32 s on one 96 GB card of compute capability 12.0, the same as `convection_permitting`.
- A `mesoscale_reference` run no longer compiles the corrected WSM6 kernel on one core at start: the kernel packs carry it.
- New Tiedtke convection keeps one pipeline per card, so same-host ranks no longer rebuild it every step or read another card's.
- The IAU increment a DA member builds at start-up is written on all cores with its header defined once, so a DA member reaches its first kernel in seconds instead of half a minute; the increment file and its receipt are unchanged.
- MPAS's own `mesoscale_reference` suite (WSM6, New Tiedtke, YSU, MM5 surface layer), Kessler and Thompson-aerosol microphysics, and the original Tiedtke and Kain-Fritsch convection run on the GPU with no native library (24 h strict, each: every word equal to native MPAS-A v8.4.2). Thompson-aerosol and WSM6 step within about 1.2x of the default suite.
- The RRFS-MPAS `rrfs_convection_permitting` and `rrfs_mesoscale_reference` selections and New Tiedtke on `conus12km` run with no native library; RRFS runs can start from a DA state stream, and the non-stationary gravity-wave drag runs on the GPU.
- New Tiedtke runs on every engine release (the timestep argument is bound under either engine name), so `mesoscale_reference` no longer stops at its first convection call.
- A limited-area MPAS-physics run takes IAU on one card, so a regional DA cycle hands its analysis to the forecast.
- RRFS `hrrrv5` runs on several cards of one host, and each rank reads only its own rows of the boundary files.
- Multi-card runs validate the device mesh once and expand output stream field lists once, so 8 same-host ranks are no longer held back by host checks; `--samehost-transport peer` is honoured instead of silently dropped. RRFS start-up runs its stages off one core.
- Multi-card runs no longer re-check the mesh and stream lists every step (r700 8 cards: 0.276 -> 0.224 s per step).
- RRFS-MPAS (`hrrrv5`) on several cards runs one process per card too: 60 km global on eight 32 GB cards of compute capability 12.0 steps at 3.9-4.6 s per forecast hour (was 6.8 s), 30 km 15.2 s (was 19.5 s), and 8 cards now beat 4. Same output words as rank threads in strict numerics at a fixed card count.
- Rank processes get their start-up inputs at once (60 km 8 cards 16.2 s to 2.1 s, 30 km 70 s to 6.7 s of start-up).
- Limited-area RRFS ranks read each boundary file once per process and read the next one ahead off the step path (boundary-hour step 11.2 -> 2.3 s on 2 cards, output unchanged).
- `--samehost-transport peer|staged` is honoured on the MPAS-physics and RRFS rank routes (it was replaced by `auto`); a peer request runs the ranks as threads, where device peer copies exist.
- RRFS-MPAS `hrrrv5` on the GPU is bitwise to the native fork build in every history and diagnostics word through a 6 h forecast (strict numerics): RRTMG now reads the ozone climatology's pressure levels (they were zero, so every level got surface ozone).
- `--native-physics-tables` reaches the RRFS framework's TEMPO lookup files, and the receipt records their sha256.
- RRFS hourly maximum reflectivity and accumulated hail reset after each diagnostics write on the GPU route.
- An RRFS run with a restart stream due no longer stops at that step.
- The RRFS door reads the deck's invariant file by default (land use and soil category at sea-ice cells).
- RUC's snow temperature in thin snow no longer depends on an undefined value.
- An `hrrrv5` run on a plain install no longer stops at the MYNN-EDMF slot: its CUDA image is built for the run's device on first use.
- RRFS TEMPO microphysics is about 12x faster: one warp per column with the substeps inside one kernel. An hrrrv5 step on x1.2562 (32 GB card of compute capability 12.0, fast numerics) goes from 0.263 s to 0.084 s, with identical output in both numerics modes. The kernel joins the prebuilt kernel-pack inventory, so release packs carry it instead of a new box compiling it on one core at the first step.
- RRFS MYNN-EDMF boundary layer is about 3x faster in fast numerics and 7x in strict numerics (its operations inline, its scratch arrays laid out per warp, and its strict image compiled with optimisation), and the RRFS scalar transport runs one thread per level. An hrrrv5 step on x1.2562 (32 GB card of compute capability 12.0) goes from 0.088 s to 0.070 s in fast numerics and from 0.337 s to 0.118 s in strict numerics, with identical output in both modes.
- RRFS `hrrrv5` boundary layer and RUC land surface hand data to their schemes through persistent device buffers and a few fused copy launches per call, instead of about 2,000 small copies and launches per step, and RUC no longer reads two words back from the GPU at every call. An hrrrv5 step on x1.2562 (32 GB card of compute capability 12.0, fast numerics) goes from 0.071 s to 0.059 s, with identical output in both numerics modes.
- RRFS `hrrrv5` radiation is about 8x cheaper: the longwave slot no longer builds per-column profile views that nothing reads, and the shortwave aerosol optics run one thread per column and level. On x1.40962 (32 GB card of compute capability 12.0, fast numerics) a radiation step goes from 1.60 s to 0.51 s and the mean step from 0.98 s to 0.46 s, with identical output in both numerics modes.
- The UGWP gravity-wave drag ports ship again, so RRFS hrrrv5's drag (`bl_ugwp_gwdo`) runs on the GPU with no opt-in. `--licence-opt-in ugwp-held` is retired: a run that still names it is told so and runs normally.
- The engine programs the package bundles are rebuilt from gpuwm 2.9.10: maps of a history that leaves the terrain unset reduce sea-level pressure from the run's initial terrain (an RRFS 3 km frame showed a tangle of isobars around an 868 hPa low), sea-level pressure is smoothed over high ground, a limited-area mesh's boundary rings are left blank, composite reflectivity includes parameterised convection, map frames are written lossless-compressed (a 3 km frame 1.23 GB -> 306 MB), history frames are written about 4x faster with the same bytes, and RRFS boundary files carry the 2.9.10 numbers.

## 0.4.9

Requires gpuwm>=2.9.7,<2.10.

Fixed:
- The s2s door wires its ocean on the MPAS-physics route: a prescribed surface series updates SST and sea ice, and the default prognostic ocean runs MPAS's mixed layer on the GPU.
- Storm rosters on the MPAS-physics route run SPPT and SKEB with local time stepping.
- Plain hex on MPAS physics no longer stops with non-finite columns after weeks: MYNN's lowest-layer pressure thickness can no longer be zero (correct mode). A checkpoint resumes under a changed timestep or a changed correction set.
- Automatic members per card prices MPAS-physics members on their own measured memory, so 30 km globes no longer run out of GPU memory.
- A mid-window start (delayed start) writes the whole initial_time stamp.
- The MPAS-physics pool decode runs on every core, and forecasts use the reader their wheel carries.
- Zoom globes rotate a stored template mesh instead of generating one, and fetch the start source beside the mesh and static.
- Hex init holds its thread pools to the container's CPU quota, and the main thread no longer spins a core waiting on the card.
- Storm-following moves keep one ocean-ice owner, and moved sea points take the role of their carried ice.
- MPAS-route runs keep far less host memory: device views use the framework's own storage.
- Thompson microphysics caps its column workspace at 1.5 GiB per call (`WOOF_HEX_THOMPSON_WORKSPACE_MIB`), so large ranks no longer run a 32 GB card out of memory at the first microphysics step. Output is unchanged.
- A bare local-time-stepping run on a refined mesh moves its default step onto the class clock, and two LTS blocks on one card no longer race on a spec upload.
- The observation scorer runs with no card visible, so card leases can be released when the forecast ends.
- MPAS-physics steps do their per-step host bookkeeping off the step thread: a storm-following local-time-stepping run goes from 43.1 to 29.5 s per model hour on one card. Output is unchanged.
- One-card local time stepping shares one work arena across its classes and runs the limiter one species per pass, so a 48/3 km storm-following run fits a 32 GB card.
- A global member that does not fit one card runs over several cards on the same host, and the next pipelined member's host memory is priced per rank.
- The MPAS-physics route applies `--acoustic-substeps`, `--time-integration-order` and `--monotonic`.
- A bare local-time-stepping run picks its step for the mesh's real coarsest class, so a 96 -> 3 km zoom globe steps 15 s instead of 12.5 s.
- The zoom globe's products pass keeps the column stores the live loop already wrote instead of rewriting them on one core.
- A stalled source download is retried on a new connection after 10 s instead of waiting 300 s.
- Local time stepping picks the fastest class plan for the mesh and runs the plain fixed step where that is faster; on a 96 -> 3 km zoom globe a bare LTS request now runs about 1.2x faster than the fixed step on MPAS physics.
- MPAS-physics local time stepping deposits and assembles its history frames off the class step threads, so the classes no longer wait 1-2 s at every frame.
- MPAS-physics start-up and history output no longer wait on one core: the pool decode, init reads, region preparation and frame encoding run in parallel (a 30 km member over 4 cards starts in 85 s instead of 112 s; output unchanged).
- Zoom-globe, global, regional and country runs give their card back to a card queue when the forecast ends and draw their products on the CPU.
- Local time stepping runs its rate classes on the faster dycore kernels (about 1.2x faster on a 3 km zoom globe).
- A storm-following move no longer stops the run when a member reused from disk is ready but unsafe for the storm, and a case with no safe radius is refused when it is loaded.
- Packaging links the pinned netCDF for every helper, and two exit-drop tests no longer race.
- Kernel packs (`kernel-packs-v0.4.9`) carry the corrected MYNN kernel, so a new box does not compile it on first use.

## 0.4.8

Requires gpuwm>=2.9.7,<2.10.

Fixed:
- A global ensemble retries a member stage that fails once, and a member that still fails is recorded as missing while the other members finish.
- MPAS-physics runs that update SST, sea ice, greenness and deep soil from a surface series keep that update on the GPU instead of asking for the native MPAS library.
- A test now guards the Grell-Freitas scratch fix from 0.4.6: no GF output may read a workspace word before writing it.

## 0.4.7

Requires gpuwm>=2.9.7,<2.10.

Fixed:
- Storm-following runs no longer refuse a move with "FP32 moving integral cannot meet its conservation tolerance".
- A cycle that is not posted yet is refused naming every address it tried (NOAA first) and when it posts; archives that lag a cycle are skipped for younger cycles.
- A start file without a 2 m analysis (IFS starts carry q2 as NaN and t2m as 0 K) takes its 2 m fields from the first physics call, so ensemble products no longer fail with "history q2 is not finite".
- A run's exit no longer waits on an idle kernel-compile worker that ignored the stop signal.

## 0.4.6

Requires gpuwm>=2.9.7,<2.10.

New:
- MPAS physics is the default on every door: a run that names no physics runs MPAS-A's own `convection_permitting` suite on the GPU (the suite follows MPAS-A practice by mesh, `data/profiles/physics-default.v1.json`). ArWen physics stays one flag away: `--physics-suite arwen_mpas_column` (`--physics-row arwen` on `global`).
- The cycle door takes an MPAS physics forecast as its coarse and parent stream.
- Kernel packs (`kernel-packs-v0.4.6`, CUDA 12.9, 13.0 and 13.4) carry the MPAS physics kernels, so a new box starts MPAS physics runs without compiling them.
- Storm- and setup-following runs start from a premade mesh rotated to the storm (`moving template` builds one), and the static builder maps geography to global meshes about twice as fast, with identical output.

Fixed:
- MPAS physics runs with local time stepping no longer fail at the first step on a new box (Noah kernel cache).
- `forecast --receipt` writes its receipt on the MPAS physics route.
- Storm-following and other MPAS physics runs no longer stop with a non-finite state after a few hours (Grell-Freitas shallow convection read an unset cloud-top value).
- Local time stepping on two or more cards gives the same results as one card, on both physics routes; MPAS physics runs it on several cards.

## 0.4.5

Requires gpuwm>=2.9.7,<2.10.

New:
- The MPAS physics route runs every hex shape: limited-area regions, storm-following regions and ensembles, local time stepping, Hex with Regional, add-nest, restart, IAU, stochastic physics, chemistry, member rosters and two or more cards, with no native library.
- The MPAS physics route is faster: the host is off the step path, and Thompson, MYNN, Grell-Freitas and radiation run their GPU fast paths. Strict numerics still matches native MPAS-A bit for bit over a whole 24 h convection-permitting forecast.
- Hex with Regional in three shapes: a nest placed at launch, a nest added mid-run, and a nest that spawns when a storm attribute you set crosses its threshold.
- Doors start from any posted forecast hour with `--lead-hours`, from GFS, GEFS, IFS 0.25 and 0.1 degree, IFS ENS, AIFS and AIFS ENS.
- Regions take drawn shapes (`--shape`, `--ellipse`), open-ended resolution, and can be kept as inits.
- Every run writes the any-point column store for every output hour, so soundings can be drawn anywhere after the run.
- Maps stream every hour on region doors and ensemble members too.
- GSL drag statistics are built for any hex mesh.
- The MPAS route writes reflectivity (REFC) from its diagnostics stream.
- Moving regions: `--lead-hours`, `--from-last-hour`, and following targets set at launch.

Fixed:
- 2-card runs: per-card modules, the compile check, the Noah stack limit, the Grell-Freitas halo and a local-time-stepping race.
- Kernel packs match the loaded NVRTC on new boxes, with a CUDA 13.0 row and all-cores compile.
- f000 carries the first physics call's surface diagnosis (10 m wind, fluxes, PBL height) on both routes.
- Local time stepping on a limited-area region imposes the interface flux.
- Storm-following runs keep their rendezvous at every check.
- Off-mesh sounding points are dropped with a note; limited-area runs default to cities on the mesh.
- A geography folder with a hidden file is accepted.
- `--skip score` queues no scorer, and the scorer never waits for frames valid in the future.
- Sonde scoring reads the year-to-date IGRA2 snapshot.
- GFS fetches fall back to the older AWS layout and the NCAR GDEX archive.
- A hydrometeor number neither carried nor diagnosed is never published.
- Region prepares build the parent's static from the region's halo instead of the whole globe.
- Storm-following segments resume on every core, and an MPAS-route segment moved over a geography with lakes no longer stops at its first land-surface call.
- MPAS-route exports carry terrain height and reflectivity, so keep-as-init, the column store and Hex with Regional work on that route.
- The WOOF-ArWen route runs on gpuwm 2.9.7.
- Moving runs on column suites (HRRR shape) and over sea ice move past their first move, and a new member's sea ice brings its own albedo, emissivity and ice fraction.

## 0.4.4

Requires gpuwm>=2.9.4,<2.10.

New:
- Global and variable-resolution forecasts draw their first maps the moment the forecast writes its first frame, instead of after the whole forecast.
- 1 km limited-area runs start faster: a regional target of a global parent reads only the parent cells around it, boundary frames are remapped concurrently, and a premade variable-resolution mesh and its static are fetched instead of rebuilt.
- First maps open on 2 m temperature, 10 m wind and CAPE, and on reflectivity from its first echo.

Fixed: every hex map carries a labelled latitude and longitude graticule.

Fixed: `woof hex global`, `mesh-plan`, `regional`, `country`, `moving` and `forecast` take `--model-label` and `--brand` and pass them to the point soundings and meteograms; with gpuwm 2.9.6 or later the brand is drawn in bold at the top right.

## 0.4.3

Requires gpuwm>=2.9.4,<2.10.

Fixed: global and subseasonal forecasts with sea ice no longer stop at their first step on gpuwm 2.9.4, and `woof hex s2s` runs of any length finish their energy products.

## 0.4.2

Requires gpuwm>=2.9.4,<2.10.

New:
- `woof hex regional`: one-command limited-area forecasts from HRRR around a point, with mesh, boundaries, products and a stage receipt.
- Limited-area runs over any named region through `woof hex country --region`.
- Variable-resolution global meshes from `woof hex mesh-plan --global-mesh --generate --run`.
- Storm-following regions authored from tracks, best tracks or IBTrACS with `woof hex moving case`, `run` and `products`.
- Storm-following ensembles with `woof hex moving-ensemble`, including SPPT and SKEB under local time stepping.
- Mixed-layer ocean and sea ice on the mesh columns, on by default in subseasonal runs.
- Aerosol transport (advection, boundary-layer mixing, deposition, settling) in global forecasts, and `woof hex chem-sources` to prepare RAVE and GBBEPx smoke, GEOS-FP composition, dust and sea-salt sources.
- Subseasonal products: weekly means, anomalies, climatology and terciles, member history export, MJO and BSISO indices, weekly scores against ERA5, and hub-height wind and solar energy tables.
- An 80-level high-top row, `global-120km-high-top`, for stratospheric runs.
- Keyless ERA5 initialization from the public ARCO store as `--source era5`; the CDS route is `era5-cds`. Lagged ERA5 analysis members for subseasonal ensembles.
- IVT, freezing height and the 300 hPa jet in the default global products; 850 and 925 hPa winds in regional products.

Fixed:
- Observation scoring fetches the on-demand engine bridges (rw_asos, rw_prepbufr) before scoring.
- Radiosonde cells at hours other than 00Z and 12Z are reported as not applicable.
- An interrupted mesh download resumes.
- Global ensembles pipeline member groups on each card, size groups by the card's memory, and name each member in its maps.
- Subseasonal runs accept any length of 7 days or more; `--members` takes a total count.
- `woof hex physics list` and `resolve` report the MPAS suite routes the forecast door uses; a suite named through `--forecast-arg` is the planned and recorded physics.
- Storm-following members read the selected suite's sea-ice threshold.
- `woof hex moving run --resume` redraws the products of a segment whose product step was interrupted.
- PyPI uploads run only for version-tag releases.

## 0.4.1

Requires gpuwm>=2.9.2,<2.10.

New:
- MPAS-A v8.4.2 dycore, GPU physics and LES closures, with four acoustic substeps and a native-free framework. ArWen physics remains the default.
- MPAS physics ports: WSM6, Thompson, Kain-Fritsch, Tiedtke, Grell-Freitas, revised MM5, MYNN, YSU, Noah, sea ice, RRTMG and CAM.
- Real-data and idealized initialization, vertical grids, orographic statics, aerosol climatology, SST and sea-ice updates, IAU, limited-area boundaries, streams, restart and diagnostics.
- Correct mode for MPAS and ArWen physics, with named corrections, switches and receipt records.
- Global and country workflows, source-table initialization, analysis bundles, mesh remapping, cycling and subseasonal ensembles.
- Forecast products, soundings, meteograms, NetCDF export and observation scorecards, including IGRA2 radiosondes for past cycles.
- Ensemble and preset preparation, member queues, shared static caches, a pinned preparation store and suite-aware soil and aerosol initialization.
- Storm-following regions with balanced conservative remapping, physics-state carry, restart and same-host multi-card execution.
- MPAS physics tables fetched from pinned data-only assets in `physics-resources-v0.4.1`.
- CUDA 12 and CUDA 13 installation extras, driver-aware diagnostics, bundled helpers and a manylinux_2_28 wheel.
- Asynchronous history output, cached input digests, parallel host preparation, fine-terrain sampling and diagnostic export.
- Kernel packs fetched on demand from `kernel-packs-v0.4.1`; `woof hex fetch-assets --from DIR` and `WOOF_HEX_ASSETS_FROM` support offline staging.

Fixed:
- MPAS shortwave shape specialization and YSU memory probes support gpuwm 2.9.3.
- Physics routing, vegetation, soil columns and variable-mesh convection follow the selected suite. MPAS physics without a namelist selects `mesoscale_reference`; default YSU timesteps respect engine limits and explicit selections.
- WSM6 precipitation checks accept valid step scalings; limited-area forecasts avoid the first-step buffer failure, and CUDA graph replay refreshes heating and tendencies.
- Same-host forecasts handle IAU, per-card kernels and memory admission; local time stepping supports even acoustic counts and exchanges multi-card interface fluxes.
- Moving remaps extend below-ground states hydrostatically and evaporate subsaturated cloud water; unsupported move hooks are refused by name.
- Static construction preserves grid precision and maps lake categories; vertical templates use the bundled CDF-5 copier.
- Installed country, products and preset commands resolve their helpers; TEMPO checks aerosols before fetching tables, and table generators use pinned logarithm arithmetic.
- Strict checks compare data and attributes without file identifiers, authenticate installed engine wheels by archive and RECORD hashes, and use bundled float32 geometry math across host glibc versions, built from the shipped sources in source checkouts; reference checks include staged changes, shell isolation, timestep and dycore anchors.
- Windows source installs work without bash or netCDF-C development files; kernel and physics asset fetches, initialization, subseasonal runs and cycling use portable file locks.
- RRFS-MPAS selections name the required site build when their native library is unavailable.
- Public exports exclude UCAR Noah-MP v5 and UGWP implementations, with licence gates, native stubs and dependency notices.
- The public release workflow builds the wheel: the renderer and surface-series helpers download by pinned hash beside the engine bridges. Packaging includes helper licences and METIS, checks sizes and excludes kernel packs. Fetches verify whole batches; doctor recognizes offline packs and reports MPAS physics-resource readiness. Release checks validate engine availability and public CI before preparing a cut.

## 0.3.3 (2026-09-29)

Requires gpuwm 2.8.0 (gpuwm>=2.8.0,<2.8.1), as 0.3.2 did.

New:
- Every NVIDIA architecture NVRTC can compile the kernels for is admitted
  by default, with no flag: compute capability 7.5 (Turing) and newer on
  the CUDA 13 toolkit. sm_86 and sm_89 hold anchors, sm_120 is the proven
  contract floor (anchored, with no pin: the contract was first measured
  there), and a card of any other architecture runs unanchored and its
  receipts say so.
- sm_89 holds an anchor (a 24 GB card of compute capability 8.9, 2026-09-24): the numerical contract
  measured against sm_120, 123 records identical, with two named
  deviations: the guard-cost timing control (timing only, 1.274725x
  against the borrowed 1.25x ceiling, bitwise identity held) and the
  v8.4.1 four-pass audit (inherited, not measured on the card: it refuses
  before any device work on every card at that tree, and the
  release-specific kernels were measured directly). Its own guard-cost
  ceiling is 1.55. Each anchor row pins its evidence by SHA-256
  (ArchAnchor.evidence_sha256).
- The preflight prints one line per card: anchored, with the evidence pin,
  or unanchored. Every receipt (door, driver, proof harness) records the
  compute capability and the same status.
- On an unanchored card the door measures the numeric route before the run
  in one tiny compile and launch (the FTZ route, the guarded subnormal
  fallback, the --fmad=false pin, IEEE ordinary arithmetic) and records it.
- `woof hex doctor` names the card, its compute capability and its anchor
  status. An unanchored card is never a gap; the one gap it reports is
  the forecast door's own refusal, a card NVRTC cannot compile for.

Fixed:
- An architecture holding no anchor was refused ("holds no
  per-architecture anchor"), a refusal that named no breakage.
  `woof hex forecast` now meets two architecture refusals, each naming
  one: a card NVRTC cannot compile for, and ordinary arithmetic that is not
  IEEE.
- The forecast driver and the x4 proof harness pinned sm_120
  (required_compute), which refused sm_121 and every newer part. Sixteen
  tools under tools/ did too and no longer do. The pin stays only on the
  two FTZ instruments and two tools whose bytes a recorded pin holds,
  where it refuses only parts newer than sm_120. Two-GPU runs are not a
  supported path in this release: the two-GPU forecast tool
  (run_cuda_v841_forecast_2gpu.py) is unchanged and still refuses a card
  below compute capability 12.0.
- `woof hex render` refused every frame with "rw_wrfbatch produced no
  catalog rows" on gpuwm 2.8.0, whose renderer prints six fields per
  catalog row. The door reads five or more.
- The hex tests find the package by its import name, so they hold in any
  layout the package is installed or folded into.
- Every forecast's start frame (F000) published q2 as 0 and psfc as
  100000 Pa in every cell, the physics seam's values before its first call,
  so the hour-0 2 m dewpoint map was drawn from zero humidity while every
  later hour was right. The start frame now takes q2 from the start file
  when the start file carries it, and otherwise from the lowest model level
  bounded to saturation at the 2 m temperature (a specific-humidity start
  such as HRRR's leaves the start file's q2 at zero); psfc is the model's
  own surface pressure. Later frames and the model state are unchanged.

## 0.3.2 (2026-09-29)

New:
- woof hex forecast --preset NAME selects a row of woof.hex.forecast_preset,
  and the door turns the row into the surface/PBL cadence it already admits
  (an explicit --pbl-cadence still wins; the receipt says which decided).
  reference, the default, is the proven configuration. fast holds the
  surface layer, Noah-MP and YSU for up to 30 s between calls (six steps at
  dt 5 s, the weld where dt is 20 s or longer). Graded against MRMS
  reflectivity, Stage-IV hourly precipitation and ASOS on four 3 h
  HRRR-driven forecasts of a 937.5 m point cull, fast took about 6 per cent
  less time per step and forecast 10 m wind worse on all four cases and 2 m
  dewpoint and temperature worse on three, so reference stays the default.
  A row declaring a radiation, land-surface, surface-layer or PBL scheme the
  engine's column seam does not take as an argument is refused by name.

Changed:
- The physics seam re-pins to gpuwm 2.8.0: gpuwm>=2.8.0,<2.8.1. Eight of
  the sixteen pinned engine files moved between the published 2.7.4 and
  2.8.0 wheels (woof/config.py, woof/core/gf.py, woof/core/kernels/gf.cu,
  woof/core/kernels/__init__.py, woof/core/microphysics.py,
  woof/core/physics.py, woof/core/rrtmg_legacy.py, woof/io/restart.py);
  the column batch, the seam document and the Noah-MP files did not, and
  the composed glacier unit is unchanged. Measured through the seam on a
  32 GB card of compute capability 12.0: the seam A/B is 500 of 500 arrays byte-identical on both
  profiles and both arms under the published 2.7.4 and 2.8.0, and a
  10-minute forecast on a 12,795-cell 937.5 m point cull wrote both history
  frames byte-identical under the two engines; the cull's contract deck is
  8 of 8 decks bitwise and 22 of 22 kernels at the unchanged kernel-set
  digest. Nothing is declared for the move.
  verification/engine-verdicts/repin-280-20260929.json is the table of
  record; premeasure-280-20260929.json shows 2.7.5, 2.7.6, 2.7.7 and 2.8.0
  all failing the 2.7.4 manifest, so 0.3.1 installs kept resolving 2.7.4.
- The physics seam's per-step rollback export is taken only under
  --stop-on-refusal, the one option that reads it. It copied every persisted
  seam array to the host before every step (447 MB and 192 copies a step on
  a 43,884-cell mesh, about 24 ms of host time). Measured on that
  mesh, one session on a 32 GB card of compute capability 12.0: 0.2678 to 0.2367 s a step, 3.21 to 2.84
  minutes per simulated hour. Every history
  frame is byte-identical. Without --stop-on-refusal a refused step ends the
  run as before, and the receipt records the seam as retired rather than
  restored (physics_rollback in the driver receipt).

Fixed:
- woof hex doctor reports a staged bridge that is present and not
  executable as missing, with chmod +x as its remedy. It reported the file
  found while the door refused it (measured on a pip install of 0.3.1,
  whose engine wheel's bridges arrived mode 664).
- The forecast receipt's arwen_commit and glacier digest name the engine
  the seam bytes matched, with its version beside them. They restated the
  x4 proof's constants, which name an older engine than the one that ran.
- Receipts from the forecast, init and pair doors, the contract deck and
  four measurement tools name the machine by a salted digest
  (woof.hex.host_identity, a per-user salt in ~/.woof/hex-host-salt)
  instead of its network name.
- The point door's printed forecast command no longer adds
  --gpuwm-checkout at a fixed engine version or the unused --repo, and two
  ingest refusals stop naming an engine version.
- Evidence citations in row notes and comments name the evidence folder
  instead of a machine label.
- Two tool pins that the text cleanup edited without re-deriving are
  re-derived: SOURCE_DRIFT_SINCE_CAMPAIGN.current in
  tests/test_regional_forecast_anchor.py and EXPECTED_RUNNER_SHA256 in
  tools/run_cuda_x1_163842_stabilized_products.py.
  tools/repin_source_tables.py reported both as drift and now reports none.
- woof hex forecast runs from an install. The three modules the door
  drives (the forecast driver, the proof harness it reaches the model
  through, and the mesh registry) and the limited-area contract deck ship
  in the package as woof.hex.drivers; through 0.3.1 they lived in the
  repository's tools/, which the wheel does not carry, and the door refused
  every install. tools/ keeps a same-named entry for each that hands back
  the packaged module. --repo is accepted, reported and not used.
- The physics seam defaults to the installed woof. --gpuwm-checkout is
  optional: with none given the run verifies the installed engine's sixteen
  pinned files and records it by version, the SHA-256 of pip's RECORD and
  direct_url; a git clone passed as --gpuwm-checkout is still recorded by
  HEAD, tree and dirty paths, and any other directory is refused by name.
  doctor and the pip remedy stop sending users to clone woof. Measured
  2026-09-26 from a wheel built from this tree and installed with pip into
  a clean venv, standing outside any checkout: the contract deck on a
  937.5 m point cull passed (8 of 8 decks bitwise, 22 of 22 kernels) in
  126 s, and a 10-minute forecast on it ran 120 steps of 5 s in 50.0 s of
  integration (73 s door wall, shared 32 GB card of compute capability 12.0), receipt kind "installed".
- The cycle door no longer requires --gpuwm-checkout, runs the contract deck
  from the package, and its subprocesses import the hexcore the parent runs.
- Further physics-backend rows arrive through the woof.hex.rows entry-point
  group (a module that registers on import, or a callable returning rows);
  the row table names no provider module, a provider still cannot rebind the
  default row, and a declared provider that fails to load is named in the
  refusal for the row it would have carried.
- The published admitted-engine table is empty: a row names a build that is
  not on PyPI and belongs in that build's own tree. The mechanism and its
  tests are unchanged (the tests use a synthetic row).
- tools/point_source_placement.py places a tracer release line upwind of a
  target the user names, in the control leg's own wind (`place --target
  LAT LON --alt-m Z`), and writes the release table as before; the
  cloud-water targeting census is gone from the public tool. The pair
  gallery and its tests say control and treatment legs and tracer fields.
- --convection's help states the default and its reason: the cumulus
  scheme is off where the mesh's finest spacing is below 3 km, because
  Grell-Freitas is called every step and a fine mesh's short step calls it
  up to 24 times as often as the proven 120 s, which measured as a
  different solution.
- NOTICE credits the MPAS-Tools grid_rotate.f90 longitude formula that
  woof.hex.mesh reproduces, the MPAS-Atmosphere v8.2.3 loop bodies the
  Fortran oracles transcribe, and the WRF lineage of the gravity-wave-drag
  operator.
- Documentation and messages: private task numbers are replaced by the
  named breakage or instrument they cite, private evidence-folder paths,
  machine names and branch names are gone from the docs (the measured
  results stay), and the README headline and the repository README's
  engine range are current.
- Not changed, with the reason: four task-number citations remain in
  woof/hex/partition_device_scheduler_v841.py and a receipt path in
  woof/hex/dt_admission.py, whose bytes the frozen execution set pins by
  SHA-256, so moving them needs the pins re-derived and re-proven on a
  card. The architecture
  anchor record in woof.hex.cuda_backend.arch_admission keeps its receipt
  path because that path is the record's identity, printed on the
  ARCHITECTURE line and asserted by its tests.

## 0.3.1 (2026-09-15)

New:
- The physics seam re-pins to gpuwm 2.7.4. The sixteen-file manifest
  carries the published 2.7.4 wheel's bytes (tag ed957997, whose tree
  agrees with all three platform wheels on every pinned path) and the
  derived range is gpuwm>=2.7.4,<2.7.5. Two of the sixteen paths moved
  between the published 2.7.3 and 2.7.4 wheels, measured wheel against
  wheel (verification/engine-verdicts/repin-274-20260915.json): the config
  loader gained one settings-map reader of the radiation rule that the
  port never calls, and the microphysics driver passes two keyword
  arguments on the classic Thompson path, a scheme the port's WSM6 backend
  never runs; the other fourteen, the composed Noah-MP glacier unit
  included, are byte-identical. Measured the other way first, against the
  manifest 0.3.0 carried (premeasure-274-20260915.json), 2.7.4 fails by
  those two paths, which is the <2.7.4 ceiling holding installs on 2.7.3
  for the two days between the 2.7.4 publish and this re-pin. Under the
  re-pinned manifest 2.7.3 fails by the same two and every earlier engine
  by exactly the count it failed the 2.7.3 manifest by. What moved through
  the seam is measured and recorded in docs/declared-divergences.md: the
  seam-level A/B under both engines on both fixed-column profiles and the
  one-hour point-cull forecast under 2.7.4 against the 2.7.3 frames of
  record.
- The admitted private row is re-taken on the 2.7.4 base
  from its three platform wheels and its source tree (which agree with
  each other and with the tree's HEAD): the same five of sixteen paths
  differ from the public bytes as before and the composed glacier unit is
  the pin's. The row on the 2.7.3 base is dropped with the range, because
  pip no longer resolves 2.7.3+x.1 inside gpuwm>=2.7.4,<2.7.5 and a row
  whose base the specifier refuses admits nothing; tests/test_engine_pin.py
  refuses such a row by name. The forecast driver's checkout guard is
  unchanged and follows the admitted row as before.
- The surface/PBL cadence is a selectable knob. woof hex forecast
  --pbl-cadence SECONDS calls the surface layer, the land-surface model and
  the PBL once every SECONDS/dt steps and holds the tendency between calls
  (the engine's own positive-bldt path); radiation keeps its own 600 s
  cadence. The default stays the weld (bldt = dt, the native x4 reference's
  semantics) because a held cadence changes the forecast; the run receipt
  records the decision (calls per hour, held steps, source) and the driver
  receipt carries the seam's own due/held count against the declared
  cadence (physics.cadence). Measured on the point mesh in
  docs/hex-point-hrrr.md: 30, 60 and 120 s each buy the same five per cent
  per step and each moves the one-hour forecast well past the 2.6.5 to
  2.7.3 seam movement, so none qualified as the default; the tree at auto
  is byte-identical to the tree before this change.
- A held cadence at an anchored timestep and cumulus selection is admitted
  through a row derived from the welded anchor (woof.hex.dt_admission.
  derived_held_cadence_anchor): the dycore half is the welded row's own,
  the host half is re-minted for the held cadence, the physics band is
  stamped NOT MEASURED, and the receipt names the welded row it derives
  from. A registered held row still wins the exact lookup; a held cadence
  at an unanchored timestep is refused as the welded run would be.
- woof.hex.cuda_solve_region_v841: four device kernels that check the solve
  region of a limited-area array and read back once. The per-step health
  gate takes the envelope of every field (min, max, a NaN verdict, the
  first-index argmax of |w|) from one launch pair and one read instead of
  31 strided CuPy reductions each drained to the host; the regional
  density and recovered-state validations set the step's flag on the
  device instead of materialising full-size temporaries and draining per
  array; the garbage discipline restores every padded argument of a
  launch in one launch instead of one cupy fill per column. The kernels
  compare, select and store what they are handed and do no arithmetic on
  the values, so the hex self-reproducibility is unchanged by construction;
  the measuring and audited forms of the discipline keep the per-column
  fills.
- launch_checked in woof.hex.cuda_backend: one launch, the error state
  checked, no event and no synchronize. recover_state uses it by default
  (timing_repeats=0); the timed path stays for the benchmark.
- tools/lts_forced_classing.py and --local-timestep-classing FILE on the
  forecast door and the driver tool: an A/B instrument that places a rate
  class where the spacing would not, recorded in receipts as
  rate_source: explicit.

Fixed:
- --pbl-cadence that is not a whole number of steps is refused by name at
  the door (both numbers, the multiples of dt on either side, and auto),
  on the run route and in --preflight, instead of tracing back after the
  mesh is bound.
- A forecast step no longer measures the CUDA admission fifty-nine times.
  require_cuda memoises a granted admission per argument set (a refusal is
  never memoised, and a stubbed cupy never inherits a real card's answer);
  the dycore's translation units re-entered it on every launch group at
  1.05 ms a call on the CUDA 13.3 driver.
- Every recovery kernel is launched once. The driver's two recover_state
  calls went through the timed launch path with timing_repeats=1, which
  launched each kernel twice with two event synchronizes and a stream
  synchronize: 36 host stalls and 10.7 ms of repeated device work a step.
- Measured on the 43,884-cell 937.5 m point cull (55 levels, dt 5 s, HRRR
  15Z, one hour = 720 steps) on a 32 GB card of compute capability 12.0, both arms in one session on
  the same card: the composite step 0.3143 s before, 0.2957 s after
  (1.06x; integration 228.7 s to 215.3 s), the health gate 56.2 s to
  0.2 s an hour, the loop as a user waits for it 0.3973 to 0.3011 s per
  step (1.32x; door 328 s to 259 s), both history frames
  sha256-identical between the arms and across two hostpath runs; the
  contract deck on the cull's own rings passed at the new kernel-set digest
  (8 of 8 decks bitwise, 22 of 22 kernels, dual-run identical). Evidence:
  the hostpath folder of the evidence gallery, 2026-09-13.
- The regional kernel-set digest moved on three host sources
  (cuda_backend/runtime.py, cuda_driver.py, cuda_regional_forecast_v841.py)
  and no CUDA source string; the constant is re-derived, the one class row
  that carried a literal follows the constant, and the note at the constant
  records what moved and that the point class was re-minted at it.
- The campaign's changes measured together: the tree with the cadence, hostpath
  and local-time-stepping changes merged runs the 3 h point-cull forecast (2,160 steps, HRRR
  15Z, 32 GB card of compute capability 12.0, both arms in one session) at 0.2978 s per step against the
  untouched 0.3.0 tree's 0.3193 (1.07x; the loop as a user waits for it
  679.6 s against 864.7 s, 1.27x; door 728 s against 907 s), with all four
  history frames byte-identical, the contract deck at the merged kernel set
  8 of 8 decks bitwise and dual-run identical, and the peak card memory
  unchanged at 9,485 MiB. The merged tree's kernel-set digest is the
  hostpath re-mint's. docs/hex-point-hrrr.md, the integrated section.
- Every level-independent dycore kernel launches one thread per
  (tracer, level, owner) element. Eight translation units
  (cuda_regional_v841, cuda_dynamics_v841, cuda_driver, cuda_acoustic,
  cuda_horizontal, cuda_horizontal_v841, cuda_transport,
  cuda_backend/recovery) walk a flat element index in a grid-stride loop
  instead of one thread per owner looping over the levels, and the
  forecast launches them per element; each element runs the former loop
  body for its level with the same operands in the same order, the
  vertically implicit column solve keeps its per-column form, and the
  momentum kernel gathers a once-per-run reference wind instead of
  evaluating cosf/sinf per neighbour per stage. The local-timestep unit
  gathers the two regional acoustic kernels it derives in their element
  form. Measured on the 43,884-cell point cull (32 GB card of compute capability 12.0): the change's own
  one-hour pair in one session 0.3146 to 0.2836 s per step (1.11x) with
  both frames byte-identical; the landed tree's 3 h arm (2,160 steps)
  0.2617 s per step after the first against the integrated tree's 0.2978
  (1.14x) and the untouched tree's 0.3193 (1.22x), the loop as a user waits
  for it 572 s against 680 s and 865 s, all four history frames equal to
  the digests both earlier arms recorded, peak card memory 8,914 MiB; the
  contract deck on the cull's own rings at the merged kernel set 8 of 8
  decks bitwise, 22 of 22 kernels, dual-run identical; a per-kernel
  capture-and-replay of all 49 re-mapped kernels launched by the run
  bitwise against the previous translation units. The boundary-zone
  kernels gain 5x to 17x per launch, the level-heavy cell kernels 1.3x to
  2.6x; a dozen small kernels are slower per launch in element form
  (named with their numbers in docs/hex-point-hrrr.md, the kernels
  section) and stay as follow-ups because they are bitwise and the
  composite step is what moved.
- tools/kernel_element_ab.py: a per-kernel capture-and-replay instrument
  that runs the forecast door in-process, captures the first launch of
  every re-mapped kernel after the warm-up steps with a device copy of
  every argument before and after, and replays this tree's kernel and the
  untouched tree's translation unit from the same inputs on the same card,
  byte for byte and event-timed. Its first run reported five kernels as
  differing whose arithmetic was byte-identical: four in the 55 values of
  an input's garbage column, rewritten by the post-launch scrub with the
  step's unit pool released, and one whose untouched form was launched at
  one owner because its last device argument is the (1,) invalid flag.
  The recorder now asks the garbage discipline which arguments are bound
  at the launch (bound_to_unit_pool) and re-binds them for every replayed
  launch, the owner-count rule names the edge count, every difference is
  also classified by garbage column, and tests/test_kernel_element_ab.py
  parses every target's signature so a flag or index array can never be
  the owner axis. tools/nvrtc_compile_check.py resolves every kernel of
  the eight units before card time is spent.
- The regional kernel-set digest moved again, this time on the CUDA source
  strings themselves (six of the fourteen sources), and once more on the
  landing that carries the host-path move and the re-map together; the
  constant is re-derived at the landed tree, the note at the constant
  records each move and that the four non-point classes carry the constant
  without a re-mint of their own, and the point class row records the
  re-mint the landing measured.
- The NVRTC reciprocal-rewrite census names woof.hex.cuda_solve_region_v841,
  which the census's own control (every CUDA-bearing module under src must
  be a listed translation unit) found unregistered on the GPU tier's first
  pass over the merged tree.
- The four point-door test files are named once on the CPU tier list; two
  changes had each added them and the tier census refuses a file named twice.
- tests/test_hrrr_intermediate.py, test_mesh_point.py, test_mesh_rows.py and
  test_regional_class_band.py are named by the CPU tier list; they arrived
  with the point door on no list, which tests/test_tier_membership.py
  refused.
- --local-timestep runs on a limited-area cull. The classing admits a
  ring-7 edge's missing cell, the attachment counts the regional memory
  model's padded cell and edge, the regional acoustic sub-step is rebound
  per rate class (its three kernels derived from the regional translation
  unit by the same asserted gather), every driven boundary cell is held at
  rate 1 and a class interface touching the driven zone is refused by
  name. On the culls the doors make this leaves one class and the run is
  byte-identical to the default; measured on the 32 GB card of compute capability 12.0, with an
  interface forced into the interior it is 1.07x slower, so the option
  stays off by default on every mesh class. docs/local-timestep-lam.md.
- An explicit local-timestep classing's receipt reports the instrument's
  request as cells_requested instead of cells_qualified_by_spacing.

## 0.3.0 (2026-09-13)

New:
- A fine hex core at any point, from HRRR. woof hex mesh-plan --point
  LAT,LON writes the registered 937.5 m ladder spec centred on the point,
  prices parent and cull for a named card, and with --generate builds,
  admits, registers (a runtime row file beside the mesh, woof.hex.mesh_rows,
  read by tools/mpas_mesh_binding.py through $WOOF_HEX_MESH_ROWS) and
  culls it, minting the parent's vertical and culling that too. woof hex
  intermediate --source hrrr writes regular lat-lon WPS intermediates from
  the projected HRRR product through the engine's own decoder, operator and
  soil layering; woof hex lbc drives rw_mpas_lbc over the hourly
  intermediates. rw_mpas_static joins the engine ladder. The two
  sub-kilometre regional classes admit a same-ladder finest-edge band of
  five per cent. docs/hex-point-hrrr.md.
- The engine-verdict instrument ships in the tree. tools/measure_engine_verdicts.py
  downloads every wheel of every published woof from 2.5.0 up, hashes the
  sixteen pinned seam files inside each, reads the build road off the
  engine's tags, and writes the JSON that woof.hex.engine_pin's table is
  spliced from (verification/engine-verdicts/). The table gate in
  tests/test_engine_pin.py now runs on the published tree and in the sdist
  instead of skipping there, and a re-pin is one command
  (--pin-to VERSION --write-manifest --splice) rather than hand-typed
  digests.
- A seam-level engine A/B. tools/measure_engine_seam_ab.py drives the
  engine's column-batch seam on fixed columns under two engines and
  reports, field by field, what moved and by how much, with a no-cumulus
  control arm and a capped-profile control. It is how this release states
  its physics movement below, and how a re-pin taken without the x4 assets
  and a 32 GiB card can still say what changed.
- A private engine with a measured row is admitted. An engine that is not
  on PyPI, carrying a PEP 440 local version label on the pinned base,
  already satisfies the declared range (2.7.3+x.1 sits inside
  gpuwm>=2.7.3,<2.7.4); what decides whether this port runs on it is now
  the same thing that decides for a published engine, its sixteen seam
  bytes. tools/measure_engine_verdicts.py --admit hashes those files
  inside the engine's own wheels and source tree (which must agree with
  each other and with the git tree's HEAD), computes the composed glacier
  digest by the engine's own hand, and writes the row to
  verification/engine-verdicts/admitted-engines.json, spliced into
  woof.hex.engine_pin.ADMITTED_ENGINES and gated by tests/test_engine_pin.py
  like the published table. The seam check, the forecast door, doctor and
  the adapter's checkout guard accept a tree whose bytes are exactly that
  row's under that version string, and every receipt and restart identity
  then names the row's build commit and digests instead of the public
  pin's; the same bytes under another version string, that version string
  over other bytes, and any engine with no row are refused by name as
  before. One private row shipped on the 2.7.3 base: five of the sixteen paths differ
  from the published 2.7.3 bytes (the config loader, the kernel loader,
  the microphysics driver, the phase-one driver and the restart identity
  table) and the composed glacier unit does not. On the public 2.7.3
  engine nothing this release writes changes.

Fixed:
- The forecast driver's checkout guard follows an admitted engine's row.
  verify_arwen_checkout_git in tools/run_cuda_v841_full_physics_x4.py read
  the public pin's sixteen digests unconditionally, so on the admitted
  private engine the frozen row's --preflight refused with
  "woof/core/physics.py does not match the proven manifest" while the
  adapter, the forecast door and doctor admitted the same tree (measured
  2026-09-13). The guard now asks engine_pin.inspect_seam which row the
  tree's bytes are and gates on that row's digests; a tree matching no
  row is still measured against the public pin and refused naming the
  pin's digest, as before. Three tests in tests/test_proof_guard_pins.py.
- woof hex init stamps the run declarations the engine's capsule copy
  left absent (config_start_time, the first-guess level counts, the
  moisture, sea-ice, extrapolation and land-use switches) onto the init on
  the compatibility-capsule route, and records in the receipt which were
  stamped and which the capsule already carried. A capsule minted at mesh
  time, which is what mesh-plan --point culls, carries no clock, and the
  forecast driver refused the first 937.5 m point cull with "init carries
  no config_start_time" after the contract deck had spent seven minutes on
  the card. Attributes a native capsule carries are left byte for byte.
- rw_mpas_lbc resolves through the engine ladder. The boundary producer was
  read from $RW_MPAS_LBC and PATH alone, so a box where woof fetch-bridges
  had staged it beside rw_mpas_init refused the lbc leg of the very chain
  whose init leg had just resolved from that directory. woof.hex.engines
  carries an LBC row ($WOOF_HEX_RW_MPAS_LBC, $RW_MPAS_LBC kept as the
  legacy spelling, $WOOF_RW_MPAS_LBC, the bridge directories, PATH), the
  cycle chain and woof hex lbc resolve through it, and doctor reports it.
- Requires gpuwm 2.7.3 and refuses every earlier engine, 2.6.4 and 2.6.5
  included. Eleven of the sixteen pinned seam files moved between the
  published 2.6.5 wheel 0.2.3 pinned and the published 2.7.3 wheel: the
  Grell-Freitas adapter and its kernel, the phase-one physics driver, the
  microphysics driver, legacy RRTMG, the Noah-MP compile site and glacier
  unit with the kernel loader and the Noah-MP libm unit, the config loader
  and the restart identity table; the column batch, the contract document,
  the Noah-MP runtime and glacier sources did not move, and the seam's
  constructor takes the same keywords, so no adapter change was needed.
  2.7.0, 2.7.1 and 2.7.2 carry the same sixteen bytes as each other and
  fail the re-pinned manifest by eight. Measured the other way first, every
  2.7 engine failed the 0.2.3 manifest, so the previous ceiling kept
  installs on 2.6.5 for the ten days the 2.7 line was out. The composed
  glacier unit's digest and the adapter contract digest moved with the
  engine's compile-site change and are re-derived by the instrument, not
  typed.
- Measured physics movement at this pin, seam against seam on one card
  (eight columns, forty levels, twenty 120 s steps): Grell-Freitas, whose
  kernel now uses the engine's own correctly rounded gamma and includes the
  kbcon layer in the cloud-work integral, moves the convective rain bucket
  by up to 5.1e-4 mm in forty minutes (0.21 per cent of the largest
  bucket), the phase-one theta rate by up to 2.9e-5 K/s and theta by up to
  9.4e-3 K after forty minutes on columns where it fires, and nothing where
  it does not. The YSU boundary-layer kernel, a file the manifest does not
  pin, keeps a column whose first-guess boundary-layer top sits below the
  second model level in the local-K regime for the whole step, and moves
  the lowest three levels of five of eight capped columns by up to
  1.9e-4 m/s² in the u rate and 0.139 K in theta after forty minutes;
  swapping that one file alone reproduces 2.7.3 byte for byte. The x4 F001
  byte chain that spans 2.5.8 to 2.6.5 is not re-run at this pin and is not
  expected to survive it. Details and receipts in
  docs/declared-divergences.md and verification/engine-verdicts/.
- tools/repin_source_tables.py runs on a tree that holds evidence/ out: the
  gated-files table is reported as not carried instead of raising, and the
  stale runner pin it then found on the x1.163842 stabilized-products tool
  is re-derived.

## 0.2.3 (2026-09-02)

New:
- Aerosol-aware Thompson microphysics (mp_physics = 28) routes through the
  physics seam and the production forecast door. The eleven-species row (the
  six WSM6 masses, the ni/nr/nc number moments and the nwfa/nifa aerosol
  number tracers) is carried in the engine's own array order, nc prognostic,
  and the door builds the seam with microphysics_scheme="thompson_aero" and
  passes every species by name. The mp=28 refusal 0.2.2 declared, because the
  pinned engine carried rows for wsm6 and p3 only, retired when the engine
  published its thompson_aero row: the two-rows gate failed, the row took an
  engine_scheme, and no other change in the door was needed.
- Registry rows for a generated uniform 60 km global mesh and for the 937.5 m
  and 800 m limited-area culls of one 125 km cap, each with its minted class
  and contract deck, so a sub-kilometre limited-area run reaches the forecast
  door the same way every other registered row does. The 3.75 km cull class
  carries the same contract.

Fixed:
- Requires gpuwm 2.6.4 or 2.6.5. Eight of the sixteen pinned seam files
  moved between the published 2.6.1 wheel 0.2.2 pinned and the published
  2.6.4: three at the 2.6.3 cut (the column batch's mp=28 row, a
  config-relative file key in the config loader, the contract document) and
  six at the 2.6.4 cut (the phase-one physics driver's cumulus adapter
  contract, the Grell-Freitas adapter's release method and its kernel
  source, the kernel loader, the config loader's cumulus table, the restart
  identity table), config.py moving at both; each re-measured against the
  published wheel. 2.6.5 carries all sixteen byte for byte and is admitted
  by the same measurement. 2.6.3 fails the re-pinned manifest by those six,
  and 2.6.2, whose publish job died, fails on bytes as well as on PyPI. The
  x4 frozen-source proof re-run at the 2.6.4 pin hashes all four snapshots
  byte-identical to the 2.6.1 proof (one mesh, one case, one hour).
- The render door passes its --init file to the converter, so pressure-level
  products render; without it every pressure-level product refused as
  missing fields on every history the door had rendered.
- The device-memory floor counts the bytes this process already holds in its
  CuPy pool, so a run the door admitted is no longer refused on the
  remainder at its first step.
- A driver failure keeps its chained cause and writes the full traceback
  beside the run instead of a bare abort summary.
- The repository page states the engine range the package enforces and no
  longer links to a file the public repository does not carry.

## 0.2.2 (2026-09-01)

New:
- P3 microphysics (mp_physics = 50) routes through the physics seam: the
  rime pair (qir/qirim, qib/birim) is carried, `mp_p3` is hexcore
  vocabulary, and the scalar ladder requires WRF's eight P3 species. The
  seam A/B proves the hex plumbing byte-identical to the engine's own call.
  The production forecast door still speaks WSM6 only; generalizing the
  v841 chain to eight species is its own campaign.

Fixed:
- Requires gpuwm 2.6.1. Three of the sixteen pinned seam files moved at
  that cut, each re-measured against the published wheel; the x4
  frozen-source proof re-run at the new pins hashes all four snapshots
  byte-identical to the 2.6.0 proof (one mesh, one case, one hour).
- A staged engine bridge older than the pinned engine release refuses by
  name instead of skipping its gates; the remedy is the fetch-bridges door.
- The sub-kilometre registry row `v0.9.120.110533` re-pins to the bytes the
  published 2.6.1 toolchain makes, and its delivery proof is re-taken from
  published artifacts only: mesh, static, GFS init, a 6 h forecast at
  dt 5 s on a 16 GB card, and 637 rendered frames, all through the shipped
  doors.
- A published comment the release tooling had mangled reads correctly again,
  and the tooling no longer doubles an article in front of a substituted
  label.

## 0.2.1 (2026-08-31)

New:
- The physics seam's scalar-requirement ladder fails closed over its own
  domain: a woof microphysics selector with no requirement row is refused
  by name instead of being accepted while declaring water vapour alone.
  mp=50 (P3) carries its own refusal reason: its rime pair (qir/qib) is
  state no six-species scheme can source, and this seam does not yet
  transport it.

Fixed:
- The transition-band gate refuses a gradient nobody measured. The engine's
  steepest-gradient meter used to sample a sphere-uniform lattice (~101 km
  point spacing) and stepped over any refinement transition narrower than
  that, so a spec truly at 65.2 %/cell read 8.3 and was admitted at 7.3x
  the ceiling; the repaired engine probes where the regions are and stamps
  its probe coverage, this gate refuses a receipt whose coverage word is
  missing or not complete, and the widening helper's non-monotonicity note
  died with the sampling defect that caused it.
- The swath probe stops reporting a coverage-refused spec as having cleared
  the gradient gate; its verdict now fails closed over the refusal classes
  and its coverage fragments are pinned against the Rust that prints them.
- Requires gpuwm 2.6.0: the engine release carrying the repaired
  steepest-gradient meter, P3 microphysics (mp_physics = 50) and the ten
  P3 reachability fixes.

## 0.2.0

New:
- **A limited-area forecast runs the full physics stack.** `woof hex
  forecast --lbc-dir` integrates a culled regional mesh behind boundary
  files built from its own coarse parent, with WSM6, Grell-Freitas, YSU,
  YSU-GWDO, revised-MO, NoahMP, cloud fraction and RRTMG all attached.
  Measured on a 10 GiB card of compute capability 8.6: six hours, 1,080/1,080 steps, 13 history
  frames on 11,020 cells, peak 6,224 MiB, median 0.271 s/step, 343 rendered
  products. Against a global full-physics run over the same ground at t+6 h:
  theta 1.117 K RMS (r = 0.999973), precipitation r = 0.95, reflectivity
  r = 0.82, vertical velocity r = 0.621. Before this, the regional path was a
  dry dycore carrying one passive moisture variable and published no
  renderable weather field at all.
- **`woof hex cull`** cuts a limited-area grid, static and initial condition
  out of a global case in about a second, where a native regional init took
  775 s on the 121,182-cell parent `v4.75.121182`, measured 2026-08-26 with
  `woof hex init` and NOT against native. Culling that init is the
  supported route into the
  regional lane.
- **`woof hex swath`** decides where the fine grid goes, from a coarse
  forecast's own fields: detection on sea-level-reduced pressure, a
  declarative threat grammar, ranking that is commensurable across phenomena
  carrying different units, and hysteresis so a placement does not chase
  noise. Four independently placed grids over four different kinds of weather
  each completed 1,080/1,080 full-physics steps on one card.
- **`woof hex cycle`** follows weather across cycles: plan, cull, force,
  forecast, render. Two cycles of one real case ran end to end in 1,058 s at
  peak 7,744 MiB, cycle 2 re-detecting six hours on and continuing all four
  slots: three reusing their mesh, one regenerating. Starting a corridor
  from transplanted parent state rather than from the beginning transplants
  in 0.83 s and saves **273.8 s, 43 %**, against a real baseline arm.
  `docs/cycle-door.md`.
- **The regional anchor is keyed to a configuration class, not to a cull's
  own boundary-mask digest.** A re-placed swath was a new digest and therefore
  a new anchor, at 5.5 to 8.7 minutes of card against 4 to 6 minutes for the
  forecast it admitted: roughly three forecasts of permission per forecast
  run, which is what made cycling unaffordable. Five concentric culls of one
  parent were minted independently and returned the same verdict at the same
  Courant margin, so not one input the mint reads distinguished them. The
  class is earned once (two 1,080-step runs, 13/13 masked digests identical);
  the contract deck stays per-geometry because it runs on the cull's own zone
  geometry. Residual per-geometry cost 147.3 / 136.2 s of deck against the
  288-382 s of mint it retired, and anchors now admit by presented content
  rather than by a row in source.

Changed:
- **BREAKING: the import namespace is `woof.hex`.** It was `mpas_port` through
  0.1.1. `import mpas_port` no longer resolves and there is deliberately no
  alias shim. Every module path underneath is unchanged, so the migration is
  one token: `from mpas_port.X import Y` becomes `from hexcore.X import Y`.
  The distribution name (`woof hex`), the console script (`woof hex ...`)
  and every command surface are untouched. The old name overclaimed: this
  project implements MPAS-A v8.4.x's **dycore numerics and mesh conventions**,
  pinned as a specification and checked with stated one-step dry tolerances, and deliberately does not match that model's physics,
  which is WRF physics run through MPAS's own plumbing. Naming the package
  after another project put that project's name in every user's import line
  for a relationship holding over half the model. `woof.hex` names what is
  actually pinned and matches the distribution.
- **The shipped limited-area cut is wider, and the width is measured.** Five
  concentric culls of one parent against a no-boundary control: every field
  improves monotonically with cut width, because slicing at the fine core's
  edge discards the parent's own resolution ramp, which IS the
  intermediate-resolution ladder and is already inside the mesh. The knee is
  **1.35x** (`w` r 0.624 to 0.744, 2 m temperature r 0.578 to 0.852) for
  +27 % cells, +25 s wall, +42 MiB and zero extra forecasts. All nine shipped
  placement rows carry `cull_pad_scale` 1.35.
- **Device-memory admission takes the card's shape.** See the closed items
  below: this replaces the affine row and the flat headroom outright.

Fixed:
- **A fresh `pip install recast-woof` resolved an engine this port's own pin
  refuses.** The dependency was `gpuwm>=2.5.5` with no ceiling, so pip took
  the newest published engine (at the time 2.5.7) and the forecast lane
  then refused at launch with two SHA-256 digests and no version number while
  `woof hex doctor` reported the estate healthy and exited 0. A green
  install and a dead run, with no route out by reading. Three changes, all
  default-on: the declared range is now **`gpuwm>=2.5.8,<2.5.9`**, derived by
  `woof.hex.engine_pin` from a measured table of every published engine rather
  than typed, with an **exclusive ceiling at the first engine nobody has
  measured** so a future engine cut cannot re-open it; `doctor` hashes the
  pinned files that live in `site-packages` and reports the offending version
  and the fix; and the forecast door's refusal names the version it found, the
  version it wants, which files moved, and the two commands that close the
  gap.
- **The engine floor is 2.5.8, and it is the only usable engine.** The seam
  manifest was re-pinned on 2026-08-28 and every row of the verdict table
  moved with it, because `moved` is measured against *this port's* sixteen
  files: 2.5.6, the floor of the day before, now reads 4 of 16 moved. 2.5.8 is
  the only published woof whose bytes match, so this port has no fallback
  engine: stated because it is a real exposure, not because it is
  comfortable. The table is spliced from the instrument's JSON, never typed.
- **`doctor` printed two adjacent lines that contradicted each other, and the
  forecast lane refused for a reason that had stopped being true.** On a
  byte-perfect install of the pinned engine the report read `16 of 16 pinned
  files are in this install and all 16 match`, and the next line said an
  installed woof cannot satisfy the pin and that lane needs a source
  checkout. The second was a constant string written when the manifest pinned
  `docs/mpas-seam.md`, which no wheel carried; gpuwm 2.5.8 ships it inside the
  wheel at the manifest's own key. Measured 2026-08-28 in a virtualenv holding
  only the published wheels: `inspect_seam` over the install returns
  `checked=16, matched=16, moved=(), absent=()`, `doctor` exits 0, and the
  forecast door ACCEPTS `--gpuwm-checkout <site-packages>` at its own byte
  check. What still refuses is the driver's `verify_arwen_checkout_git`, and
  for a different reason: it records the checkout's HEAD, tree and dirty paths
  into every receipt so the executed source can be named by commit, and
  `site-packages` is not a git working tree. That refusal was a bare
  `CalledProcessError` at exit 128 and is now named. The guard is KEPT and its
  reason is corrected everywhere it is stated: the driver, `engine_pin`,
  both doors, `doctor`, `tools/battery/gpu_gates.txt`, `pyproject.toml`,
  README and five manual chapters. Retiring it needs a receipt identity that
  does not spell a commit and is a named follow-up in
  `docs/release-checklist-0.2.md`.
- **The precipitation verdict was stated backwards on three user-facing
  pages.** README, the concepts chapter and the troubleshooting chapter all
  carried "net domain-mean precipitation runs about 15 % dry" with no referee
  attached. That figure is a global domain mean against native MPAS-A, the
  referee retired on 2026-08-20. The live referee (skill against
  observations) ran on 2026-08-25 against NCEP/EMC Stage-IV and returned the
  opposite sign in all four cases (+0.0247 mm/h paired, 95 %
  [+0.0041, +0.0606]; frequency bias at 1 mm/h 1.59 / 1.35 / 1.38 / 0.77, so
  it rains over too much area). Each page now names which referee each number
  belongs to and states the obs sample's limits rather than trading one
  overstatement for another: four cases, two of them the divergence cases
  themselves, one truncated at 23 h with the largest bias, one +41.5 % on
  almost no rain, and the two clean complete cases at +9.8 % and +2.4 %. The
  troubleshooting chapter routed a user whose run looked too WET to a page
  saying the model runs dry; its advice is rewritten around what the live
  referee measured. The three declared-divergence magnitudes also carry a
  tense now: they entered the tree already finished on 2026-08-20 with no
  receipt, no card and no run commit, under engine pin `629ddb6f0`, and
  whether any of them survived the three engine pin moves since is NOT
  MEASURED.
- **A shipped capability was documented as impossible.** The concepts chapter
  said divergence 3's reflectivity half "cannot be scored at all against this
  build, because the history stream carries no reflectivity field to
  compare". `refl10cm` has been computed in the due step's own WSM6 call and
  published in every history frame, default on, since `e3caf6c`. The chapter
  now carries what the run returned: on the one case re-run with the field,
  86 model 35 dBZ objects against 54 observed, 8 matched at a median 110.9 km
  displacement, point CSI 0.0916 at 20 dBZ and 0.0097 at 40 dBZ over 643,419
  pairs, with the resolution cost named.
- **The limited-area lane is reachable from published artefacts.** Through
  2.5.7 it was not: no published `rw_mpas_mesh` carried `--cull-parent` and
  `rw_mpas_lbc` was in no bundle and no published source, so the flagship
  feature of this release could be run only from a source-built engine.
  Measured 2026-08-28 on the pinned engine: `woof fetch-bridges` stages 26 of
  26 artifacts against its packaged pins, `rw_mpas_lbc` included, and
  `woof hex cull` drove the staged published `rw_mpas_mesh` through two real
  cuts of the 40,962-cell global parent (338 and 606 cells; grid, static and
  init each written; 0.9 s). Not yet measured from published artefacts: a
  boundary set written by the published `rw_mpas_lbc` and a `--lbc-dir`
  forecast behind it.
- **The distribution's own test battery could not pass on the tree that gets
  published.** Thirty tests read measurement receipts under `evidence/`,
  which every published surface holds out on purpose; they raised
  `FileNotFoundError` on paths that never existed on the reader's machine,
  and `ci.yml` runs on push. They now skip with a stated reason when the
  tree does not carry its receipts, and still FAIL when it does carry them
  and the receipt a row names is missing: a held-out record and a row citing
  a measurement nobody can check are different findings and get different
  answers. Two packaging guards required `docs/LANE-BRIEFING.md` to EXIST in
  order to check that it does not ship, which a published tree cannot
  satisfy; they now assert the outcome instead. `setuptools` is declared as
  the test dependency it always was (`ensurepip` stopped seeding it at Python
  3.12, so three packaging gates failed on 3.13 and not on 3.11). And the
  forecast-door tests substitute the card-shape seam, which
  `WOOF_HEX_NO_LOCAL_GPU` (set by this project's own CI) made refuse.
  Assembled public tree: **32 failed before, 0 after**. Unpacked sdist: **40
  failed before, 0 after**.
- **Three campaign scripts published home-directory paths.**
  `tools/device_memory_ledger/run_arm.sh`, `run_kern.sh` and
  `ledger_table.py` carried 24 absolute paths under one machine's home
  directory: a private working-tree layout and a venv path, in scripts that
  could not run anywhere else anyway. They read `HEX_REPO`, `HEX_WORK`,
  `HEX_ASSETS`, `HEX_PYTHON` and `ARWEN_CHECKOUT` now, and refuse by name
  when one is unset rather than defaulting somewhere wrong.
- **The device-memory gate had the wrong shape, and it failed in both
  directions at once.** The affine row charged card-sized workspace knees
  (Grell-Freitas, YSU and the RRTMG shortwave chunk, the three sites that do
  NOT scale 4x on a 4x mesh) as per-cell growth. Across seventeen recorded
  peaks its error spans **-41.42 % to +27.19 %**, and **six runs exceeded what
  the old gate demanded**: four on the limited-area path the cascade actually
  runs, short by 1,056 / 1,104 / 860 / 716 MiB, plus 96 and 28 MiB on two
  graded globals. The gate now asks
  `device_admission.model_for_card(card, configuration)` for
  `core(card, configuration)` plus a Grell-Freitas workspace at
  `min(cells, SMs x 4 x 64)` plus a YSU workspace at
  `min(cells, SMs x 16 x 32)` plus a per-cell term, and it covers all
  seventeen. The margin is named (that card's shortwave workspace plus
  11.2 MiB of instrument convention) instead of a flat 512 MiB. The retired
  arm stays computable at `device_admission.RETIRED_AFFINE_ROW_20260826` so
  the comparison can be re-made rather than re-argued.
- **The door reads the live card.** Two registered meshes that the shaped
  gate's predecessor had moved from admitted to refused on a 10 GiB card are
  admitted again, confirmed on the real hardware rather than derived. The
  workaround that reported itself as a workaround is retired with the defect.

Known issue:
- Across four placed variable-resolution meshes at one card, one engine pin
  and one schedule, the peak spans **+3.89 % to -6.76 %**, and one mesh with
  15,343 MORE cells peaked 318 MiB LOWER. The mechanism is named (allocator
  placement of the shortwave block, which stops being servable from the free
  list at the step where radiation and history capture coincide) but it is
  NOT separated by an A/B on those meshes. The limited-area core is an
  envelope over five samples, not a per-allocation fit.
- Pool retention is 20-30 % of the footprint with no arena owning it.
- A cycle is one parent integration read at successive times, not a parent
  regenerated per cycle. Regenerating it is the operational remedy for a
  corridor that has moved far, and it is not built. Two of four admitted
  slots per cycle are skipped as background culls by a measured minimum-edge
  ratio.
- A corridor started from transplanted parent state begins with no cloud ice,
  snow or graupel, because the initial-condition stream carries no slot for
  them. Hour-zero reflectivity does not correlate; one hour on, the
  microphysics has re-formed the ice and r = 0.863. Temperature agrees to
  five decimals throughout.
- No obs-skill score exists for a cycled case. Every limited-area verdict
  above is against a global run over the same ground, not against
  observations.

---

Added:
- Registry row `v16.66.195629`: `v16.66.195630` regenerated from its own spec
  row, unchanged, by a generator that no longer makes four-sided cells (woof
  2026-08-26).
  The cause of the old row's blow-up was the graded generator's insertion
  operator placing its new generator on the near-cocircular quad's own
  circumcentre, where its Delaunay ring is exactly the four quad cells, 18 of
  18 and 13 of 13 insertions measured, and readable in the shipped bytes
  themselves: cell 195615's four neighbours lie on a circle of radius
  20.783 km to within 0.10 km and the cell sits 0.564 km from its centre, 2.7 %
  of the radius. The surgery's local polish then PINNED the cell it had just
  damaged, and neither the repair loop nor the emit gate ever read a
  coordination number, because a quadrilateral plus the two heptagons the same
  operation makes leaves `sum(6 - nEdgesOnCell)` at exactly 12. All three
  graded spec rows now regenerate clean: `v16.66.195629` (195,629 cells,
  `{5: 1037, 6: 193568, 7: 1023, 8: 1}`), `v15.60.224210` (unchanged cell
  count, `{5: 1073, 6: 222076, 7: 1061}`, digests moved), and `v20.80.151649`,
  whose regenerated geometry is BIT-IDENTICAL to the registered bytes (every
  cell centre, ring and edge length exactly equal) so its completed 6 h
  forecast still describes what the generator emits.

- The polygon-complement defect is closed at the producer, and it was never reporting-only.
  `rw-mpas` `density.rs::polygon_contains` accepted on `|winding| > pi`, which
  cannot tell a point inside a ring from a point whose ANTIPODE is inside it,
  so every polygon region refined a congruent ghost of itself on the far side
  of the globe. That ghost's edge is a step, not a ramp (the signed distance
  jumps from −19,900 km to +19,900 km across it, both ends of a saturated
  `tanh`) so the spacing field fell from the region's spacing to the
  background across one cell and the generator's gradient gate refused every
  swath spec the placement layer emits, at `background/spacing - 1` per cell
  every time (1775 %/cell at 4 km in 75 km). Fixing the containment test alone
  cleared both symptoms: all four emitted specs now clear the gate at every
  spacing tried, `tools/probe_polygon_attainment.py` returns "no defect
  reproduced at this engine build", and the polygon arm tracks its cap control
  to four figures. One correction to the row: the ghost was in the FIELD, not
  only the report, at a 600 km half-width it cost 299,497 cells against the
  equivalent cap's 175,721.

Changed:
- `cell_coordination_admission`'s remedy is re-anchored, not retired. It used
  to hand "regenerate" to the reader as a coin flip and name a generator-side
  follow-up; that follow-up has landed, so the refusal now names the fixed
  generator, the mechanism it fixed, and `v16.66.195629` as this row's
  replacement. The gate itself stays and must: the mesh it refuses already
  exists, is still registered, and is still on disk.
- The `v16.66.195630` row records that it is superseded. It stays registered
  and stays refused, because it is the bytes that measured the cost.
- The device-memory row of record is re-fitted at the merged tip (2026-08-26): `5,016.5 MiB + 98,748 B/cell` on the 170 SM card,
  replacing the 2026-08-25 row measured at hex `7fe514b`. One per-allocation ledger session,
  both published meshes, same card, same engine pin, same protocol
  byte-for-byte. The tip did NOT
  shift the footprint uniformly: `x1.40962` rose 484.0 MiB (8,390.0 ->
  8,874.0) while `x4.163842` FELL 96.0 MiB (20,542.0 -> 20,446.0), so the
  fixed term rose 677.4 MiB, the slope fell 4,948 B/cell, and the two rows
  cross at about 143,554 cells. Quoted at this tip the old row left
  `x1.40962`'s requirement 27.9 MiB above its measured peak: 5 % of the
  shared 512 MiB headroom, on the smallest published mesh. The superseded row
  retires computably (`device_admission.RETIRED_ROW_20260825`,
  `retired_converged_row_floor_bytes`), a test refuses any governing surface
  that quotes it as the footprint (RED at the change's base, 18 offences) and any
  shipped caller of either retired arm, and every `CARD_TIER_ROWS` entry now
  carries `measured_at_pin` / `restated_at_tip`: a per-card row with no pin
  on it is how the 170 SM row outlived its tree. Cells admitted: the 32 GiB
  part 270,915 -> 277,297; the 16 GiB part 111,524 -> 109,919; the 10 GiB
  part 42,934 -> 37,892.
- The 10 GiB card of compute capability 8.6 tier row re-borrows its slope from the merged tip
  (2,483.0 MiB + 98,748 B/cell). The fixed term is a property of the card and
  the slope a property of the build, so a BORROWED slope must be the current
  build's; the fixed term is re-derived from that card's own measured
  6,340.5 MiB peak and reproduces it exactly. Arithmetic on one measurement,
  not a new one: the row still declares NOT RE-MEASURED AT THE MERGED TIP.

Known issue *(both entries below are CLOSED at 0.2.0 and are kept because they
are the before-arm of the fix. The first was measured again at its own
protocol and REVERSED SIGN: `v20.80.151649` measures 19,255.25 MiB against a
19,297.8 MiB prediction, so the row OVER-predicts by 0.22 %, the two peak
conventions agree to 0.75 MiB, and the attribution to mesh shape below was
wrong. The second is fixed by the door reading the live card. Do not quote
either as open.)*:
- The re-fitted row still under-predicts the one GRADED mesh measured against
  it, and now does so past the gate. `v20.80.151649` (151,649 cells) peaked
  19,838.0 MiB against a 19,297.8 MiB prediction: +540.2 MiB (+2.80 %), and
  **28.2 MiB above its own `required_free_bytes`**, a card offered exactly
  that requirement would be admitted and then overrun. The re-fit did not
  cause it and did not remove it: both fitted points are quasi-uniform global
  meshes and this row is EXACT on both, which is what makes the excess
  attributable to the mesh shape rather than to a stale term (the 08-25 row
  missed the same point by +2.60 % and missed both uniform meshes as well).
  At most 11.2 MiB is the whole-device sampling convention, measured side by
  side in the same session. Pinned by
  `test_the_graded_point_exceeds_the_shipped_rows_requirement_and_says_so`.
  The remedy is one per-allocation ledger arm on a graded mesh at this row's own protocol, not
  a wider gate; that arm has not run.
  Until it does, the 512 MiB headroom is not spendable and graded meshes want
  margin above what the row returns.
- Two registered meshes (`x1.40962` and `v15.150.38857`) move from admitted
  to refused on the DEFAULT row on a 10 GiB card of compute capability 8.6, which the 08-25
  row admitted. The refusal is conservative rather than correct: the default
  row carries the 170 SM card's fixed term, and that card was measured
  running `x1.40962` at a 6,340.5 MiB peak. Its own row admits the mesh with
  2,244 MiB to spare (`--device-fixed-mib 2483.0 --device-bytes-per-cell
  98748`, chapter 6). A door that selects a measured tier row from the
  detected card would make that the default; until then the flag is a
  workaround and is reported as one.

Fixed:
- A global mesh carrying an all-zero `bdyMask` triple is a global mesh. MPAS
  writes that triple all-zero on a sphere and the unified `rw_mpas_static`
  follows the convention, so every static this project generates ships it;
  classifying a mesh as a regional cull on the PRESENCE of the triple made a
  closed sphere a bounded disk and refused it for being a sphere: Euler
  characteristic 2, boundary rings 1..7 empty. Measured on `v20.80.151649`,
  32 GB card of compute capability 12.0: bound clean, refused at load. Every generated-static row was
  affected; the published statics are native-made and carry no triple, which
  is why no test caught it. The test is now a boundary ZONE, a nonzero mask
  value, and an incomplete triple is still refused on presence.
- `--preflight` answers the timestep question beside the memory one instead
  of exiting on it. A row declaring an unanchored timestep ended the preflight
  before the admission verdict printed, so "will this mesh fit my card?" went
  unanswered for exactly the meshes people ask it about.

Changed:
- The device admission floor is re-proved against hardware (2026-08-26) and the citations that outlived the constant it replaced are
  retired. The floor itself is unchanged (the measured affine row plus one
  512 MiB headroom, from the single `woof.hex.device_admission` surface,
  since 2026-08-25) but the graded-mesh work measured its capacity
  boundaries on a base that predated that change and merged the conclusions
  beside it, so three registry rows described a retired linear proxy as
  governing. `device_admission.retired_linear_floor_bytes` is now the one
  place that computes the retired arm, tests refuse any governing surface
  that quotes it as a requirement and any shipped caller of it, and
  `FLOOR_DERIVATION` records the decision, the finding and the measured
  consequence. Measured on a 32 GB card of compute capability 12.0: the 224,210-cell graded mesh is
  admitted on device memory (26,511.7 MiB predicted against 31,642.6 MiB
  free) where the proxy demanded more than the card holds, the 32 GiB part
  carries 270,915 cells against the proxy's 210,952, and a 1 h full-physics
  `v20.80.151649` forecast ran rc 0 at the shared sum. That run is also the
  row's first out-of-sample point and it came in 2.60 % OVER prediction,
  finishing 9.7 MiB inside its own requirement on the headroom; re-fitting
  the row at the merged tip is a named follow-up.

New:
- **The frozen lane runs at five timesteps, not one.** From 2026-08-26 the v8.4.1 column-physics lane is no longer pinned to 120 s,
  and anchors were earned the same day at **100 s, 75 s, 20 s and 5 s**, each
  two forecasts on named hardware, finite at every step, every history frame
  identical between arms, minted on the already-registered `x1.40962` because
  an anchor is a property of the timestep and a Courant limit is an upper
  bound. A timestep with no anchor is still refused by name before anything is
  allocated. Only 120 s carries a native reference and only it ever can, so
  every new row records `native_reference=None` rather than being conflated
  with it. Three registered graded meshes go from refused at bind to runnable:
  `v16.66.195630` at **16.5 km** core spacing, and both 224k-cell rows at 75 s.
  Each anchor's health band is measured against a 120 s control on the same
  card, mesh and init, and reported as a trend as well as a min/max: 100 s and
  75 s track the control within parts in 1e4, while **20 s does not**, the
  vertical-velocity mean climbs monotonically to 5.53 m/s against 1.48 and
  keeps climbing, with `theta_m` max 5.1 K below the control. That run is
  finite at every step and byte-identical across arms, so it is a different
  solution rather than an unstable one; whether the cause is Grell-Freitas
  being called 180 times an hour instead of 30 or resolved dynamics is
  recorded as NOT MEASURED, with what would settle it. Convection-off is not
  covered: the frozen configuration pins `config_convection_scheme`, so the
  fine anchors certify the GF-on configuration and no other.

Fixed:
- **A global mesh was refused as a corrupt regional cull, closing the whole
  published family.** Every forecast on `x1.40962` (at any timestep,
  including the proven 120 s) died with `regional mesh is not a bounded disk:
  nCells-nEdges+nVertices = 2, not 1` and three empty-`bdyMask`-ring findings.
  Both were the proof the mesh is global read as proof of a broken cull: 2 is
  a closed sphere's Euler characteristic, and empty rings are what an all-zero
  mask means. `Mesh.validate` classified on the *presence* of the
  `bdyMaskCell/Edge/Vertex` triple, and native MPAS-A writes that triple into
  a global mesh's static file too, all zero: the published `x1.40962.static.nc`
  carries all three with zero nonzero entries. A cull has a boundary zone, so
  the rule is now the triple **plus a nonempty zone**; an all-zero triple on a
  mesh that is not a closed sphere is refused by name.

- The regional anchor is re-minted at the merged tip, and the NVRTC
  reciprocal defect is measured on a live sm_120 forecast. The NVRTC reciprocal-rewrite fix moved
  the third-order stencil denominator off a source literal in both
  `cuda_driver` and `cuda_transport`, superseding the pre-fix forecast pair;
  the anchor's source-binding check caught it and also showed the check was
  too narrow, so every translation unit the regional step launches through is
  named now. An A/B on the card (merged tip against the same tree with those
  two units reverted, the reverted arm reproducing the superseded digest
  exactly) measures the defect moving 97.8 % of interior `u` values and
  42.5 % of `theta` at three forecast hours, with the specified zone unmoved
  at every field and every lead. The same attribution probe re-run at the
  merged tip gives an unchanged 36,750 of 163,405 `kinetic_energy` values, so
  the reciprocal defect explains none of that divergence and its cause is
  still open; the count is pinned so a later change cannot adopt the fix as its
  explanation.
- The model timestep is admitted from an earned-anchor registry
  (`woof.hex.dt_admission`), on the same pattern as per-architecture and
  regional admission. The frozen v8.4.1 column-physics configuration refused
  any `config_dt` but 120.0 with a literal, and pinned `config_bldt_seconds`
  and `config_cudt_seconds` beside it; the premise of that refusal was
  "unproven at this timestep", not "wrong at this timestep". **The admitted
  set is unchanged** (120 s holds the only anchor and every other value is
  still refused before anything is allocated) but the refusal now names the
  evidence the anchor rests on and the procedure that mints another, and a
  second anchor is one table row rather than an edit to two files. An anchor
  carries a schedule receipt (host-derivable: physics cadence step counts, the
  Grell-Freitas `cudt == dt` law WRF pins for `cu_physics = 3`, the RK
  schedule's shape against the proven one, the WSM6 minor-loop split, and
  clock closure in binary64), an integration anchor (two byte-identical
  forecasts on named hardware), and a nullable native reference: nullable
  because the one native MPAS-A v8.4.1 integration this program holds was run
  at 120 s and no other timestep can ever have one. `tools/mint_dt_anchor.py`
  mints and verifies; its verifier certifies the registered row and fails all
  six fabricated variants of it, and it refuses to mint at all unless it
  reproduces the archived 120 s stage tables exactly. Registering a second
  anchor moves the frozen lane off its proven timestep and is a decision of
  record, not a tool run.
- `woof hex forecast --preflight` answers the timestep question from the
  registry row alone, with no card and no file, the same way it answers the
  architecture question. A row whose declared timestep holds no anchor is
  refused at argument resolution instead of after the mesh bytes are read.
- The regional (limited-area) forecast runs on the card, and its anchor is
  earned. `woof.hex.cuda_regional_forecast_v841` carries the device
  residency, the memory model and the stage sequencing that let the port's
  whole-step CUDA driver run `config_apply_lbcs=true` on a native-culled
  mesh; `mpas-port`'s driver gained a `regional_v841` hook mirroring its
  halo-exchanger hook, guarded at every one of its ten call sites so a
  whole-mesh run is bitwise untouched. Four independent processes ran three
  forecast hours on the 2,971-cell CONUS cull in 21.5 seconds of card time
  and produced masked-digest-identical history at all seven published frames
  while every whole-file digest differed. `ADMITTED_REGIONS` now holds one
  earned row, `conus-x1.2971`, naming L5's contract receipt and this
  forecast pair; every other regional configuration, including the larger x4
  cull of the same region, still refuses at the door by name.
- The device runs native MPAS's own garbage-element memory model. Every
  array carries one padded element per dimension with absent neighbours
  remapped to it, and the native pool value is restored into every garbage
  column after each launch: pad-compute-strip, held resident, because a
  device launch cannot skip its last element when the thread bound and the
  array stride are the same integer. The discipline is armed by an optional
  `KernelCache.post_launch` observer, so it reaches every entrypoint the step
  resolves without one shared CUDA translation unit changing by a byte. All
  twelve recorded division-by-garbage-geometry sites and the
  `divergence_damping_f32` sentinel early-out are retired without touching a
  kernel; two further blockers found by running it (a singular tridiagonal
  denominator at a zero reference state, and a recovered-state validator that
  demands positive density over its whole launch extent) are answered by a
  non-trapping reference pad and by running the identical test over the
  elements native solves.
- The v8.4.1 regional (limited-area) surface is a CUDA translation unit.
  `woof.hex.cuda_regional_v841` carries 22 kernels: the lateral-boundary
  pool with its four derived coupled fields and its device-side time
  interpolation, the specified-zone tendency assignment, the relaxation-zone
  Rayleigh and Laplacian stages with their hardwired 50/10-dt coefficients,
  the u/ru specified-zone overwrite and the w hard-zero, the end-of-step
  `reset_speczone_values`, the scalar boundary adjust/set/clamp stages, the
  acoustic specified-zone pressure-gradient masking and implicit-solve skip,
  and the scalar-transport mask-4/5 edge downgrade with its specified-zone
  cell skip. Each kernel mirrors exactly one function of the v8.4.1 CPU
  authority, which is its expected-bits oracle, and the four native quirks
  are replicated at their sites citing that work's anchors rather than
  re-derived. The kernels live in their own translation unit and under their
  own names so the global lane's sources stay byte-identical and every
  archived compile manifest, FTZ audit count and receipt that pins them
  stays valid. Proved on the 16 GiB proving card (compute capability 12.0) by
  `tools/run_cuda_regional_contract.py` against the native-culled reference
  mesh: 8 of 8 contract decks bitwise identical over 10,443,332 float32
  values compared as raw bit patterns, 22 of 22 kernels covered with no
  kernel lacking a deck, dual-run stable both within a process and across
  two independent processes (84 of 84 payload digests identical), and every
  deck re-run with a deliberately wrong zone geometry FAILS, so each proof
  is shown to work in both directions.
- Regional CUDA execution is refused by name until a registered regional
  anchor exists (`woof.hex.cuda_backend.regional_admission`), decided
  2026-08-25, mirroring the per-architecture earned-anchor pattern. An
  anchor is a row naming a contract receipt and a byte-identical forecast
  pair that exist in this repository; adding a region is table work. The
  registry is empty, so every regional configuration refuses, and the
  refusal names the breakage it prevents: a regional forecast that carries a
  receipt nobody could verify. The two CUDA host validations that already
  refused a culled mesh now refuse through that gate instead of declaring
  the lane closed/global, a premise the kernels above retired.

Fixed:
- The dycore's outer step and the frozen physics seam's step come from one
  source. They were two: `bind_mesh` rebound `DT_SECONDS` in the proof and
  forecast modules and in the GWDO guards, and the sealed WOOF-ArWen constructor
  read that rebound value, but the dycore takes its outer step from
  `config.config_dt` and the configuration was built from its dataclass
  default. MEASURED (2026-08-26, the 32 GiB proving card of compute capability 12.0): a mesh row declaring 100 s
  bound clean, allocated 18,820 MiB, spent 285 s and died inside composite
  step 0 with `post-RK candidate time must equal the exact step endpoint:
  120.0 != 100.0`. The forecast host now builds its configuration at the bound
  row's timestep and derives all four seam clocks from that configuration, so
  the two cannot diverge by construction; a coherence gate refuses a divergent
  pair on the host, before device memory is taken, quoting what it prevents.
  The forecast door's step count was a third clock reading the registry row
  while the run stepped at `config_dt`; all three now agree.
- A registered graded row said "Declared dt 90 s" while declaring 75 s. The
  value moved when the radiation-cadence rule landed and the sentence did not.
  The note now states the derivation: 95.84 s Courant limit, and 75 s is the
  largest value at or below it that also divides the 600 s radiation cadence
  exactly and closes the model clock in binary64.
- Regional CUDA kernels no longer divide by a source literal. MEASURED on
  the 16 GiB proving card: NVRTC rewrites `x / <float literal>` as `x * (1/<literal>)`, so
  `mpas_div(x, 5.0f)` returns a value one ulp from the correctly-rounded
  float32 quotient the CPU authority computes, while a runtime divisor and
  `__fdiv_rn` are exact. It cost four kernels their bitwise identity at
  once and the contract deck is what caught it. The hardwired `nRelaxZone`
  denominator is now a runtime argument, and a test greps the translation
  unit so the defect cannot return. The same hazard is measured and
  recorded at eight further sites in shared, frozen-source-pinned
  translation units (`mpas_div(..., 12.0f)`: two in `cuda_transport`, six in
  `cuda_driver`), where a third of float32 arguments take a different value
  than the CPU authority's division, a named cause for the released
  `transport_vertical_flux` differing from the CPU authority at 51,258 of
  166,376 values on the reference cull. Those eight sites are fixed in the
  next entry.
- The eight shared literal divisors are gone, and the rewrite is an
  architecture boundary rather than a property of one stack. MEASURED on a
  10 GiB card of compute capability 8.6 (sm_86, NVRTC 13.0.48 `CL-36260728`, CUDA driver 13030):
  one compiler, one option set, one source, NVRTC emits `div.rn.f32`
  against the literal for every target up to `compute_90` and `mul.rn.f32`
  by the literal's float32 reciprocal from `compute_100` up, which covers
  every card this port runs production work on. A differential compile of
  all fifteen CUDA translation units puts the census at ten rewritten
  instructions over eight source sites: `transport_vertical_flux` in
  `cuda_transport` (inherited by `cuda_transport_v841`), and
  `vertical_u_flux_f32`, `theta_vertical_flux_f32` and `w_vertical_flux_f32`
  in `cuda_driver`. The flux3/flux4 denominator is now the translation-unit
  constant `mpas_third_order_denominator`, which the host can write and the
  compiler therefore may not fold; `mpas_div` still carries the division, so
  its FTZ subnormal guard stays on the path. On targets below the boundary
  every payload digest is byte-unchanged, measured on sm_86 against the CPU
  authority on the reference regional bytes.
- The `transport_vertical_flux` divergence is explained in full, not
  partly. Reproduced independently on the 10 GiB card of compute capability 8.6 by running the shipped
  kernel and an instruction-level emulation of the higher target's
  arithmetic on the same reference bytes: the shipped kernel matches the CPU
  authority's `_atmosphere_vertical_flux` at all 166,376 values, and the
  rewrite alone moves exactly 51,258 of them, the whole of the recorded
  divergence, with nothing left over. The other three kernels move 157,710
  of 474,032, 51,639 of 154,492 and 51,318 of 154,492 interior values.
- Two files that supply CUDA bytes to pinned translation units are pinned
  themselves. `cuda_transport_v841` compiles `cuda_transport._CUDA_SOURCE`
  and every unit prepends `cuda_fp32.CUDA_FTZ_HELPERS`, so while those two
  were unpinned an edit to either changed a pinned unit's compiled bytes
  with every pinned digest still matching. This change's own remedy landed in
  `cuda_transport.py` with the frozen-source proof reporting green, which is
  how the hole was found.

New:
- The v8.4.1 regional (limited-area) runtime runs in the CPU authority
  lane. `woof.hex.regional_v841` transcribes the complete surface of
  `mpas_atm_boundaries.F` and the `atm_srk3` regional insertions: the
  7-ring masks and `specZoneMask` derivation, `nearestRelaxationCell`, the
  limited-area admission checks, the two-level LBC value/tendency pool with
  the four derived coupled fields (`lbc_rho_zz`, `lbc_ru`, `lbc_rho_edge`,
  `lbc_rtheta_m`) that `woof.hex.lbc` deliberately left to the driver,
  `meshScalingRegional`, the spec/relax-zone tendency stages with their
  hardwired 50/10-dt Rayleigh and Laplacian coefficients, the acoustic
  specified-zone pressure-gradient masking and implicit-solve skip, the
  scalar-transport edge downgrade at masks 4-5, the u/ru specified-zone
  overwrite after recover, the w hard-zero, `bdy_adjust_scalars`,
  `bdy_set_scalars`, `reset_speczone_values`, the moist coefficients
  (`qtot`/`cqw`/`cqu`) and the unconditional end-of-step negative-scalar
  clamp of DO_PHYSICS builds. `config_apply_lbcs=True` is admitted only
  behind real, admitted LBC state (every other absence still refuses by
  name) and the two circular `transport.py` sentinel refusals now name a
  remedy that exists. Four native quirks are REPLICATED, not fixed, each
  documented where it is implemented and each a checked fact in
  `tests/test_regional_runtime.py`: the monotonic copy-back that admits
  only `bdyMaskCell <= nSpecZone` and so excludes relaxation rings 3-5; the
  Fortran operator precedence in the mask-4/5 edge condition, where
  `.and.` binds tighter than `.or.` and the mask-4 half therefore fires
  regardless of `config_apply_lbcs`; ring 1 never being nudged; and the
  `tend_rho` pool, which `atm_compute_dyn_tend_work` writes only at
  `rk_step == 1`, so the regional adjustments persist into RK stages 2 and
  3 and are applied again on top of themselves.

Fixed:
- `rvord` is the REAL(RKIND) quotient of the float32 constants, not the
  rounded float64 quotient. One ulp; it alone broke frame-0 `theta`
  bitwise identity against the compiled reference.

- One device-memory admission surface (`woof.hex.device_admission`), and
  the `NATIVE_DEVICE_FLOOR` re-derived from measurement (2026-08-25).
  Every free-memory gate (the forecast door, `--preflight`, the mesh
  binding's per-mesh floor, the driver's `MIN_FREE_DEVICE_BYTES` and the
  restart-worker floor) now computes the same sum, the converged-pin
  measured row (4,339.1 MiB + 103,696 B/cell, the 170 SM per-allocation ledger fit) plus one
  shared 512 MiB headroom, and the door forwards its resolved requirement
  into the driver argv (`--required-free-bytes`) so a card admitted on its
  own measured row cannot be refused downstream on the default model. The
  retired floor (an asserted 24 GiB scaled linearly per cell) refused
  meshes the measured row says fit and admitted x1.40962 below its measured
  peak; both retired breakages are test-pinned facts. Per-card rows at the
  converged stack measured the same day: 16 GB card of compute capability 12.0 two-point fit
  1,774.0 MiB + 115,143 B/cell (x1 6,272 / u96 8,802 MiB, u96 rc 0 under
  the new floor); 10 GiB card of compute capability 8.6 x1 6,340.5 MiB device-view, fixed 2,289.6 MiB
  with the slope borrowed and said so, x1.40962 is now admitted on the
  10 GiB card of compute capability 8.6, where the superseded row refused it. No 12 GiB card
  was measured: the 12 GiB tier figure ships as a DECLARED
  DERIVATION, labeled `DERIVED, NOT MEASURED`, and the label is
  test-pinned.
- Regional (limited-area) meshes are admitted. `Mesh.validate()` recognises
  the `bdyMaskCell/Edge/Vertex` triple a native cull adds and validates the
  measured regional contract: absent-neighbour sentinels tolerated in
  exactly the five arrays a cull zeroes (`cellsOnCell`, `cellsOnEdge`,
  `edgesOnEdge` inside the unshrunk row, `cellsOnVertex`, `edgesOnVertex`)
  and only on ring-7 elements; reciprocity exempt only where the absent
  element makes it undefined; Euler characteristic 1 for a disk; edge and
  vertex masks equal to the minimum of their present cells' masks; neighbour
  masks within 1; ring populations growing outward; incidence identities
  corrected by exactly the sentinel counts. Every refusal names the concrete
  breakage. Both native culls of the regional reference mint load through
  `Mesh.from_netcdf` and pass `mesh-check`. The registry gains regional
  ROW fields, `boundary_zone_width`, `bdy_mask_sha256`
  (`regional_mask_digest`), and a nullable `lbc_source`, cross-examined at
  bind for every row before any constant moves: a regional cull on a global
  row, a digest or width mismatch, and an empty boundary-source slot are
  each refused by name (no boundary stream exists yet to force the zone).
  `mesh-check` prints a `regional` receipt block (zone width, per-ring cell
  counts, the pinned mask digest) and accepts `--grid-only` because a
  culled grid exists before its static does.
- `woof.hex.lbc`: the lateral-boundary file reader and the two-level
  value/tendency pool, a transcription of `mpas_atm_boundaries.F` admission
  and timekeeping. `LbcInventory` applies the two stream rules by each
  file's own xtime (LATEST_BEFORE for the first admission,
  EARLIEST_STRICTLY_AFTER for every advance) and a missing interval refuses
  naming the rule, the model time and the timeline it searched. `LbcPool`
  holds the interval-end state and the float32 `(new - old) / dt` tendency,
  and `state_at` interpolates linearly backward from the interval end,
  `mpas_atm_get_bdy_state` verbatim. The reader pins the v8.4.1 lbc stream
  contract (seven float32 full-mesh fields on their measured dimensions) and
  refuses a missing, transposed or widened variable by name. Unit-tested on
  synthetic schema-correct files and on the three real native case-9 files
  of the 2026-08-25 regional oracle (`GPUWM_HEX_LBC_ORACLE_DIR`). Derived
  coupled fields (`lbc_rho_zz`, `lbc_ru`, `lbc_rho_edge`, `lbc_rtheta_m`)
  and driver wiring are deliberately out: they need mesh state and belong to
  the runtime; the pool refuses their names and says where they belong.
- Graded (variable-resolution) meshes are registrable and bindable. Four
- **A generated variable-resolution mesh completes a full-physics
  forecast** -- the first in this project. Registry row `v20.80.151649`
  carries 20 km resolution in its core inside an 80 km background at
  151,649 cells, and ran 6 h at dt 120 s on one 32 GB card of compute capability 12.0: 180/180 steps,
  rc 0, finite at every step, 621.6 s wall, 19,226 MiB peak (0.57 % under
  the capacity model's prediction). Run twice, all seven history frames
  byte-identical. The uniform mesh at that resolution would be 1,472,535
  cells and fit no card this project owns; the graded mesh is 9.71x
  smaller and left 8.69 GiB of admission margin.
- Graded (variable-resolution) meshes are registrable and bindable. Five
  rows join the registry from the engine's new hierarchical-Goldberg
  generator, pinned by byte count and SHA-256 like every other row, each
  with its own dt admitted from the file's real `dcEdge` under the
  versioned Courant policy. A second row was produced by moving ONE
  coordinate in the spec JSON with zero code changes and binds through the
  real forecast door -- the arbitrary-acceptance test, passed on the door
  rather than on a diagram. Measured quality across the generated set:
  min `dvEdge/dcEdge` 0.0406-0.1023, 2.0x to 5.1x the admission floor, with
  zero edges under 0.04; the Fibonacci-seeded mesh this registry refuses
  reads 1.685e-4.
- `tools/probe_dv_floor_boundary.py` measures the real post-fix dvEdge
  load boundary through the actual loader on the actual published pair
  (edited copies at 50/200/1,000/5,000 m dual edges), and
  `tools/audit_donor_padding.py` reports which padding convention a grid or
  static carries -- the donor-padding defect's donor-readability surface, measured on four
  artifacts and handed over rather than silently changed.

Fixed:
- A mesh row whose dt the frozen v8.4.1 lane cannot step is refused AT BIND
  instead of inside composite step 0. Measured: a row at dt 100 s --
  Courant-admitted, dual-edge admitted, cadence-dividing -- bound clean,
  allocated 18,820 MiB, spent 285 s and died on `post-RK candidate time
  must equal the exact step endpoint: 120.0 != 100.0`, because the dycore
  takes its outer step from `config_dt`, which `V841MpasColumnPhysicsConfig`
  pins to exactly 120.0. The refusal names the frozen constant, the cost of
  not refusing, and the remedy. A companion guard refuses a dt that does not
  divide the 600 s radiation cadence, checked where the row is written.
- The WOOF-ArWen seam pin leaves the pin-only lineage: `ARWEN_BUILD_COMMIT` moves
  to `26daaab7e`, the engine's seam-converge merge, where the refl10cm seam
  (`6e333822e`) folds into the release line (`613b681d3`). The sixteen-file
  manifest re-freezes on release-line bytes (seven digests move: physics,
  gf, noahmp_runtime, kernels/__init__, config, io/restart, docs/mpas-seam),
  the contract surface and adapter digests move with it, and the proof
  re-pins `cuda_arwen_physics_v841.py`. A checkout of the engine release
  line now verifies 16/16 with no recorded dirt, so the next public engine
  snapshot satisfies the port's pins as cut. No port behavior changes;
  the pinned engine bytes gain the release line's own seam-file evolution
  (per-PBL GF forcing wiring and the support files of that era).
- The default history stream publishes `refl10cm` and `q2`, the two fields
  whose absence left four registered obs-referee metrics unscorable on the
  first real run. `refl10cm` is computed inside the due step's own WSM6 call
  from post-call temperature and the unchanged prepared pressure (WRF's
  `diagflag` arrangement, the point where native MPAS-A computes the field),
  carried through the transactional seam, and consumed exactly once per
  frame; `q2` is published bitwise with `q2_products_allowed = "true"` and
  its occasional native-parity negatives preserved. `rw_mpas_convert` maps
  both (`REFL_10CM`, `Q2`), so `rw_wrfbatch` reflectivity products read the
  model's own field instead of the renderer's hydrometeor fallback, and the
  model bundle producer derives `reflectivity_dbz` (column maximum, the
  MRMS-comparable composite) and `dewpoint_k` (the engine's
  dewpoint-from-mixing-ratio on Q2/PSFC, transcribed exactly). The WOOF-ArWen
  seam pin moves to `6e333822e` (the refl-capable seam on
  `pin/mpas-port-arwen-seam-v2`); snapshot schema v3.

Fixed:
- Stale-guard sweep, hex side (2026-08-25, stale-guard audit findings 5-10 +
  unknowns). The 2-GPU partition scheduler's floors route through
  `woof.hex.device_admission` (the retired 22 GiB linear shape and the
  20 GiB `require_devices` default are gone; the per-partition
  application of the measured row is labeled `DERIVED, NOT MEASURED`
  pending a 2-GPU per-allocation ledger run). `reservation_probe`'s self-validation
  control is re-pinned from the dead pre-frame-cut `gf_gfdrv_stage` 7,034 MiB
  premise to the post-cut widest frame (`wsm6_column`, 7,216 B) with a
  device-derived bound, and `module_image_probe` gains the registry
  route so the widest-frame module cannot escape the ledger.
  `copy_elision_accounting`'s "of record" arm is the converged row,
  test-pinned to `FLOOR_DERIVATION`. The FTZ guard-cost timing ceiling
  is per-architecture beside the arch-admission registry (sm_120 keeps
  1.25; sm_86 gets 1.75 from its recorded 1.47-1.57x deviation;
  unregistered architectures refuse by name). Bigcard refusal/marker
  strings compute from `X4_FULL_PHYSICS_BYTES` instead of restating the
  retired 26.4 GiB; README and manual chapter 1 stop asserting the
  superseded row and the un-re-derived floor. The dry-runner 16 GiB
  floor and the x1.163842 nominalMinDc dt rule are adjudicated frozen
  closed-case records with the determination written at the constants;
  STATE.md's declared engine floor reads the enforced 2.5.5.
- `forecast_door.FOOTPRINT_MODEL` no longer quotes the superseded
  6,296.5 MiB + 93,474 B/cell row (pin `0d04db712`): it is the of-record
  converged row, and `tests/test_device_admission.py` re-fits the raw
  evidence ledgers and pins the shipped coefficients to them, so a
  constant drifting from the evidence it cites fails by name (#340).
- The registered v15.150.38857 static is rebuilt on the unified 82-variable
  `rw_mpas_static` writer and re-registered (the unified static writer). The retired writer's
  drag band sampled terrain 180 degrees of longitude from every cell (the
  archive-origin assumption): measured corr(old, new) for var2d is +0.003
  at the same cell and +0.697 at lon+180, and the field-by-field compare
  shows oa/ol moving full scale on two thirds of cells. The rebuilt static
  matches a native init_atmosphere static for the same mesh at var2d
  corr +0.9999, oa1 +0.9961, land-only con +0.9928, and adds the operator
  tables and soil-composition group the retired writer omitted. The x4 and
  x1.40962 rows were measured to be native-built statics (v8.4.1 and the
  published v8.2.0 artifact) that never carried the band; each registry row
  now names its builder.
- A lake column (MODIS category 21) is folded to open water at the forecast
  loader boundary, the same conversion WRF applies without a lake model.
  The WOOF-ArWen vegetation tables end at category 20, so before the fold any
  generated-mesh run with lakes died with an IndexError inside the Noah-MP
  cold start; the native x4 landuse never exceeds 19, which is why the
  proof path never saw it. The fold count is in every run receipt; on the
  x4 case the mask is empty and every array passes through untouched.
- The GWDO dt guard follows the mesh binding: a registered mesh runs the
  YSU-GWDO kernel at its own Courant-admitted timestep instead of dying
  at step 0 on "requires dt_seconds=120". The kernel takes dt as a runtime
  argument; on the frozen native mesh nothing is rebound and the guard
  still demands exactly 120 s.
- The x4 proof's restart leg is bit-identical again. GF's advective
  forcing pair (rthdynten/rqvdynten) is per-step carried state: each
  step's dynamics forms it and the next step's physics consumes it, and
  it lives outside both the MPAS atmosphere and the WOOF-ArWen backend
  restart payload. The F030 checkpoint never captured it, so every
  restored run re-entered step 16 with zero forcing lanes while the
  unbroken run fed the real step-15 pair, and the step-16 identity gate
  failed deterministically on every arm (the step-16 restart divergence, 5/5 red on the reference machine, red
  since the forcing changes landed). Checkpoint schema v3 downloads the
  pair at F030, refuses to write a checkpoint without it, re-seeds it on
  restore in both the fresh-process worker and the in-process
  instrument, and gates the rehydration with its own fingerprint
  identity. A pre-v3 checkpoint is refused by name instead of resuming
  wrong.

## 0.1.1 (2026-08-25)

The forecast becomes a front door, and the referee runs.

New:
- woof hex forecast: a front door that binds the mesh, asks the card
  first against a measured per-card row, refuses by name with numbers,
  and prints the render command when it passes. --preflight gives the
  same answer without spending anything.
- The obs referee ships with its first scorecard: canonical model bundles
  gain a producer, and four metrics that could not score now score.
- The default history stream publishes refl10cm and q2, and
  rw_mpas_convert maps both, so reflectivity products read the model's
  own field instead of the renderer's hydrometeor fallback.
- A generated mesh completes a forecast end to end. A mesh whose Voronoi
  edges collapse is refused at bind, by name, before anything expensive.
- The engine seam pin moves to the woof release line and verifies 16/16
  clean, so an engine checkout at the pinned commit satisfies the pins
  as cut.
- A per-allocation device-memory ledger. Measured 2026-08-24 on a 16 GB card of compute capability 12.0: x1.40962 peaks at 5,604.0 MiB with the engine's device-sized
  radiation chunks.

Fixed:
- The registered v15 static is rebuilt on the unified 82-variable writer;
  the retired writer's drag band sampled terrain 180 degrees of longitude
  away. Every registry row now names its builder.
- A lake landuse column folds to open water at the forecast loader
  boundary; a generated mesh with lakes no longer dies in the Noah-MP
  cold start.
- The GWDO dt guard follows the mesh binding; a registered mesh runs at
  its own admitted timestep.
- Restart checkpoints carry GF's advective forcing pair (schema v3);
  restored runs are bit-identical again, and a pre-v3 checkpoint is
  refused by name.
- The forecast door leaves output creation to the driver; an admitted run
  no longer fails on a directory that already exists.

Requires gpuwm 2.5.5 or newer for the seam bytes and the bundled engine
binaries.
