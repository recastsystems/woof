# Changelog

## 1.2.13

`recast-woof[gpu-cu12]` and `[gpu-cu13]` install CuPy with its whole CUDA toolkit, so your own CuPy code (`cupy.random`, `cupy.linalg`,
sparse products) runs beside the forecasts (docs/install.md). `woof run --qv-relaxation-mass`, `woof sensitivity --held-radiation` and
`python -m woof.hydro_demo` are included. Forecasts and analyses are the same as in 1.2.12.

## 1.2.12

WOOF 1.2.12 repairs WOOF-RDA and moves to newer engines, gpuwm 3.1.0 (1.2.11 carried 3.0.18) and gpuwm-hex 0.8.0 (1.2.11 carried
0.7.13). **Every default forecast and every WOOF-RDA analysis differs from 1.2.11's.** The figures for WOOF-RDA below were
measured with one change at a time, on the days named; no forecast skill is claimed for the changes together. The engines' own
release pages list what changes in them: [gpuwm 3.1.0](https://github.com/recastsystems/arwen/releases/tag/v3.1.0),
[gpuwm-hex 0.8.0](https://github.com/recastsystems/gpuwm-hex/releases/tag/v0.8.0).

**Prepare again:** `woof` refuses a start that 1.2.11 or older prepared, because the settings it was made with are described anew.

The engines, in short:

- Starts hold the cloud, rain, snow and sea ice of their source from hour 0 and through the edges, in both models. Over the US
  the snow of the national analysis is carried to the hour of the start.
- Repairs that keep heat and water from being made or lost are on by default, in the cloud, land, boundary-layer, convection and
  radiation schemes. WOOF-ArWen's `GPUWM_WRF_EXACT=1` and WOOF-HEX-A's `--physics-mode exact` keep the answers of WRF and MPAS-A.
- WOOF-ArWen takes longer steps at 4 km and finer in new files, except over steep mountains and under a strong jet stream, has
  an open model top by default, as WRF has, and downloads the land data under its own domains and not the whole world.
- WOOF-HEX-A computes every suite in binary32 by default, brings weather whole through the edge of a region, takes the idle
  cards of the machine for a region by itself, and keeps a checkpoint in every forecast from which the same command goes on.
- A region of WOOF-HEX-A spends up to 11 % more time on a storm day on moving its water in parts (one 3 km case);
  `WOOF_HEX_SCALAR_SUBSTEP=0` turns that off.
- Ensemble maps of both models show the storms their members made, with maps of snow, gust, CAPE and hail. When a member failed,
  WOOF-HEX-A's say "7 of 8 members".
- The first map of a WOOF-HEX-A run with NSSL microphysics shows the storms of its start; it was empty.
- Maps of a region shade the ground outside its forecast grey, in WOOF-HEX-A and WOOF-RDA; a town out there looked dry and calm.
  The outer seven rows of cells, which follow the driving model, are not drawn and lie in the grey.
- Ctrl-C while a WOOF-HEX-A forecast writes an hour no longer loses that hour. A run that an older version or a power cut left
  short by an hour goes on from the checkpoint before it and makes the hour again.
- GFS files that `woof go` downloaded with 1.2.11 or older are fetched again: they lack the cloud, the leaves' water and the
  ice's thickness it reads now. The old folder stays and the new files land beside it, so a saved GFS case needs the network once.
- The second member of a machine's first HRRR ensemble no longer gives up after 600 s while the first still downloads the land
  data (1.11 GB): a run waits as long as bytes arrive.
- **A two-way nest of WOOF-ArWen whose parent is split over cards (`[devices]`) gives one card's forecast.** The parent went on
  with its own terrain under the nest: on a 3-1 km pair up to 150 Pa off after one step, 2 m temperature up to 2.6 K at single
  cells after 3 h. The seams of a split run count the cell its positive-definite limiter reads; last digits beside them were off.
- **A kernel compile process that dies no longer leaves the run waiting for ever**, in both models. Under Python 3.12.1 to
  3.12.7 (Ubuntu 24.04 brings 3.12.3) and 3.13.0, a compile process that ran out of memory or crashed, or was still at work as
  the run ended or was stopped with Ctrl-C, hung the program without a word. The kernel is compiled once
  more and the run goes on, or ends.

recast-woof:

- **A finished `woof hex global` leaves nothing running.** It started a second program that compared the forecast with radiosondes,
  stations and radar rain, and ended without waiting for it: after the README's own line (120 km, 24 h) that program ran 34
  minutes more and filled 6 GB of disk. A forecast is now compared only when asked: `woof hex score RUN/forecast`, or `--score` on
  `woof hex global` and `woof hex country`. It says first how much it will download and for how long (about 3.0 GB for that run,
  1.7 GB of disk at the peak), leaves 5 GB of the disk free, and ends with Ctrl-C or `kill`. The forecast and the scores are the
  same as before. `WOOF_HEX_OBSERVATION_SCORING=background` brings the old way back, for a live cycle whose observations are not
  there yet.
- `woof hex score --config` keeps the run's own region; a globe was scored with 3,024 of 7,569 stations.
- `woof hex` takes the ready-made kernels of a GFS v17 forecast from the downloaded pack. The pack names the engine's header folder
  as gpuwm does, WOOF by its own name, and some comments inside the kernel texts read differently, so a first start compiled
  kernels that were in the pack: 8 of them, in 76 s, for a 240 km forecast on one 32 GB card. The kernels are the same.
- The first `woof hex global` on a computer without the land data goes on after downloading it (2 GB) when the mesh has no ready
  static file. It stopped there on "no geography root"; the second try worked.
- A plain `kill` of a `woof hex` command ends its forecast too; the forecast went on and held the card. A forecast whose maps are
  still being drawn when it ends says so, and names the switch that waits for them.
- WOOF's own programs come with the package `recast-woof-rda`. `recast-woof` asks for it, so there is nothing to install by
  hand. The command `woof rda` is therefore in every WOOF install; it stays experimental, and nothing of it runs until it is
  called.
- New extras: `ad-example`, with the versions the packaged derivative example was made with, and `weathernext2` (CUDA 12:
  `weathernext2-cu12`), for gradients of a WOOF-ArWen window with respect to a WeatherNext 2 frame (experimental, docs/ad-torch.md).
- The repair lines of `woof doctor` install `recast-woof`. Several said `pip install woof`, which is not this package.
- The README names the size of the whole geography for each engine: about 1.3 GB to download and 17 GB on disk for `woof go`,
  2.2 GB and 30 GB for `woof hex`.
- The README, FAMILY.md and the GFS v17 page say that `woof hex global` runs the GFS v17 physics by default, as it does. Links on
  the PyPI pages lead to pages that exist.

WOOF-RDA, reports (`build-obs` and what the analysis takes from it):

- **Radar files from before June 2016 are read.** The archive zips them once more, and they were read as noise without a word, so
  a past case ran without any radar. A storm of 20 May 2013, 20:15Z: no report before, 24,730 of echo and 24,174 of wind now.
- **`--live-chunks` reads whole scans.** It read the newest 16 parts of a running scan, 19 to 30 % of it, each alone, and parts
  from after the analysis time. A run started late no longer moves its window past the analysis time.
- **Radar winds a whole fold wrong are left out.** Radar measures wind only up to a folding speed. Where HRRR's wind was not used,
  as with `--live-chunks`, 7 % of the wind reports of 41 radars were wrong by 40 to 58 m/s (Mid-South, 15 March 2025). A report
  further than 1.25 folding speeds from the analysis's first guess is now left out: 98 of 100 wrong ones, and 4 of 10,000 right ones, on 14
  scans of five storm cases. `--live-chunks` now reads HRRR's wind as well, and
  `build-obs --wind-files FILE...` unfolds with the wind of the run's own start.
- **Winds of migrating birds are left out**, from sunset into the morning in the months of migration, where HRRR's wind (or that
  of `--wind-files`) shows them. Tested on made-up scans; without such a wind they stay in.
- **Hills are known.** Gates behind a hill said "no echo" there; a table of the ground round 144 radars now takes them out, and a
  gate counts by the depth of its beam. The scans under 0.25 degree of radars on high ground are read: 9,684 to 10,714 echo
  reports in Missouri, 21 May 2024 (3 radars). A no-echo report stands only where a beam looked.
- Reports stand at their place on the flattened earth. They were up to 573 m off at 150 km from the radar and 890 m at 230 km, and
  are now 6 and 14 m off, so every radar report moves a little.
- **A radar beam belongs to the window it was measured in.** 11 to 16 % of the radar reports were up to 3 minutes later than the
  analysis time, and the next analysis used them again.
- The two halves of one radar tilt, echo and wind, stay together at radars that scan two low tilts one after the other.
- **Airports keep their temperature and dew point.** The five-minute reports hold neither, and as the newest report of an airport
  they took the place of the full one: 116 of 437 airports had no temperature on seven storm days.
- **A broken station is left out.** Its value has to lie far both from the forecast and from its five neighbours (15 K, 20 m/s, a
  dew point 25 K too dry or 10 K too moist). Cold air under a storm and dry lines stay in.
- **A land station on the coast is compared with land.** Where its nearest cell of 3 km is water it now takes the nearest land
  cell: 38 to 47 stations of a Florida analysis were read 2.2 to 2.6 C against sea air at midday, and heated the air over the
  water. Buoys and tide gauges keep the water. In both engines.
- A station report from after the analysis time is no longer read when two analyses share one folder.
- A radar whose listing fails is named, days of old station reports are asked for until the time is used up, and `--t0` without a
  time zone is UTC. On Windows a damaged wind file no longer stops the gather.

WOOF-RDA, the 4D-Var:

- **The analysis file keeps very cold ground.** Ground colder than -33 C was written as -33 C, also where the analysis changed
  nothing: North Dakota, 30 January 2019 13Z, was 7.0 C too warm on average in 99 % of the cells. Snow no longer starts warmer than
  0 C. gpuwm-hex 0.8 takes the ground of the analysis in a restart; use this version with it.
- **Each cell's echo is read with its own graupel.** One kind for the region read hail cores among light graupel 10 to 13 dB too
  weak (Iowa, 21 May 2024, points of 40 dBZ and more, two hours); there the mean difference is now under 1 dB. Over Florida, where
  one kind nearly fitted, it stays 1.5 to 4 dB too weak at 40 to 50 dBZ and is within 0.6 dB above.
- **Graupel that the analysis adds is drawn by the forecast as it was fitted.** The file held about 14 times as many particles (20
  August 2026) and the forecast drew that graupel 7 to 12 dB too weak at its start. 1.2.11 had this fault, earlier versions not.
  From one hour on the two forecasts are the same.
- **A radar report the forecast already agrees with asks for nothing.** Light rain is read 3 to 9 dB too weak by the search, so
  such reports added rain, snow and graupel. With reports made from the forecast's own echo (Iowa, 21 May 2024) it added 1.4 Tg of
  rain, and now 0.01.
- **The second pass keeps what the first one changed.** It took the first pass's state for a new forecast and heard the same
  reports again.
- **The limits on the written change keep the pressure and the forecast's own ice.** Each field was cut alone, which left false
  pressures of 3 hPa in storm cores, up to 13.6 in single cells, pushed air into columns, and took half of the ice crystals out of
  anvils that the analysis had not touched.
- **"No echo" leaves cloud that no radar can see.** The search took thin high cloud away for it. A box of weak echo now holds the
  forecast at 5 dBZ; it was read by no term, and rings of 10 dBZ stood round storms.
- Rain that is added inside the window gets the drops the echo was read with.
- WOOF-RDA's maps are drawn to the frame. A white margin of about 3 % stood on each side, and storms ended at it in a straight line.
- **The first 2 m temperature map fits the analysis.** Over land it was 0.7 to 0.9 C too cold on four Florida days. The analysis
  file now has its 2 m temperature beside it, which gpuwm-hex 0.8 and later read.
- The model inside the window: the sun reaches the ground on clear days (Florida, 20 August 2026 18:15Z: 869 W/m2 where the
  forecast has 921; it was 730); over ground warmer than the air it no longer holds the wind 1.3 to 2 times too hard; it has the
  forecast's roughness in every window of a chain.
- One temperature of the ground in the file: skin and top soil level were changed by two values. A ground report reaches as far as
  named (46 km for 45; it was 64).
- The search: no part of the change is stepped more than 100 times as far as another, so few reports are followed more closely,
  and a day with many ends at the same cost.
- Spreads by height (`--config measured-spread`) are read at each cell's own heights; at 3,265 m they were up to 32 % off.
- The wind on the outermost edges of a region is whole in the analysis file; it was halved.
- On global and variable meshes corrections have no steps between neighbouring cells.
- Small regions, under 15,000 cell edges a card, run; they stopped with "fct_finish_v841".
- The 4D-Var over several cards (a Python function; there is no command for it yet) stopped with "KeyError: init_source" after it
  had written its analysis. It now ends as it should.
- The forecast of the run command takes the 4 sound steps its recipe names; it took 2.
- On a busy machine, where `nvidia-smi` takes more than a few seconds to answer, `woof rda` no longer says that there is no
  card.
- The 4D-Var refuses a mesh of more than 64 levels by name; parts of its backward run gave zero above that without a word.
- A run stops at its start, and says why, when the start file is an old one, when the window holds no report, and when the main
  memory is too small for the window (48 GiB on a 3 km region of the size of the README's, 108 at 2.25 km). The receipt names the
  versions and a sum over the files of the program.
- With a user's own files: the GOES water vapour channels look at the right heights (the 7.3 um channel at 620 hPa in a standard
  column, where line by line gives 611; it was 506), and the height of an aircraft report is taken as the pressure height it is.

WOOF-RDA, the fast engine:

- **It no longer pours snow into its start, nor cuts the forecast's own storms.** Its start of 20 August 2026 17Z (Florida, 3 km)
  held 13.3 Mt of snow where the first guess had 5.0, and now holds 5.3. Writing a change of nothing cost that start 15 % of its
  rain, 29 % of its graupel and 31 % of its strong updraughts, and now costs none.
- Silence on radar is no longer read as dry air; the water is carried as water; a radar report is read once where it is new (65 %
  were read three times on 20 August 2026); lift and warmth are asked for only where the forecast lacks the storm.
- The spreads the recipe names are the ones that act: wind 2.0 m/s, warmth 0.7 K, vapour 0.6 g/kg.
- The moisture of an airport is judged by the airports round it and not by the forecast alone. A fixed limit left out 69 of 419
  airports on six Florida summer days, 61 of them because the forecast was too dry.
- Radar files of another day are refused, and boundary files that end too early are named before the search. The control forecast
  starts from the first start file.

WOOF-RDA, the global engine:

- **Aircraft and GPS profiles count by their real errors.** An aircraft temperature was taken as 4.5 K wrong and its wind as 8.5
  m/s; now 1.3 K and 2.5 m/s. GPS profiles count by their misfit to the GFS analysis at each height (45,998 reports, 22 December
  2026 12Z), those their own centre marked bad are left out, and so are values more than 8 % from the first guess.
- **A balloon's level counts where and when it was measured**, not at the place and time of its launch. A temperature more than
  20 K from the first guess is left out: one broken sensor in Indonesia, 45 K too cold, pulled its place by 1.4 K.
- A station's pressure counts once; the file holds it twice. At stations far above or below the model's ground it is brought to
  their height cell by cell, where it stood 0.8 hPa too high at stations over 600 m off.
- A correction's warmth near the ground keeps to what balloons show: its spread near 900 hPa was 2.7 K, against 0.9 K at 500
  hPa. Corrections have no steps between neighbouring cells, and wind across a pole keeps its direction.
- A search that cannot start stops and says so. It handed on the forecast as the analysis without a word.
- These changes were tested part by part. No global analysis has been run with all of them.

WOOF-RDA, the global reports and `sharp-acars`:

- **Satellite winds need their producer's confidence**, 80 or more, 60 for the polar satellites. On 31 March 2023 that leaves out
  88,232 Meteosat winds, 6.3 m/s off the GFS analysis where those kept are 3.6 off. Few satellite winds are left there over Europe,
  Africa and the Atlantic. No global analysis has been run with it.
- A file cut short stops the ingest with its name, and a surface report or a buoy counts once. Temperatures and winds that NOAA
  refused are not taken from the aircraft dump. Winds held back to check the analysis are held back by boxes of 2 degrees, so
  they no longer lie beside the ones used.
- `sharp-acars` writes only levels below 700 hPa, where the aircraft is still near the airport, and refuses reports younger than
  48 hours.

Known limits:

- On the two summer days compared (Georgia and Florida, 3 km, one forecast a day from 17:15 UTC, trial builds of this version), the
  storms of the first two hours after a 4D-Var analysis overlap the radar's less than with an earlier build of our own that stood
  between the published versions. One hour in, echo of 20 dBZ and more, 1 is perfect: 0.61 against 0.67 on 20 August 2026 (behind
  for four hours; this day ran on the older engines, gpuwm 3.0.18 and gpuwm-hex 0.7.13) and 0.86 against 0.88 on 13 July 2026
  (behind for two hours; on the new engines). The cause is not found. The five storm rules that a recipe can take back (below) are
  not it (tried on 20 August).
- A forecast that goes unstable can hold the card without end inside its microphysics: no new step is printed and the card stays
  at full load. End the run and start it again with a smaller time step. gpuwm did so before 3.1.0, at 3 km with a step of 45 s taken on purpose.

New, experimental, off by default:

- `build-obs --radar-winds volume` unfolds each radar scan with the wind found in the scan itself, so it needs no HRRR wind. On
  70 scans held against the Weather Service's own unfolded winds, 0.14 % of the gates were more than 10 m/s off without HRRR's
  wind, for 4.39 % the usual way, and 0.11 % with it, for 0.71 %. It takes 4 to 6 seconds more a scan and 2.5 GB
  of main memory for each scan read at a time; fewer are read at once where memory is short. It is the default with
  `--live-chunks` alone, whose wind reports change by it; every other `build-obs` works as without it.
- `build-obs --dense-no-echo`: about 20 times as many no-echo reports. Lower the recipe's weight of them with it.
- `observations.leave_out_bright_band` in a 4D-Var recipe leaves out echo reports in melting snow. Tried on one column.
- A steadier backward run of the 4D-Var: `WOOF_RDA_GRADIENT_GUARD=steps` (or `ends`, `columns`) holds single columns whose slope
  grows without bound, and `WOOF_RDA_TEMPO_SLOPE_AT_SATURATION`, `WOOF_RDA_TEMPO_TABLE_SLOPE`, `WOOF_RDA_TEMPO_LEFTOVER_SLOPE` and
  `WOOF_RDA_RAIN_NUMBER_SHARE` (`=1`) mend slopes of the cloud scheme.
- `observations: {storm_rules: {NAME: false}}` in a 4D-Var recipe takes back one of five rules that 1.2.11 brought for
  storm water, moisture and radar weights: `moist_air_above_cloud_base_only`, `echo_weight_from_reports_read`,
  `rain_added_near_freezing_or_warmer_only`, `added_rain_has_forecast_drops`, `radial_wind_over_beam_without_fall`. All stand as
  they did.
- `--share-balloon-layers` in the global engine: the values of one balloon in one model layer count as one report. Balloons held
  back gain from it over North America and not over Asia and Europe.

## 1.2.11 (2026-12-22)

WOOF 1.2.11 is a patch release on 1.2.10 for WOOF-RDA. `recast-woof` and `recast-woof-data` move to 1.2.11 with
it, with the same engines (gpuwm 3.0.18, gpuwm-hex 0.7.13) and the same forecasts, except one that uses radar
heating, whose heating changes by a few percent at most, and one restarted on a WOOF-RDA analysis (below). `pip install "recast-woof[rda,gpu]"` installs WOOF-RDA
1.2.11. As before, WOOF takes an environment of its own: it carries its engines and pins their kernel packages, so
`gpuwm` and `gpuwm-hex` go into another one. The README's install lines now say so.

recast-woof:

- **The command-line reference names `woof rda`.** `docs/public/CLI-OPTIONS.md` is written from the parsers, and
  the `woof rda` door is registered only where WOOF-RDA is installed, so the page left it out. The page now has
  its section on every machine, and the tests that hold the page to the parsers pass with WOOF-RDA installed
  and without it.
- **Reflectivity errors no longer depend on how "no echo" is written.** The scorecard drawn when a forecast ends, and the
  scoreboard, compared the radar's -35 dBZ where it sees nothing with the forecast's own value there, so dry air counted
  as an error of up to 25 dB. Everything below 0 dBZ now counts as 0. Reflectivity bias, MAE and RMSE made before 1.2.11
  cannot be compared with later ones. Fraction scores, rain and stations are unchanged.
- **Station verification keeps reports colder than -40 C.** They were left out as faulty, and very cold stations with them.
- Radar files on the model grid (`woof obs`, radar heating): the mean reflectivity of a cell counts the gates below the
  radar's threshold. Files made without `--clear-air-from-censor` do not hold those gates and keep the mean over echo. The
  upward part of a beam aimed below the horizon has the right sign.
- **The simulated satellite map sees snow, graupel and thin cloud.** The map took the temperature where cloud water
  and ice reached one optical depth, and the ground's elsewhere, so a solid overcast could draw as clear sky and an
  anvil at half its size. Every layer now absorbs and emits by its cloud water, ice, snow, graupel, rain and water
  vapour, and the boundary-layer scheme's own cloud counts where the grid has none. Stored planes of older versions
  are made again.
- `woof render --compare` knows `refl` as a name of composite reflectivity, as `woof render` does.

WOOF-RDA:

The figures on analyses and forecasts in this section were measured before its last repairs: the test for ground echo and the
unfolding of radial wind, the line search, the station reader, and hail in the radar operator. These change default analyses.

- **Return from the ground is left out of the radar reports, and slow rain is kept.** On clear nights a low beam bends down to
  the ground, whose return read as calm air. Gates that stand still are now left out of wind and echo, on beams up to 1.6 degrees
  and only where the echo has holes or stands exactly still, as the ground does and slow rain does not. A place that lost its
  echo to this test is not reported as clear air. `build-obs --live-chunks` reads each piece of a scan alone and takes the ground
  out of the wind reports only.
- **The 4D-Var line search goes on to shorter steps.** It stopped the analysis when a sixteenth of the steepest-descent step did
  not lower the cost. It now tries down to 1/256 first. Steps that were found before are the same.
- **The analysis sees the forecast's hail.** The forecast's microphysics (TEMPO v3.2.5) splits hail off its graupel before it
  computes reflectivity. The reflectivity operator kept the graupel whole and read it low: by 3 to 7 dB in the fast engine
  and by 4 to 10 dB in the 4D-Var, which also assumed lighter graupel than the forecast makes (means over points with more
  than 0.5 g/kg, seven storm days). An analysis then added water for an echo the forecast already had. Both engines now
  split the hail off, with the size, density and hail share of the run's own graupel. On the same days the mean difference
  is 0.3 dB at most in the fast engine and between -1 and +2.3 dB in the 4D-Var, which holds one size, density and share for
  the whole window. Graupel that an analysis adds is written with these properties too.
- **Measured spread in the 4D-Var (opt-in, experimental, off).** `--config measured-spread` gives the forecast's error the
  size and depth that HRRR's one-hour forecasts had against soundings (July to September 2025, south-east), in place of the
  default's set values, and takes each station network's difference from nearby airports off its reports. It picks its file by
  the hour the window ends, from 06 to 13 UTC or from 14 to 05 UTC. Tested with HRRR starts at 3 km on eight storm days of
  2025, none in the West. On five of them (15 June, 2 July, 5 and 10 August in Florida, 20 September in Oklahoma; with a table
  of 2026) it placed storms over 30 dBZ better in the mean than the default (0.50 against 0.40, one to three hours) and made
  1.43 times the observed rain of three hours (default 1.02). On the three others, with the files of this release, it was
  closer to the radar on 29 July in Minnesota and about even on 19 May in Oklahoma and 29 November in Illinois, with 0.63,
  0.98 and 0.87 of the observed rain (default 0.80, 0.83 and 0.75).
- **An analysis carries its own surface pressure.** Both engines wrote the forecast's surface pressure into the
  analysis file while the air above it changed: 60 Pa rms and up to 268 Pa on two days of 2025. It is now that of the
  analysed column, by the forecast engine's own sum. A forecast that starts from the analysis was not affected, since
  it works out its own; maps, dewpoints and scores made from the analysis file were.
- **`woof rda run --start` without a time zone is read as UTC**, as its help says. It was read in the machine's own
  zone.
- **The 4D-Var window runs at a step its mesh admits.** The 4D-Var recipes step at 25 s, and 1.2.10 used that step
  on every mesh. A 3 km regional mesh has smallest cells about 2,370 m across, and the hex engine's own limit
  for them (the rule its forecasts are admitted by) is 22 s. Under a strong jet such a window failed in its first
  forward pass. In a 3 km region off Georgia (window 03:45 to 04:00Z on 21 Dec 2026, from HRRR), the density went
  out of range 325 s into the window at 25 s, and the analysis stopped. The window now keeps the recipe's step
  where the mesh admits it. Elsewhere it takes the longest whole second under the limit that divides the 5-minute
  observation slots: 20 s (45 steps in place of 36) on 3 km regional meshes. At 20 s the same window finishes,
  and its storm stage lowers the cost by 72 percent.
- **A window that is still unstable is run again at a shorter step.** The run says so in one line, for example
  `the window is unstable at a 25 s step; running it again at 20 s`, and stops only when every step it tried (up to
  three) has failed. The single-card and the multi-card 4D-Var both do this. `woof rda run` ends
  with exit code 6 when the window was unstable at every step.
- **The 4D-Var analysis is the forecast's own state plus what the observations changed.** 1.2.10 wrote the end state
  of the solver's own model, so that model's drift over the 15-minute window went in with the correction. At the
  lowest level over land that drift was +1.1 and +1.5 K in two night windows (21 Dec 2026, 04Z and 08Z) and -0.4 K in
  a daytime one (19 Dec 2026, 19Z), all in a 3 km region over Georgia, Florida and the waters off them. It costs no
  extra model run.
- **Rain that the 4D-Var adds starts the forecast as strong as the solver read it.** 1.2.3 to 1.2.10 wrote the rain
  number of the solver's own model, which loses drops, so added rain stood in too few and too large drops. In a 3 km
  region over Arizona (22 Dec 2026, 04Z) the added rain in the file was 5.6 dB stronger on average than the solver had
  read it, and by more than 17 dB in one cell of twenty. It now gets the drop number of the reflectivity operator, and
  the average difference there is below 0.1 dB. The forecast's own rain keeps its drops. The fast engine was not
  affected.
- **Graupel, cloud and ice that an analysis adds start the forecast with the right particles.** In 1.2.3 to 1.2.10 both
  engines wrote the volume of added graupel a thousand times too large. The forecast read a density of 0.4 kg/m3 where its own
  graupel has 240, and let it fall far too slowly. The 4D-Var wrote new cloud without droplets, and the forecast's first
  step rained part of it out. In the Arizona case a sixth of the analysis' cloud water was in such cells. New cloud now
  gets the droplet number of the forecast's own clouds at that level, and ice crystals outside the scheme's size limits
  get the mass of the forecast's own.
- **A forecast that goes on from a restart takes the analysis' particle numbers.** With `--restart-from` and
  `--da-analysis` on the hrrrv5 suite, 1.2.3 to 1.2.10 took the masses from the analysis and kept the numbers and the
  graupel volume of the forecast before it. The fast engine starts every cycle after the first and its final forecast that
  way, and so does any 4D-Var chain that goes on from a restart file. WOOF-RDA files now name the numbers they bring, and the
  restart takes those. Other analysis files are read as before. This needs `recast-woof` 1.2.11 too.
- **The 4D-Var station term fits the values the analysis file holds.** It compared each station with the solver's own
  2 m temperature, humidity and 10 m wind, which on a stable night differ from the forecast's, and so pulled the
  analysis off the stations: at 08Z the analysis was 1.4 K from the stations it used in the mean, against 0.2 K for
  the forecast it started from.
- **A station report enters the analysis once.** In 1.2.3 to 1.2.10 every 5-minute slot of a 4D-Var window took all station
  reports within 20 minutes, each at full weight. With the files `woof rda build-obs` writes a station counted 5.7 times,
  and in one case with further networks (Florida, 20 Aug 2026, 18Z) an airport 8 and another station 14 times. A report
  now counts in the slot nearest its own time, and all reports of one station in a window share the weight of one. The
  fast engine, which took two reports of a station as independent, uses the one nearest the analysis time. The receipt's
  station fit covers the reports of the whole window.
- **The check against the model's ground covers `surface_dense` files.** Stations more than 100 m above or below the
  model's ground are left out there too, where the file gives their height (`elev_m`).
- **The 4D-Var step no longer hangs on single entries of its gradient.** The limiter that keeps a few very large gradient
  entries from setting the step read every 16th active entry for its reference. One entry that rounding moved over the
  threshold of "active" changed which ones were read. In one 3 km case (Florida, 20 Aug 2026, 17:15Z) the size of the first
  gradient was 3639.1 or 3647.1 in two runs with different free memory, with the gradient itself equal to a few parts
  in a million. It now reads all active entries. Default 4D-Var analyses change: in that case potential temperature by
  0.003 K in the median, 0.36 K at one point in a thousand and 6.8 K at most, and the echo of a column (estimated from
  rain, snow and graupel) by 0.3 dB in the median and 8.7 dB in one column in a hundred. In this release the same case
  gave the same analysis bit for bit at budgets of 11.5, 13.3 and 14 GiB, and with the stored states of a step in
  one piece or in three and four.
- **Another program on the card no longer slows the 4D-Var more than it must.** With a memory budget (`--max-vram-gib`), the
  memory of other programs was counted as the analysis' own, and it moved stored steps to host memory although the card had
  room. It now asks the driver which part is its own. Leave a margin if the other program may grow: its memory is no longer
  left free a second time, so either program can run out if it grows by more than what is left.
- **`--max-vram-gib` holds for the regional 4D-Var.** The process took up to 1.4 GiB more than its budget, because memory
  it had freed was kept beside the kernel stack. On a 3 km region of 35,879 cells (a 32 GB card, sm_120) it now holds at most
  42 MiB more than a budget of 11.5 GiB and stays within one of 13.3, with the same analysis bit for bit. The smallest
  budget is worked out from the mesh and the card, and a smaller one is refused by that figure: 11.5 GiB for this
  region on that card, where it was 13.2. The README lists it for 16, 24, 32 and 96 GB cards. It also holds beside a
  program whose own memory goes up and down. Two ranks on one card are
  not held to the budget, nor is a run in a container where the driver does not say how much of the card is its own.
- **Airport reports of a wide area are complete again.** The Iowa archive takes at most ten state networks in one
  request, and WOOF-RDA asked for every state of the area at once. An area that touches eleven states or more was refused
  and then read state by state, which took 146 seconds for the whole country. The states are now asked ten at a time (the same
  area takes 10 to 16 seconds).
  Ten states whose request fails are asked up to three times, and what the archive does not give comes from
  aviationweather.gov for those states, which has fewer reports and keeps about 15 days. When neither answers, both are asked
  again within the 60 seconds the step may take. One line of the run says how many reports came from where, which states
  gave no answer and which had no report. The observation receipt holds the same (`surface_obs`).
- **The free card memory no longer changes a 4D-Var analysis.** The backward step of the sound-wave columns had two forms
  that agree to about 2 parts in 100,000, and the memory free at the start chose between them, so the same analysis
  begun beside another program took another path from the second iteration on. In a case of 10 August 2025 it could
  also end some iterations early. Every run now uses one form. It takes the same time as the faster of the two.
- **No false ice aloft.** The spread of the 4D-Var moisture correction was the same at every height. It now follows
  what the air can hold and ends near 16 km. At 08Z the 1.2.10 analysis held 0.11 g/kg of ice at 15 to 16 km where the
  forecast had none; it now holds none.
- **No rain made in air far below freezing.** The 4D-Var could answer an echo seen only high up with new rain at -38 C.
  The rain froze within minutes and fell through the air below the beams. Over Arizona (22 Dec 2026, 04Z, HRRR start) that
  stood in the analysis as a round 50 dBZ spot no radar saw, with 0.8 g/kg of graupel at the ground. New rain is now
  allowed by temperature as in the fast engine: half at -1.65 C, 13 percent at -5 C, under 1 percent at -10 C. Rain the
  forecast holds can be changed at any temperature. In the same case the graupel at the ground there is 0.03 g/kg, and the
  storm stage lowers the cost by 56 percent in place of 43. The echo of the hour after it is as good as before.
- With three of these changes together (the analysis as the forecast's own state plus the change, the station term on the values
  the file holds, and no false ice aloft), and before the others, 15 minutes after the analysis the 2 m temperature error (RMS) at stations the
  analysis did not use is 1.38, 1.96 and 0.89 K at 08Z, 04Z and 19Z. It was 1.89, 2.13 and 0.87 K before, and is 1.56,
  2.19 and 1.06 K with no analysis. The overlap of forecast and radar echo at 20 dBZ (critical success index) is 0.39,
  0.22 and 0.56; it was 0.33, 0.24 and 0.56. Forecast echo at 7 to 9 km is 3 to 12 dB weaker than
  before and stays below the radar's.
- **Station reports have a second source and a time limit.** When the Iowa State station archive does not answer,
  `build-obs` takes the same METAR reports from the US aviation weather service, which holds about the last 15 days.
  The whole station step ends after 60 s. In 1.2.10 a build waited more than 16 minutes for the archive.
- **One temperature scale for all maps of a run.** Each lead time chose its own colours for 2 m temperature: the first maps of a
  run could run from -60 to 120 F and the later ones from 45 to 120 F. The scale now comes from all hours of the forecast and
  its control run together.
- **An observation file that broke off costs its own reports only.** One empty or cut-short file ended a 4D-Var run
  (`BadZipFile`, `EOFError`). The run now names it and goes on without it. A radar file that cannot be read still stops the run.
- **`build-obs` names every radar file it leaves out.** A damaged file was dropped without a word, and one cut short was
  read up to the cut and counted as whole. A damaged file, also one left in the folder by an earlier run, is now fetched
  once more. If it is still damaged, it is left out, and named with its reason in the output and in
  `obs_build_receipt.json` (`volumes_left_out`). A file cut exactly between two of its records is not recognised, and
  `--live-chunks` does not make this check. A cut file of HRRR's winds left in the folder is made again.
- **`woof rda build-obs` leaves no process behind.** When a gather crashed, was killed or was stopped, its worker
  processes stayed for ever and kept their memory. Each worker now ends with the program that started it.
- **An analysis without station reports runs on radar and says so** in its receipt, its status and done files, and its
  log: when neither source answers, when the area has no station, and when its few stations are all held back for checking. The fast engine stopped there with `MISSING REQUIRED INPUT`.
- The free forecast after the analysis keeps the recipe's 20 s where the mesh admits it, and otherwise takes the
  largest step the mesh schedules.
- **The global 4D-Var** (`native_15km_8gpu_4dvar`) takes 90 s where the mesh admits it and otherwise the largest
  step the mesh schedules. It refuses a `--dt-s` the mesh does not admit, and names one it does.
- The receipts record the recipe's step, the mesh's limit and each step found unstable (`recipe_dt_s`,
  `mesh_dt_limit_s`, `unstable_steps_s`).
- **What the 4D-Var compares with each report is corrected.** These change every default 4D-Var analysis:
  - Radial winds were unfolded against a HRRR wind that lay along HRRR's map grid, 6 to 15 degrees from true north in
    the East. The wind is turned to true north, and a patch of gates that hangs together is unfolded as a whole.
  - Radial wind is compared with the model's mean over the depth of the beam, along the beam as it passes the report,
    without the fall of rain and snow. It was one height, the direction at the radar, and the fall read as wind.
  - A reflectivity report is the mean over its whole box. It was the mean over the gates with echo only, so weak echo
    came out 1.8 to 7.4 dB too high. Only reports of 5 dBZ and more count toward the weight of the echo term.
    On a global variable mesh reports on coarse cells still count in full there, although their own weight is near zero.
  - Snow's echo is computed from the snow the forecast carries. It was up to 1.6 dB off near the melting level.
  - Clear-air reports stand only where a beam passes, and their cost no longer jumps where the model passes 0.5 dBZ.
  - Over sloping ground each report reads the model at its own height (it was up to 107 m off), and stations more than
    100 m above or below the model's ground are left out.
  - Station humidity is compared as a mixing ratio, and rain below the cloud base no longer asks for saturated air.
- **The written start holds the vertical wind along the true vertical.** The wind blowing up a slope was missing from it,
  up to 2 m/s. Graupel number and volume, and in the fast engine rain number, stay the forecast's where the analysis
  leaves the mass alone.
- With a user's own files (`--aux-obs-dir`): the GOES water vapour channels and lightning look at the right heights, wind
  profiles and aircraft are compared at their own times, and a picture whose name gives another day is not taken.
- The global engine and the PyTorch 4D-Var: refractivity from occultations is computed right between the levels and for
  the height of the place. In the global engine humidity reports are compared as mixing ratios, and the NDBC buoy file is
  read from the right columns.
- Cost: 25 percent more model steps in each window on a 3 km regional mesh, so the two minimisation stages take
  about a quarter longer. Meshes whose smallest cells admit 25 s run as before.

## 1.2.10 (2026-12-20)

WOOF 1.2.10 moves to newer engines, gpuwm 3.0.18 (1.2.9 carried 3.0.14) and
gpuwm-hex 0.7.13 (1.2.9 carried 0.7.6), and fixes the maps named below.
**Most default forecasts differ from 1.2.9's**: the first list says which, and
why. `recast-woof-data` changes in nothing but its version. WOOF-RDA's method
is 1.2.9's; its analyses can differ because the hex engine under it is newer.
The GPU extras hold CuPy below 14.3 until the `woof hex` kernel packs serve it.
The engines' own release pages list more:
[gpuwm 3.0.18](https://github.com/recastsystems/arwen/releases/tag/v3.0.18),
[gpuwm-hex 0.7.13](https://github.com/recastsystems/gpuwm-hex/releases/tag/v0.7.13).

Default forecasts that change, WOOF-ArWen:

- **The MYNN boundary layer** (`bl_pbl_physics = 5`, the HRRR recipes' scheme) counts the heat of its moisture repair
  once. Where mixing leaves negative cloud water or ice, the repair fills it from the layer's vapour, and WRF 4.6.1
  counts the latent heat of that fill twice. Every default MYNN run changes a little. `mynn_fill_heat_once = false`
  keeps WRF's arithmetic.
- **MYNN in the HRRR recipes** (`bl_mynn_version = "gsd_41"`) keeps the column's water. It lost 30 percent of the
  surface evaporation in a 2 h run. `mynn_column_mass = false` keeps the old arithmetic.
- **HRRR starts** keep HRRR's own lowest levels: the three lowest were up to 0.82 K too cool over land (median). They
  also carry HRRR's vertical velocity and its cloud, ice and rain numbers in place of zeros; the download grows 8 to
  16 percent (`woof fetch --native-extras none` leaves them out).
- **HRRR starts' soil** can change: default fetches no longer download the BNU soil pair, whose licence no one states.
  A nest finer than 3 km builds its soil on SoilGrids.
- A hand-written HRRR configuration with RUC land and no `ruc_snow` takes HRRR's snow scheme (`ruc_snow = "wrf_45"`).
- RUC land keeps the water a full canopy sheds over snow; WRF's RUC lost 19.5 percent of one 20 s step's rain.
- HRRR's surface layer solves for its stability where the search gave up; there the heat flux jumped by 81 W/m2.
- **TEMPO** no longer freezes out winter stratus: in a 3 km start from HRRR, cloud ice grew from 0.0024 to 0.220 kg m-2
  in 30 minutes, and now reaches 0.0029. Its starts and boundaries give every ice and rain mass a number.
- **Thompson** (`mp_physics` 8, 28 and 38) no longer creates water: a 3 km convective run made water equal to about 1.5
  percent of its rain. `WOOF_THOMPSON_CLOSED=0` keeps WRF's limiter.
- NSSL two-moment applies the minimum graupel intercept WRF applies. Very dilute graupel gave false weak echo.
- **A lake the lake analysis has frozen runs as ice.** The Great Lakes analysis (NOAA GLSEA) is bound by default at a
  start from met_em, HRRR, RRFS, GFS or ERA5 input and in `woof downscale`. Its ice was read after the land, water and
  ice categories were set, so a frozen lake ran as open water. In a 3 km start of 15 Feb 2014, 15,886 lake cells showed
  ice and ran as water; none do now, and an hour in the mean skin of the 15,681 cells that run as ice is 266.2 K in
  place of 273.2. A lake at least half frozen runs as ice (2 percent with `fractional_seaice = 1`), any other as open
  water, also where the input had ice. `--lake-state forcing` is unchanged.
- **RTE-RRTMGP, the default radiation, has one longwave solve.** A whole domain under `woof run`, and every domain of a
  nested tree, now run the solve of a tiled run and of `woof go`, so their output changes by a rounding. Whole and
  tiled runs compared since, with no history variable differing: a 3 km Great Lakes start (294 x 296 x 49) and an HRRR
  start with the HRRR suite, 6 h each. The radiation call of the whole domain is also shorter at that size, 136 ms in
  place of 172 by night and 371 in place of 408 by day (a 16 GB card of compute capability 12.0). Tiled runs, `woof go`
  and legacy RRTMG are unchanged.
- **Starts from ECMWF (IFS, ENS, AIFS, ERA5) read ECMWF's soil water against ECMWF's own soil class.** The class was
  guessed from the run's own soil texture, and wet soil could start saturated: on a 1 km Gulf Coast start (19 Dec 2026,
  RUC) the top level of 1,603 of 10,083 land cells did. None does now, and the mean top level starts at 0.283 in place
  of 0.343. Mean 2 m temperature and dew point errors against stations, before and after, one day each: New Mexico (26
  stations) -1.4 to -0.5 F and +0.3 to -2.2 F; central France (45) +0.3 to -0.2 F and -2.6 to -1.7 F; Iowa and Illinois
  (62) +4.2 to +4.5 F and -3.2 to -3.6 F; the Gulf Coast (13) -4.9 to -5.0 F and +6.5 to +6.7 F. The cold Gulf Coast
  afternoon is therefore not cured. Starts from GFS, HRRR and RRFS convert as before, and so does a RUC run over the US
  that takes HRRR's soil.
- **Starts from ECMWF open data (IFS, its 0.1 degree feed, ENS), AIFS, GEFS and its reforecast, GDAS, AIGFS, AIGEFS and
  20CRv3 (NetCDF) carry the snow on the ground.** It was not read, so a winter start from them began on bare ground;
  only over the contiguous US an observed snow analysis (SNODAS) covered it. GDAS, AIGFS, AIGEFS and 20CRv3 starts take
  their sea ice too, which had run as open water. AIFS takes the GFS analysis's snow. Snow from the ECMWF feeds and
  AIFS is placed by height, so one glacier point no longer covers the valleys round it. NCEP's snow water, in HAFS and
  Earth-2 starts too, is doubled as in a GFS start and in WPS. A start without snow or sea ice says so.
- **The HRRR suite runs HRRR's snow scheme in RUC land from every start** (`ruc_snow = "wrf_45"`); only a start from
  HRRR had it. WRF 4.6.1's scheme, which it ran from other starts, cools a cell with thin melting snow too much. `woof
  domain`, `woof physics-catalog --into` and a `woof downscale` child write the setting. A stated value, other suites,
  imported namelists and files written before are kept, and `ruc_snow = "wrf_461"` brings the old scheme back. Mean
  absolute error of 2 m temperature at 18Z and 00Z, in 3 km cases of 19 Dec 2026 12Z: southern Quebec and Ontario from
  the IFS (62 stations) 1.60 and 4.36 F with no snow in the start, 1.43 and 4.29 with it, 1.25 and 3.29 with it and
  HRRR's scheme; southern Norway and Sweden from the IFS (49 stations) 2.29 and 1.74 F, then 2.76 and 2.25, then 2.53
  and 1.98. There the forecast with snow is still the worse one. From GFS in Norway and Sweden, HRRR's scheme took 3.90
  and 3.03 F to 3.20 and 2.41. The two starts from the IFS hold 79 and 77 percent of the observed snow cover, in place
  of 3 and none.
- CAM shortwave (`ra_sw_physics = 3`) gives cloud WRF's optics in every solar band, and evaluates the layers that could
  give one column thousands of W/m2 too much sunlight in double precision. Every forecast with it and cloud changes.
- The outer boundary lets the source's cloud and snow in, which changes runs near their edges: one 3 km domain got 10
  percent of HRRR's cloud water there, and now 60. `lbc_hydrometeor_envelope_km = 0` keeps the old boundary.
- RRFS starts carry RRFS's cloud water, cloud ice, rain, snow and graupel; they carried none.
- Implicit vertical advection (`zadvect_implicit = 1`, in the HRRR recipes) keeps the vapour it moves.
- After a health recovery the time step goes back up, in four steps after 30 minutes of model time. A recovered run
  held the halved step to its end.
- A run with a nest to be born (`spawn`, `--storm-nests`) follows its outer boundary; 2 m temperature was up to 1.5 K
  off after 23 minutes.
- An offline child of a fixed-step `woof run --met-em` or `woof go --met-em` is fed from a perimeter strip.
  `--parent-strip off` returns to the parent's frames.

Default forecasts that change, WOOF-HEX-A:

- GFS v17 (`gfs_v17`, experimental): the land overheats less in full sun (at 60 km, the 2 m warm error over north-east
  Brazil fell from 3.2 to 2.4 K), and the gravity-wave drag no longer depends on a mean over the whole mesh.
- `woof hex mesh-plan --global-mesh --run` from GFS, IFS, GEFS, ERA5 or ICON runs `gfs_v17`, as `woof hex global` does;
  it ran the convection-permitting suite.
- P3 and ISHMAEL on a region finer than 4 km run no convection scheme by default, as HRRR and RRFS do at 3 km.
  `--convection gf` runs it. Thompson, the default there, is unchanged by this.
- P3 gives ice from convection, starts and boundaries a particle number; it had made false 25 to 30 dBZ echo.
- **Starts from ECMWF fields** (IFS, ENS, the AIFS models, ERA5) on Noah land, and on the WOOF-ArWen route's Noah-MP,
  begin with soil as wet as ECMWF's. ECMWF's land model keeps its water in other soils, and the amount was copied, so
  the ground began too wet in most places. At 60 km from the IFS of 28 July 2026 00Z the top layer over the US Plains
  holds 0.104 on average in place of 0.16. The start's receipt names the conversion, and `--soil-remap off` keeps
  ECMWF's amounts. Starts from HRRR and RRFS are the same files as before.
- **The `hrrrv5` suite and the other RUC suites** start with more water in the ground from GFS, GEFS, ECMWF and every
  other source with four soil layers. The scaling that makes RUC's nine levels hold the source's water now counts all
  nine, where it counted the last alone, and the deep-soil temperature sits at 3 m, where it took the third layer's
  place. Water from ECMWF's land model is moved first to the soils RUC runs on. At 3 km over Iowa on 28 July 2026 12Z
  the top metre holds 173 mm from GFS in place of 129, and 197 mm from the IFS in place of 145. `--ruc-soil-step
  1d6e370e` on `woof hex init`, or `WOOF_HEX_RUC_SOIL_STEP=1d6e370e` for any start, runs the old scaling. Starts from
  HRRR and RRFS are unchanged. Mean absolute error of 3 km `hrrrv5` forecasts against stations, old scaling and new,
  one summer day in each of two regions: Iowa (28 July 2026, 15Z to 00Z, about 62 stations), from GFS 3.36 to 1.86 C in
  2 m temperature and 7.12 to 5.11 C in dew point, from the IFS 5.98 to 4.17 C and 6.16 to 4.14 C; eastern France (7
  July 2026, 09Z to 18Z, about 38 stations), from GFS 1.29 to 1.06 C and 4.33 to 3.07 C, from the IFS 3.69 to 2.13 C in
  dew point, with temperature and wind slightly worse, 1.23 to 1.45 C and 1.0 to 1.1 m/s. What remains: over Iowa
  forecasts from the IFS are 4 C too warm on average, and those from either start 4 to 5 C too dry in dew point; over
  eastern France those from the IFS are 1.5 to 1.6 C too cool at 15Z and 18Z.
- A start blended from HRRR or RRFS and GFS takes its lakes' surface temperature from GFS.
- The first frame's 2 m temperature and humidity are held to the range of the start's skin and lowest level.
- Generated meshes have no pinched cell edge, so a mesh built again differs a little from 1.2.9's.

Fixed, maps (`woof render`, `woof hex render` and the maps a forecast draws; the items on streamflow, on differences of
two runs and on `--list-products` are for `woof render`):

- Height lines at 925, 850 and 700 hPa are drawn every 3 dam, heavier than coasts and borders, and labelled in dam:
  every 1.5 dam on a map under 800 km on its shorter side, 0.75 under 350 km, and every 6 dam on a map over 4,500
  km. The map's size sets the interval, so every hour of a run has the same lines.
- A contour label with a decimal reads right: the line showed above the point, so 142.5 looked like 142:5.
- Wind barbs south of the equator have their feathers on the southern side, on maps, point soundings and meteograms.
- Isobars end at the map frame on a map drawn with `--bounds`.
- A `--bounds` map spaces its wind barbs by the grid cells it shows.
- The streamflow map (`--hydro on`) draws no channel lines across a lake. A lake of only a few grid cells keeps the
  line of the river that runs through it. Discharge and hydrographs are unchanged.
- The difference of two runs of a pressure or height map with wind (`mslp_10m_winds`, `500mb_height_winds`) is of
  the pressure or the height; it was of the wind speed under it.
- A difference map keeps its basemap where both runs are below the product's lowest level.
- A difference map's colour bar is pointed at an end that values lie past.
- A map of the difference of two runs takes its range and its title from the difference table at every output time. A
  frame between whole hours, such as 01:15, had a bar fitted to itself.
- The cells of a map drawn on the hex model's own mesh (`woof hex hillclimb edit`) have the colours of its colour bar;
  some were drawn in shades that are not on it.
- Maps drawn by variable name (`var:`) read in plain units: a surface pressure is in hPa, where it was labelled `1e3 Pa`,
  and values from 0.01 to 10,000 are no longer scaled.
- Layer-mean wind maps are drawn for `woof hex` regional forecasts, where they were left out.
- Pressure-level maps of a `woof hex` region leave the area outside the region blank.
- 10 m wind and each precipitation window have one colour scale on every map and run, and every hour of a `woof hex`
  run is drawn on one scale per map.
- Whole-globe maps of `woof hex` with blank low values (rain, snow, reflectivity) have the globe's edge.
- A `woof hex` map step that makes no progress for 10 minutes is stopped and its view named, and the other views go on.
- `woof hex` maps carry the credit line the licence of their start asks for.
- `woof render --list-products` reads a sample of columns: 2.3 s in place of 21.5 s for one 560 x 557 x 59 frame at
  3 km, with the same list.

Fixed, forecasts:

- **CAMMGMP (`mp_physics = 11`), Morrison with CESM aerosols (`40`) and NTU (`56`) no longer heat the air on every step
  under moist theta** (`use_theta_m = 1`). WOOF 1.2.9 and earlier handed them moist theta as dry theta and counted the
  difference as heating. On a 3 km Great Lakes start with no cloud the lowest level warmed 3.5 K in the first minute,
  with CAMMGMP and with NTU. Scheme 40 has the same fault by the code and by a one-column test; no forecast was run to
  measure it. **Forecasts made with any of the three and moist theta should be run again.** Moist theta is what `woof
  run --met-em`, `woof run --wrfinput` and `woof import-namelist` take from a WRF 4 namelist that leaves `use_theta_m`
  out, and what `use_theta_m = 1` sets. WOOF's named profiles, and a configuration without the key, are dry and were
  right.
- `woof-prepared-tree-forecast` refuses WOOF-ArWen+ (the fused fast paths, experimental) by name, as the other doors
  do. It turned them on and did not check the run against what those kernels hold (one domain, dry theta).
- Under `use_theta_m = 1` those releases also gave moist theta, about 3 K too warm at 10 g/kg of vapour, to radar latent
  heating and latent heat nudging (which also lost the step's vapour change), observation nudging
  (`obs_nudge_opt = 1`), surface analysis nudging (`grid_sfdda`), the `.TH` profiles of station output (`tslist`) and the
  surface temperature behind assimilated surface pressure. All take dry theta now, as WRF does.
- An analysis put into a forecast that carries moist theta (`woof run --wrfinput` with an analysis bundle and a WRF 4
  namelist) moves dry theta by the analysis's own increment, at once or over the window. Each g/kg of vapour it added
  had also cooled the air 0.48 K. Vapour perturbations of an ensemble member's start no longer move its temperature.
- The mean sea-level pressure of `mean_diag` and the `T` and `THM` of trajectories add the run's own base temperature.
  They took it as 300 K, which it is only on a start from a WRF input file.
- `woof downscale` takes `--lake-state` and `--lake-state-path`, as `woof run` and `woof go` do. `--restart` no longer
  fetches a lake analysis.
- `woof hex regional`, `country`, `global` and `mesh-plan --generate` fetch the geography their mesh reads where the
  machine has none, and say how large it is first (about 2.6 GB to download, 29 GB unpacked). They stopped until
  `woof fetch-geog --datasets mesh` had been run.
- `woof go` fetches the geography its configuration reads where the machine has none, and says how large it is first.
  It stopped until `woof fetch-geog --config` had been run. `woof check` and `woof go --dry-run` download nothing and
  say what the run would fetch; `woof check` exits 0 there in place of 6. `WOOF_GEOG_FETCH=off` keeps the stop, here
  and for `woof hex`, and a folder named by the user is never written to. `woof run`, `woof downscale` and ensembles
  still stop without it, and now name the one command that fetches what they lack.
- `woof hex` checks a start's options before its first download. A blended start without `--vertical-spec` had fetched
  1.4 GB before it said so.
- `woof hex` downloads try again after a passing network fault.
- `woof hex swath plan` and `cycle` end a storm's track where the storm is lost. A storm lost early could take
  another one far away hours later, with its swath across the gap.
- A `woof hex` region started from ERA5 reads its boundary hours around the region: 33 MB an hour in place of 2.3 GB on
  disk, with the same values. The download is not smaller.
- SSiB (`sf_surface_physics = 8`) prepares and runs: preparation stopped with `KeyError: 'wrf_reference'`, and a run
  stopped where the lowest model level lies inside the forest canopy. Strict numerics keeps WRF's arithmetic there.
- Kessler microphysics (`mp_physics = 1`) runs with `solar_diagnostics = 1`.
- `[tiles]` claims the host memory its suite holds. Suites that hold more than the one figure used before prepared
  their whole start and then stopped ("store needs 1.18 GiB but budget_bytes is 1.14 GiB"): P3 with RUC and a cumulus
  scheme, and MYJ with Kain-Fritsch, at 294 x 296 x 49, and on larger domains others, among them Morrison and NSSL with
  Kain-Fritsch.
- `woof run --met-em` and `--wrfinput` refuse tiles the machine's memory cannot hold before they prepare anything, with
  the sizes.
- `[tiles]` runs Betts-Miller-Janjic (`cu_physics = 2`); such a run stopped at its first tile.
- CAMMGMP (`mp_physics = 11`) and UW shallow convection (`shcu_physics = 2`) read the selected boundary layer's own
  turbulence. With GBM (`bl_pbl_physics = 12`) they stopped at the first step, and with QNSE (4) and K-epsilon (17) they
  read zero.
- Pleim-Xiu land (`sf_surface_physics = 7`) from a forcing source or met_em files is refused before the download, with
  the way to run it. It starts only from a WRF input file; the other starts stopped in preparation.
- `woof go` accepts the named profiles with Grell-Devenyi cumulus, aerosol-aware Morrison (`mp_physics = 40`) and
  Thompson graupel-hail (`mp_physics = 38`); preparation refused them.
- `use_theta_m = 1` and `do_avgflx_em = 1` (experimental, opt-in) run with `source = "hrrr"`.
- A run with lakes (`sf_lake_physics = 1`) repeats word for word; two identical runs could part when snow on a lake
  grew a new layer.
- `woof domain` with thin layers writes implicit vertical advection where a strong updraft would cross more than 1.3
  layers in a step. Default 49-level files do not change.
- A nested `woof sim` no longer waits for its progress file: a 12 h, 12 km and 3 km run spent 248 s in its forecast
  loop against 320 s, with the same output (one case on a 32 GB compute 12.0 card).
- `woof suite run` starts forecasts; its plans named commands that a WOOF installation does not have.
- The adjoint of the `gfs_v17` suite (experimental, opt-in) no longer reads and hashes all its sources at every call.
  Results do not change.
- `woof go` and `woof check` read a `[hydro]` table in the forecast configuration: `enabled = true` couples hydrology
  as `--hydro on` does. They refused the table.
- A 60 km `gfs_v17` globe runs on one 32 GB card that nothing else uses; 1.2.9 refused it.

New, experimental, opt-in:

- `--quivers` and `--curved-quivers` on `woof render`, `woof hex render` and `woof hex products` draw the wind as
  arrows scaled by speed, straight or bent along the flow, with a key; `--quiver-reference KT` sets the key's speed. An
  arrow that would touch another is left out. A render theme can ask for them with
  `"wind": {"arrows": "curved-quivers"}`.
- `woof hex hillclimb`: edits of a forecast's start or physics, each drawn beside the unedited run, and `investigate`,
  which plans and runs a question about a finished forecast. It plans the questions that have run from start to finish:
  what caused this low or this rain, would another start have caught this low, and a forecast of a low. Any other is
  refused while it is planned, with the reason and, where there is one, a command that works; `woof hex hillclimb
  investigate templates` prints both lists. A "what caused this" answer gives the share of the run's error that its
  edits moved, and names no cause. On the one case run, a low 10.9 hPa too deep, the share was 8 percent.
- `investigate`, `sensitivity` and `param-grad` with `gfs_v17` offer the gradient windows that were run, all at 120 km on
  a 32 GB card: pressure and water vapour over 3 h and temperature over 24 minutes for `sensitivity`, pressure over 1 h,
  temperature and water vapour over 24 minutes for `param-grad`, and shorter ones. Any other is refused before card time,
  with the longest that was run, and so is a "what caused this" question about temperature. The table is in
  `components/hex/docs/hillclimb-investigate.md`.
- `woof hex sensitivity --suite gfs_v17` gives each field its own verdict. A field that passed is written to
  `sensitivity.nc`, and one that could not be judged to `sensitivity.UNCHECKED.nc`.
- WeatherNext 2 starts for `woof hex` (`--source earth2-weathernext2` and four siblings), the two GraphCast starts, and
  `gfs_v17` from a start an AI model made. `--earth2-input DIR` starts from a forecast that is already on disk.
- `vinterp_ground_floor` keeps source levels below the ground out of the start and the boundaries of model levels above
  it, on sources on pressure levels.

Also fixed:

- `woof doctor` checks `numcodecs` by import, and `woof-rda doctor` checks `eccodes` and reports the `torch` extra.
- A download held by NOMADS's rate limit says so, with the minutes left; the hold was silent.
- The note on products that drew no picture gives the reasons in the terminal; it stopped at "Why:".
- WOOF-RDA's radar receipt names the wind that velocities were unfolded against, and an HRRR wind that could not be
  read is reported in one line.
- Geography comes from the mirror, with the same checksums, when NCAR's server refuses a file; the fetch stopped.
- The coupled-ocean pages give an install that works: `gpuwm-hex[ocean]` in an environment of its own, because
  `recast-woof` cannot share one with `gpuwm-global`.
- The source package holds `docs/rda.md`.

## 1.2.9 (2026-12-19)

WOOF 1.2.9 is a patch release on 1.2.8. `recast-woof` and `recast-woof-data`
move to 1.2.9 with it and change in nothing but their version: the same
engines (gpuwm 3.0.14, gpuwm-hex 0.7.6) and the same forecasts.
WOOF-RDA adds 4D-Var with a PyTorch weather model (experimental, opt-in,
the new `torch` extra); its global ingest leaves out the temperatures of
stuck aircraft sensors; and at a card budget of 64 GiB or more the global
driver makes its tape arena beside the physics reverse it measured (not yet
run on the 15 km globe; the default budget stays at most 60 GiB).

- New, experimental, opt-in: `woof rda torch-4dvar` runs WOOF-RDA's global 4D-Var with a PyTorch weather model as
  the forecast model, its own torch backward as the adjoint, and RDA's observations, error model, balanced B and
  L-BFGS on the model's grid and levels; `woof rda torch-frames` writes start frames on the model's grid from the
  public ARCO-ERA5 store and `woof rda torch-maps` draws a run. It needs the new `torch` extra
  (`pip install "recast-woof-rda[torch,gpu]"`: torch, transformers 5.26 or later, safetensors, xarray, zarr,
  gcsfs); without it no module imports torch and every other command is unchanged. WeatherNext 2 (Hugging Face
  Transformers) is two rows of a model table (`weathernext2-mini`, 1 degree; `weathernext2`, 0.25 degree); another
  model enters as a row, or from Python as `CallableModel(step, schema)`; only WeatherNext 2 has been run on real
  cases. WeatherNext 2 at 0.25 degree on one 96 GB card, 6 h window 09-15Z, 9 iterations, 17.6 min a window with
  its gradient check: withheld surface pressure RMS 126.6 -> 123.1 Pa and 2 m temperature 1.76 -> 1.46 K on
  2025-01-06, 119.0 -> 106.5 Pa and 1.67 -> 1.51 K on 2023-03-31; 25 and 24 of 31 withheld rows better; the
  gradient check passes and the gradient repeats bit for bit. Those runs read the surface pressure with the rule
  the next bullet replaces, and kept the aircraft temperatures the ingest now leaves out. The global solver takes
  an adapter's own state conversions (optional; the MPAS path is unchanged). Tests: `tests/test_torch_4dvar.py`.
- `torch-4dvar` reads the surface pressure with the lapse inside the layer, a change made after the runs above. They
  read it where the model's geopotential profile meets its orography with log pressure linear in height between the
  levels either side, which leaves out the lapse inside the layer (64.5 Pa low at 2,000 m, between the 850 and 700
  hPa levels, in a constant-lapse atmosphere); their stations above 1,500 m kept a surface-pressure O-B bias of +71
  Pa (+71.5 and +70.9 Pa, 952 and 989 withheld reports). The read is now the hypsometric equation from each of the
  two levels to the ground, with the layer's mean virtual temperature, weighted by where the ground sits between
  them: within 0.2 Pa of a constant-lapse atmosphere, exact for an isothermal one, and continuous in the ground
  height and the state. With ERA5 (2025-01-06 12Z, 0.25 degree, its 13 levels) as the background, stations above
  1,500 m within 500 m of its ground have O-B +54.6 Pa through the old read, +14.4 Pa through the new and +5.7 Pa
  with ERA5's own surface pressure; the old read was 41 to 63 Pa below ERA5's own surface pressure over ground above
  1,500 m on 2025-01-06 and 2023-03-31 12Z. The 1 degree model, run with both reads on 2025-01-06 and 2023-03-31
  (O-B of withheld stations): above 1,500 m (788 and 833 reports) +15.2 and +23.4 Pa through the old read, -21.0 and
  -22.8 through the new; at or below 500 m -32.4 and -29.2 through the old, -35.9 and -33.6 through the new. The
  high stations' bias against the low ones falls from 47.5 and 52.7 Pa to 14.8 and 10.7; the RMS over all stations
  is 134.1 and 123.0 Pa through the old read, 135.1 and 124.5 through the new. The 0.25 degree runs above have not
  been repeated. The MPAS path reads its own surface pressure and is unchanged. Test:
  `tests/test_torch_surface_pressure.py`.
- `global_4dvar` at `--max-vram-gib` 64 or more: the tape arena keeps room for the physics reverse it has measured
  (the known issue of 1.2.8). The 15 km globe has not been run with this arena, so the default budget is 1.2.8's:
  each rank's share of its card less 1 GiB, at most 60, below the arena's threshold. The arena's plan kept free the
  dynamics step's scratch, 4.2 GiB per 100,000 cells. The TEMPO reverse takes 6.4 GiB per 100,000 cells at 55 levels
  (120 km globe at a 90 s step, 18 Dec 2026), and the first reverse step leaves 1.1 GiB per 100,000 cells more in
  use. On the 15 km globe with one rank on each 96 GB card, at a 94 GiB budget the 52 GiB arena left 21.5 GiB beside
  it; the first steps' TEMPO reverse fitted and a later one ran out of card memory. The engine now measures what
  each physics reverse stage (TEMPO; land, boundary layer and radiation) takes on the card above its entry, and the
  arena is made after the first whole reverse step, beside the larger of the step scratch and 1.15 times that
  measure, with the live state that step leaves counted as in use. The first reverse step keeps its tape in the
  card's pool and host memory, as a run without an arena does. A run whose budget is below 64 GiB makes no arena and
  is unchanged, and the regional `4dvar` engine keeps 1.2.8's arena. Tests: `tests/test_arena_physics_reverse.py`
  (on the card: the TEMPO reverse alone at 55 levels takes 4.5 GiB per 100,000 columns, more than the step scratch;
  a stage of 1.5 times the step scratch runs out of card memory beside an arena sized as 1.2.8 sized it, and runs
  beside the arena made after the measured first step).
- The global ingest (`global_4dvar` and `torch-4dvar`) leaves out the temperatures of stuck aircraft sensors (a
  1.2.8 defect). The GDAS aircraft dumps carry no NCEP quality mark on most reports, and 1.2.8 kept every
  temperature they hold. On 2025-01-06 09-15Z, 34 aircraft reported 267-276 K wherever they flew, from 1,019 to 206
  hPa (an independent walk of the dump reads the same values), and 5,727 aircraft temperatures above 300 hPa were
  warmer than 260 K. The ingest now leaves out all the temperatures of an aircraft whose temperatures span less than
  a quarter of the standard atmosphere's change across the pressures it reported at (5 reports and 20 K of change at
  least), or of one with at least 3, and a fifth, of its temperatures outside gross limits (departures from the
  standard atmosphere of -50 to +30 K above 700 hPa and -90 to +45 K below), and any single temperature outside
  those limits. Their winds are kept. 2025-01-06 09-15Z: 34 aircraft and 7,176 temperatures left out, and 2 single
  temperatures; no aircraft temperature above 300 hPa warmer than 260 K is left, and the aircraft left depart from
  the standard atmosphere above 400 hPa by -19.0 to +21.5 K. 2023-03-31 09-15Z (the pre-flight's cycle): nothing
  changes. The manifest counts them under `aircraft_temperature_screen`. Test:
  `tests/test_aircraft_temperature_screen.py` (with the 2025-01-06 files: 5,727 warm temperatures on the 1.2.8
  ingest, none now).

## 1.2.8 (2026-12-18)

WOOF 1.2.8 is a patch release on 1.2.7. `recast-woof` and `recast-woof-data`
move to 1.2.8 with it and change in nothing but their version: the same
engines (gpuwm 3.0.14, gpuwm-hex 0.7.6) and the same forecasts.
WOOF-RDA analyses change: the global ingest reads the GDAS aircraft dumps
(22,164 aircraft records for 2023-03-31 12:00-13:00Z where 1.2.7 kept 558);
the global cost leaves out upper-air winds far from the background and,
with one step, counts each observation once; one failed rank stops every
rank; the tape arena is sized against the card; the tape can go to disk,
and a host short of memory is named before it runs out; the dynamics
reverse of both engines is cut further, word for word (the storm stage
361.1 s on the release box, the same analysis as 1.2.7).

Scope of the figures below, unless a bullet says otherwise: the release
box, 8 x 96 GB cards, single-precision (FP32) arithmetic with fast
numerics, the 1.2.8 wheels; the global runs start from the GFS analysis of
31 Mar 2023 12Z with the GDAS observations of 12:00 to 13:00Z.

Fixed (in the WOOF-RDA distribution, `recast-woof-rda`):

- `global_4dvar` observations, aircraft: the ingest
  (`python -m woof_rda.engines.global_4dvar.obs_ingest`) read aircraft from the GDAS prepBUFR in `--raw-dir` only.
  The public, non-restricted prepBUFR (`prepbufr.gdas.*.nr`, NCAR ds337.0) carries no AIRCAR message (MDCRS ACARS)
  at all, and AIRCFT only (AMDAR, AIREP, PIREP): 4,543 aircraft reports in the whole 2023-03-31 12Z file, of which
  558 were kept for 12:00-13:00Z. The ingest now also reads the GDAS aircraft dumps it finds in the raw folder
  (`gdas.aircar.tHHz.YYYYMMDD.bufr` and `gdas.aircft.tHHz.YYYYMMDD.bufr` from NCAR ds351.0
  `gdasupaobs.YYYYMMDD.tar.gz`, or the operational `gdas.tHHz.aircar.tm00.bufr_d`): every NC004 message type the
  dump's tables define, one record a report that has a pressure (reported, or from its pressure altitude by the ICAO
  standard atmosphere) and a temperature or a wind whose quality mark is 0 to 3, under the range checks of the
  prepBUFR reports; a wind reported with direction 0 and a speed is no wind (WMO code table 0 11 001: 0 is
  calm), in the dumps and in the prepBUFR aircraft alike. A report carried twice (the prepBUFR AIRCFT and the dump's
  AMDAR, or one AMDAR in its alphanumeric and BUFR forms) is kept once, the first record taking the temperature or
  wind it lacks from its twin: two records within 60 s, 0.02 degrees, 3 hPa, 0.5 K and 2 m/s are one report. For
  2023-03-31 12:00-13:00Z the ingest keeps 22,164 aircraft records (17,797 MDCRS ACARS reports among them; 940
  twins merged), against 558; for 2025-01-05 23:00Z to 2025-01-06 01:00Z, 60,643 against 599. The manifest lists each
  dump's reports by type, those in the window, those kept and their quality marks, and the citation ds351.0's
  CC BY 4.0 licence asks for (https://doi.org/10.5065/39C5-Z211). ds351.0 holds both dumps for
  every day from 1 Dec 2024 to 30 Nov 2025 but 30 Sep 2025. Test: `tests/test_global_aircraft_dumps.py` (with the
  files, `WOOF_RDA_TEST_AIRCRAFT_DUMP` and `WOOF_RDA_TEST_PREPBUFR`: the reports of each message type read from the
  messages' Sections 1 and 3 alone, and a Python walk of Section 4 for a sample of messages, against the decoder;
  without them: the standard atmosphere, the choice of files, the removal and merging of twins).

  The global 4D-Var results stated for 1.2.7 and earlier used the non-restricted prepBUFR alone: their aircraft
  term holds about 550 to 800 reports an hour, where GDAS assimilates tens of thousands.
- `global_4dvar`: an upper-air wind (radiosonde, aircraft, satellite) whose vector differs from the background's by
  more than 25 m/s is left out of the cost, both components; only the surface pressure and temperature had a
  background check. Airline AIREP winds south of the equator with their direction mirrored (180 - d; 2025-01-06
  09-13Z, 0-9S 143-148W: four flights, 50-110 m/s from the neighbouring ACARS winds) reached the cost marked "good"
  by NCEP's prepBUFR, and Huber VarQC bounded their pull without removing it. `--upper-wind-gross-ms` sets the
  threshold (0 turns the check off); the receipt names it, and each family's `n` on the `[obs0]` lines counts what
  the cost kept. On the 120 km globe (2023-03-31 12Z, the aircraft dumps in) it left out 14 radiosonde and 2
  aircraft wind values of 58,308 and 49,706. Test: `tests/test_global_upper_wind_gross.py`.
- `global_4dvar` and the multi-card `4dvar`: one failed rank stops every rank (the known issue of 1.2.7). The
  drivers joined their rank processes one after another; when a rank stopped with an error, the others waited for
  it at their next halo exchange and the driver waited for ever (15 km globe at `--max-vram-gib 84`, 17 Dec 2026:
  three ranks out of card memory, five holding their cards at 0 % until ended by hand). The driver now waits on
  every rank at once: the first failure, an error or a non-zero exit, raises a shared stop flag; ranks still
  running 10 s later get SIGTERM, and SIGKILL 10 s after that; the driver raises `RankFailure` naming the rank
  that failed first, its error type and first line, and the ranks it stopped. Ranks end with their driver, so a
  driver ended from outside leaves no rank holding a card. On the release box, when the 15 km globe ran out of card
  memory at a 94 GiB budget (Known issue), rank 5 failed first, the driver ended the other seven 24 s later, no rank
  process was left and every card was back at 0 MiB. Test: `tests/test_rank_stop.py`.
- `global_4dvar` and `4dvar`: the adjoint's tape arena is sized against the card. At a card budget of 64 GiB or
  more it took min(52, 0.65 x budget) GiB and up to 4 GiB of unpack scratch whatever the card held already, and on
  the 15 km globe (eight 96 GB cards) every rank at `--max-vram-gib 92` ran out of card memory launching the TEMPO
  rain-sedimentation reverse, about 4 GiB short. The arena is now made when the first snapshot asks for it: the
  per-thread stack of the largest reverse kernel is reserved first (tangent-linear kernels left out; 5.4 GiB on a
  96 GB card), then everything in use, the step scratch, the unpack scratch and 1 GiB are kept free, and ranks
  sharing a card keep room for each other's stack and scratch; an engine with an arena keeps the stack it was sized
  beside through the dynamics tape. Room for the TEMPO reverse stack is made from the memory pool's cached blocks
  before its launch, and a budget larger than the card counts as the card. Less than 1 GiB left: no arena, the tape
  goes to the pool and host memory. One line a rank prints the figures; the global receipt carries rank 0's. The
  storm window at a 90 GiB budget (a 52 GiB arena) ran on one 96 GB card. The global driver's default budget is each
  rank's share of its card less 1 GiB, at most 60 GiB, below the arena (Known issue). Tests:
  `tests/test_tape_arena_room.py`, `tests/test_global_default_budget.py`, `tests/test_global_driver_starts.py`.
- `global_4dvar`: with `--n-steps 1` the driver's default observation slots were 0, 0 and 1; slot 0 had two
  observation operators and its observations were counted twice. On the 120 km globe (2023-03-31 12Z, one step)
  the radiosonde term held 114,960 values against 58,294 now, and the first cost was 138,425 against 84,647. Each
  slot is now taken once. Test: `tests/test_global_driver_starts.py`.
- `global_4dvar`, `4dvar` (multi-card) and `fast`: card memory read for a card named by its UUID. With
  `CUDA_VISIBLE_DEVICES` set to card UUIDs (as some card schedulers set it) the card monitors matched
  `nvidia-smi`'s answer by index alone and found nothing: the global receipt said 0 GiB for a card holding
  24,994 MiB, and the `fast` engine's memory check would have refused a card it could not find. The cards are now
  matched by index or UUID. Test: `tests/test_global_driver_starts.py`.
- `global_4dvar` and `4dvar`: the tape that leaves the card went to pinned host memory with no other place and no
  check. The 60 km globe at its start, two ranks on one 32 GB card, needed 77,298 MiB of host memory beside
  24,994 MiB on the card (2025-02-15 00Z), more than a 62 GB host has, with nothing to stop it by name. The engine now
  reads the memory the host has left (and the process's memory cgroup, v2 or v1, its page cache counted as free and
  its shared memory not) once per GiB the tape sends it, and stops with `InsufficientHostMemoryError` before less
  than 4 GiB would be left, naming what was sent and what is left; the global driver's `RankFailure` names it. On
  the release box the 60 km globe (two ranks on one card, two steps, 13 GiB a rank) in a 40 GiB memory scope stopped
  so after 7.4 GiB of tape, and ran to the end with no scope (49.6 GiB of host memory). `--tape-spill-dir DIR` (global driver) or
  `WOOF_RDA_TAPE_SPILL_DIR=DIR` (either engine) puts the snapshots of 4 MiB and more that leave the card in files
  in a private folder under DIR instead, read back through a read-only memory map; a step's files are removed
  once its reverse is done, and the folder at the end. On the 120 km globe (six steps, `--max-vram-gib 2.5`) the
  cost and the gradient were the same bit for bit from host memory and from disk; the folder peaked at 5.4 GB and
  the adjoint took 46 s from disk against 8 s from host memory. Test: `tests/test_global_driver_starts.py`.

Changed (in the WOOF-RDA distribution, `recast-woof-rda`):

- `4dvar` and `global_4dvar`: the dynamics reverse is cut further, word for word. The acoustic column's four
  reverse kernels run as one launch (`WOOF_RDA_DYN_COL_CHAIN`), the new gradient is formed in one pass in place of
  a fill and an add (`WOOF_RDA_DYN_GRAD_ONE_PASS`), the acoustic `ru` reverse adopts its average's cotangent as
  its own buffer and forms the cell term once (`WOOF_RDA_DYN_RU_RAVG_ADOPT`, `WOOF_RDA_DYN_RU_CELL_EFF`), and the
  damping's pass-through is no longer copied (`WOOF_RDA_DYN_DAMP_P0`). Each is on by default; `=0` turns one off
  and `WOOF_RDA_DYN_EXACT=0` all. On the storm window (129,042 columns, four steps, one 32 GB card) the four
  cuts after the column launch took the dynamics reverse from 1465.8 to 1445.0 ms, and the reverse's products
  were the same bit for bit with them on and off. On the release box, three storm-window runs at once on three
  96 GB cards and nothing else: the storm stage took 361.1 s, against 393.7 s with `WOOF_RDA_DYN_EXACT=0` (which
  also turns off the two exact cuts of 1.2.7), the analysis the same in all 156 variables as 1.2.7's; 1.2.7 from
  PyPI beside them took 26.7 to 30.0 s for each iteration's adjoint, 1.2.8 25.8 to 26.1 s. Tests:
  `tests/test_acoustic_column_chain_gpu.py`,
  `tests/test_acoustic_ru_reverse_cuts_gpu.py`, `tests/test_grad_one_pass_gpu.py`.

Known issue:

- `global_4dvar`: at a budget of 64 GiB or more (the tape arena) the 15 km globe with one rank on each 96 GB card
  still runs out of card memory in the TEMPO reverse of the first adjoint (at 94 GiB, a 52 GiB arena: the reverse
  needs more than the 14.1 GiB of step scratch the arena leaves). The default stays below it. At the default of
  60 GiB, with the 1.2.8 observations (the aircraft dumps in), the 15 km globe (2,621,442 cells, eight ranks) ran a
  15-minute window of 10 steps of 90 s: nine iterations lowered the cost from 66,206.7 to 56,725.2 (-14.32 %),
  centred checks of 0.99920, 0.99910 and 0.99952 at steps 1e-3, 3e-4 and 1e-4, card peaks of 63.4 to 64.7 GiB,
  701.3 GiB of host memory, 883 s.

Added (in the WOOF-RDA distribution, `recast-woof-rda`), experimental and opt-in:

- `woof rda sharp-acars --t0 T --window-min 15 --out-dir AUX`: aircraft ascent and descent soundings from the
  University of Oklahoma SHARP archive (https://sharp.weather.ou.edu/soundings/acars/, text soundings of about 40
  North American airports an hour since 2019) into the regional 4dvar engine's aircraft file (`acars_sharp_*.npz`
  and a JSON record of the files read), each level at its airport (OurAirports positions, Public Domain, shipped as
  `woof_rda/obs/na_airports_ourairports.json`). The site states no terms of use and the reports are airline data,
  which NCEP restricts for 48 hours after observation: the command is for research and verification, refuses a
  window less than 48 hours old, and nothing fetches from it unless asked. The 4dvar engine reads an `acars_*.npz` in
  `--aux-obs-dir` beside the VAD winds (both routes), and the receipt names it (`aircraft_profiles`); a recipe's
  `aircraft_profiles: false` leaves it out. 2026-12-10 04:15-04:30Z: 57 soundings, 1,342 levels, 96 in the analysis
  window; 2025-07-15 21:15-21:30Z: 106, 2,607 and 294. Test: `tests/test_sharp_acars.py`.
- `WOOF_RDA_AD_ACOUSTIC_SUBSTEPS=N`, not exact: the adjoint records and reverses each dynamics step with N
  acoustic substeps a Runge-Kutta stage instead of the forecast's own count. The forecast, the cost and the
  trajectory are unchanged; each reversed step starts from the trajectory's own state, but the gradient is that of
  a step with fewer, longer acoustic substeps. Storm window (129,042 columns, four steps, one 32 GB card): N=2
  took the adjoint from 2.836 to 2.543 s, with relative L2 gradient differences of 0.019 (density), 0.029 (u),
  0.12 (w), 0.37 (theta), 0.006 (scalars) and 0.70 (skin and soil temperature). The receipt and the log name it
  (`fast_adjoint`). Refused under a linked authority ruler.
- `WOOF_RDA_AD_FREEZE_FCT=1`, not exact: the reverse holds the whole transport limiter along the trajectory, its
  scale factors as well as its bounds. With the bounds already held (the default since 1.2.6) it saves little:
  storm window, four steps, adjoint 2.836 to 2.810 s, gradient moved 0.16 to 0.44 relative by field.
  Test: `tests/test_fast_adjoint_switches.py`.

## 1.2.7 (2026-12-17)

WOOF 1.2.7 is a patch release on 1.2.6. `recast-woof` and `recast-woof-data`
move to 1.2.7 with it: the same engines (gpuwm 3.0.14, gpuwm-hex 0.7.6) and
the same forecasts; `recast-woof` changes only in reading a hex work folder
that was moved after its stages ran, and in holding CuPy below 14.3.
WOOF-RDA analyses change: the gradient its solvers follow, regional and
global, now repeats bit for bit from run to run, a dynamics step's reverse
tape is kept in one window where it fits, a gradient check no longer passes
on a difference of zero, a `4dvar` cycle on the folder `woof rda build-obs`
writes now analyses that folder's radar and surface stations, and a plain
run of the global driver on the 15 km globe no longer runs out of card
memory.

Scope of the figures below: single-precision (FP32) arithmetic on the card
with fast numerics, the defaults. The release's own wheels were run on
96 GB cards, two runs a case: the summer storm window of 1.2.5 (129,042
cells, one card, `--max-vram-gib 27.8`), the 540 km Georgia case of 1.2.5
(148,296 cells; one card, and the analysis split over one and two cards),
the 60 km globe (163,842 cells, two ranks on one card) and the 15 km globe
(2,621,442 cells, eight ranks on eight cards); both globes start from the
GFS analysis of 31 Mar 2023 12Z with GDAS observations of 12:00 to 13:00Z.
Figures for the tape and the stage-a reverse below were measured on one
96 GB card before the repeat fix was folded, against 1.2.6 on the same card.

Fixed (in the WOOF-RDA distribution, `recast-woof-rda`, unless named):

- Packaging (`recast-woof` and `recast-woof-rda`): the CuPy of the `gpu`,
  `gpu-cu12` and `gpu-cu13` extras is held below 14.3 (`>=14.0,<14.3`).
  CuPy 14.3.0, released on 17 Dec 2026, removed
  `cupy.cuda.compiler._get_cupy_cache_key`, which recast-woof's kernel
  cache keys read. A fresh `recast-woof[gpu,rda]` install resolved it, and
  `woof hex doctor` then reported the prebuilt kernel pack not loaded ("no
  CUDA compiler loaded here"). With the bound, a fresh install resolves
  CuPy 14.2.0, the version every run below used.
- `4dvar` engine: the gradient repeats bit for bit. Before, the reverse's
  scatter-adds summed with float atomics in the order the card's threads
  finished: the radar and upper-air interpolation, the boundary layer's
  edge momentum, the wind and density transposes, the coarse
  background-error transposes, and the station, humidity, ABI and GLM
  operators. Two runs with the same code and input had the same first cost
  and different gradients, and the minimiser then took different paths. On
  the storm window, two runs of 1.2.6 ended at a final cost of 6,417,153.1
  and 6,957,824.5 (8.4 % apart); the first difference was in the radar
  observation adjoint (relative 4.5e-8), and the reverse of the surface,
  boundary layer and radiation raised it to 2.6e-6 within one step.

  Each target now sums its sources in one fixed order: one thread a
  target, its sources in ascending order, the order built once from the
  static index tables (`woof_rda/engines/det_scatter.py`). There is no
  switch. Three storm-stage runs on the storm window (two given the card
  by `--gpu N`, one by `CUDA_VISIBLE_DEVICES`) gave the same ten gradients
  word for word, the same final cost (6,438,588.9) and the same analysis
  in all 156 variables; the stage took 368.3 and 371.8 s with the card to
  itself, 0 snapshots to host memory. The analysis split over cards
  repeats as well: on the Georgia case, two runs with two ranks on one
  card and two with one rank on each of two cards gave the same 18
  gradients (9 evaluations, 2 ranks) word for word in all four, and the
  same analysis in all 156 variables (whole runs with the control
  forecast: 1,356 s with both ranks on one card, 53-55 GiB; 822 and 827 s
  on two cards, 26-27 GiB a card). The adjoint still matches centred
  differences (`check_inner_physics_gpu.py`, `check_fast_window_gpu.py`,
  the observation and column derivative tests of ADJOINT.md). Test:
  `tests/test_repeatable_gradient_gpu.py` (each changed transpose twice on
  the same input must give the same bits, and stays the transpose of its
  forward).

  Not covered: with `WOOF_ZERO_ATOMIC_GATHER=0` (not the default) the
  dynamics reverse goes back to its atomic scatters and the gradient does
  not repeat (two split analyses run that way differed from the first
  gradient on).
- `global_4dvar`: the global driver's gradient repeats bit for bit. Its
  reverse still added with float atomics (`cupyx.scatter_add`) in the
  order the card's threads arrived: the observation operators'
  interpolation transposes, the state map's wind and density transposes,
  and the control transform's edge and node transposes; the node
  gradients were card sparse products, whose summation order is not
  fixed. On the 60 km globe, two runs of the code before this fix from one
  build and input had the same first cost (70,960.2) and ended at
  58,218.8 and 58,185.6. Every one of these sums now runs in one fixed
  order through `woof_rda/engines/det_scatter.py` (`FixedTranspose`,
  `edge_sides_transpose`, `csr_rows_transpose`); there is no switch. From the 1.2.7
  wheels, two runs on the 60 km globe (two ranks on one 96 GB card, 10
  steps of 360 s, nine iterations) gave the same 9 gradient digests, the
  same costs (final 58,202.0, down 18.0 %) and the same analysis in all
  156 variables; the iterations took 148.0 and 146.8 s (156 s each for the
  code before the fix on the same machine), at a card peak of 41.8 GiB
  and 25 GiB of host memory, and the centred checks gave 0.870, 0.611
  and 0.752 at steps of 1e-3, 3e-4 and 1e-4 in both.
  The fixed order changes a gradient by round-off: along the gradient
  checks' directions the adjoint's prediction is the same as before to
  seven digits. The driver prints the exact cost (`J_exact=`) and a digest
  of every gradient (`g_sha=`, the first 16 hex digits of the sha256 of
  its float64 words) on its iteration lines and keeps them in the receipt
  (`J_exact` and `grad_sha` in each history entry, `J_final_exact`), so
  two runs compare from their own output. Tests:
  `tests/test_global_repeatable.py` (no card: no float atomic or card
  sparse product is left on the global gradient path; the digest) and
  `tests/test_global_repeatable_gpu.py` (each changed transpose twice on
  the same input gives the same bits, and stays the transpose of its
  forward).
- `global_4dvar`: the driver's default card budget (`--max-vram-gib`)
  was 92 GiB a rank. At 64 GiB or more the adjoint engine preallocates a
  tape arena, and a run whose ranks exchange halos tapes each step whole,
  so the arena left no room for the step scratch and the microphysics
  reverse's kernel stack: a plain run of the 15 km globe on eight 96 GB
  cards stopped out of card memory at the first adjoint, as did one at
  84 GiB. The default is now 60 GiB, below the arena; the tape goes to
  host memory past it. From the 1.2.7 wheels with no `--max-vram-gib`,
  the 15 km globe (eight ranks on eight 96 GB cards, a 15-minute window of
  10 steps of 90 s) passed its first adjoint at card peaks of 61.6 to
  64.7 GiB and 676 GiB of host memory: the one-sided check gave 0.982 and
  the centred checks 0.99979, 0.99971 and 0.99984 at steps of 1e-3, 3e-4
  and 1e-4. Two full runs at 60 GiB (nine iterations; measured before the
  global repeat fix above was folded) lowered the cost from 65,592.6 to
  55,918.4 and 55,915.1 (-14.75 %) in 466 and 469 s of iterations (823 s
  each with the checks), with centred checks of 0.9997, 0.9994 and 1.0009,
  and 0.9997, 0.9991 and 0.9995. Budgets of 64 GiB or more still stop at
  this shape; the arena's sizing is planned for 1.2.8. Test:
  `tests/test_global_default_budget.py`.
- Difference checks: a centred difference of exactly zero (the cost the
  same on both sides of the step) counted as agreement with an adjoint of
  zero at relative error 0. It now judges nothing. Each check reports how
  many points it judged and how many it did not, and a check that judged
  none fails (`woof_rda.engines.fdcheck`; the solvers' direction checks,
  the reflectivity and trajectory self-tests, the global driver's checks
  and their tests).
- `4dvar` engine, surface stations: the analysis read stations only from
  `surface_dense_*.npz` in `--aux-obs-dir`, which no command here writes,
  so a cycle on the folder `woof rda build-obs` writes analysed radar
  alone while its `status.json` counted the stations as used. Both routes
  (one card, and the analysis split over cards) now read the training
  stations build-obs wrote (never the stations it holds back) when the aux
  folder has no dense-surface file. `status.json` counts the stations the
  analysis read, and `cycle_receipt.json` names the file, the stations
  each time slot used and, at the analysis time, the stations minus the
  background against the stations minus the analysis for 2 m temperature
  and humidity and 10 m wind. On the Georgia case (RRFS start of 10 Dec
  2026 03Z, analysis at 04:30Z), a cycle through the commands alone
  (`woof rda mesh-receipt`, `woof hex forecast` for the control, `woof rda
  build-obs`'s folder as `--obs-dir`, `woof rda run --engine 4dvar
  --ctrl-dir`) analysed 3,080,083 reflectivity and 3,164,266
  radial-velocity values and 360 stations (360, 342, 339 and 336 in the
  four time slots). At the analysis time, the stations minus the
  background against the stations minus the analysis, RMS over the
  stations assimilated (the 20 % held back are not in these figures):
  2 m temperature 1.18 and 0.64 K (243 stations), 2 m humidity 0.48 and
  0.28 g/kg (237), 10 m wind 1.14 and 0.75 m/s east-west, 1.19 and
  0.79 m/s north-south (424). The stations' cost fell from 211,132 to
  36,974. Two runs gave the same analysis in all 156 variables; they took
  21 and 18 min on one 96 GB card with the control forecast and the maps
  (card peak 85 GiB, no `--max-vram-gib`).
- `4dvar` engine, radar: given the folder `woof rda build-obs` writes as
  `--obs-dir`, the analysis read radar only from that folder itself, found
  none and analysed no radar, while `status.json` counted the 15-minute
  window's radar. Both routes now read the window folder build-obs writes
  under it (`w15_HHMM_HHMMZ`), and the receipt names it.
- Card numbers: each engine set `CUDA_VISIBLE_DEVICES` to the card number
  itself, so a run given `CUDA_VISIBLE_DEVICES=3` and `--gpu 0` ran on the
  machine's card 0, beside whatever else ran there. Card numbers (`--gpu`,
  `--gpus`) now count the cards `CUDA_VISIBLE_DEVICES` leaves visible, as
  CUDA does; with it unset, card N is the machine's card N as before.
- A hex work folder moved or copied after its stages ran (`woof rda
  mesh-receipt`; `woof hex forecast` in `recast-woof`): the stages record
  absolute paths in `mesh/mesh-rows.json`, so the mesh receipt of such a
  folder stopped (`missing grid_nc: ...`) and its forecast stopped at the
  bind (a grid "that is not a file"). Each recorded grid and static file
  is now read under the folder given (the longest tail of the recorded
  path that names a file of the recorded size), and the recorded path, as
  recorded, is the fallback (a file kept outside the folder); a line says
  when a file is read from the folder, and the bind still checks the
  bytes and SHA-256 of the file it reads. From the 1.2.7 wheels, the
  Georgia work folder copied to a new path, with the path its stages
  recorded gone, gave its receipt, its control forecast and a `4dvar`
  cycle through the commands above (rc 0 in 1,010 s on one 96 GB card),
  and the analysis was the same in all 156 variables as the one made in
  the folder where its stages ran. Tests:
  `tests/test_mesh_receipt_moved_folder.py` and two tests in
  `components/hex/tests/test_mesh_rows.py`.

Known issue:

- `global_4dvar`: a rank that stops with an error leaves the others
  waiting at their next exchange, holding their cards, and the run does
  not end by itself; end it by hand. A fix is planned for 1.2.8.

Changed (in the WOOF-RDA distribution, `recast-woof-rda`):

- `4dvar` engine, one card: a dynamics step's reverse tape is recorded
  once, in one window where it fits, and outputs that are cheap to form
  are recomputed in the reverse instead of stored. On the storm window the
  step's tape fell from 25.2 to 11.5 GiB, kept in one or two windows where
  1.2.6 used two or three, and the dynamics took 0.546 s a step against
  0.608 s; the storm stage took 364.1 and 364.2 s against 386.5 and
  386.2 s for 1.2.6 on the same card (0 snapshots to host memory in all
  four).
- `4dvar` engine: the acoustic column's fused reverse runs only where the
  step's tape as stored fits one window, which keeps the choice of 1.2.6
  on every card.

Experimental, off by default:

- `WOOF_RDA_TEMPO_STAGE_A_REVERSE=adjoint`: the microphysics reverse's
  first stage in one reverse-mode pass a cell. On the storm window the
  microphysics reverse took 5.2 s a sweep against 6.4 s, and the storm
  stage 375.1 and 375.8 s against 386.5 and 386.2 s for 1.2.6 on the same
  card. On the captured inputs of that window (5,703,943 cells with
  microphysics) it repeats bit for bit and its products agree with the
  default reverse to a relative 6.1e-7.

## 1.2.6 (2026-12-17)

WOOF 1.2.6 is a patch release on 1.2.5. `recast-woof` and `recast-woof-data`
move to 1.2.6 with it and change in nothing but their version: the same
engines (gpuwm 3.0.14, gpuwm-hex 0.7.6) and the same forecasts. WOOF-RDA
analyses change: on storm windows the gradient its solvers follow is
corrected at rain-shaft columns, and the global driver no longer stops when
a trial step of its minimiser breaks the model.

Scope of the figures below: single-precision (FP32) arithmetic on the card
with fast numerics, the defaults. The release's own code was run on one
96 GB card on three cases: the summer storm window of 1.2.5 (129,042
cells), the 540 km Georgia case of 1.2.5 (148,296 cells) and the 60 km
globe (163,842 cells). Figures that name a 32 GB RTX 50-series card were
measured before the fix of the limiter's bounds below: on 1.2.5 where
1.2.5 is named, otherwise on the 1.2.6 branch.
A gradient check compares the adjoint with centred differences of the cost
along one direction. The gradient is not bit for bit repeatable from run to
run (parts of the reverse add in the order the card's threads finish), so
identities are checked inside one run.

Fixed (in the WOOF-RDA distribution, `recast-woof-rda`):

- `4dvar` engine, storm windows: the gradient was wrong at a few
  rain-shaft columns (the known limit of 1.2.5). The source was the
  reverse of the transport limiter's bounds, each cell's least and
  greatest value over itself and its neighbours, which gives a bound's
  whole derivative to the one cell that holds it; the reverse of the
  dynamics then grew it about 1.5 to 2 times a step. The reverse now holds
  those bounds along the trajectory and still differentiates the limiter's
  weights. On the 15-minute storm window of that limit (36 steps, one
  96 GB card at `--max-vram-gib 27.8`, the dynamics tape in windows),
  along each first gradient's own direction: surface stations alone, on
  the commit of the fix, 118,911 against centred differences of 119,181
  and 119,328 at steps 0.3 and 0.1 (relative 2.3e-3 and 3.5e-3), where
  1.2.5 gave 181,345 against 78,600 to 81,500; the whole storm cost on
  this release's code, 124,738 against 124,857, 124,163 and 123,564 at
  steps 1, 0.3 and 0.1 (relative 9.5e-4 to 9.4e-3), where the bounds
  differentiated (on the commit of the fix) give 186,243 against 84,562
  to 86,456 at steps 3 to 0.1. At the point under heavy rain the
  vapour gradient fell from 7.2e8 to 5.2e5. On this release's code the
  analysis of that window lowered the storm cost by 61 % in ten sweeps
  (384.9 s for the stage). Holding the bounds leaves out how they move
  with the state; the checks above are its measured scope.
  `WOOF_RDA_HOLD_FCT_BOUNDS=0`, or `hold_fct_bounds_ad: false` in a
  recipe's model section, differentiates the bounds as before. The
  receipt's list of differentiated physics says when they are held. The
  split route (`run_distributed_phase_da`, the regional analysis split
  into ranks that exchange halos) takes the same default: on the 540 km
  Georgia case of 1.2.5 (148,296 cells), with two ranks sharing one 96 GB
  card (`--max-vram-gib 44` each), this release's analysis took 18.5
  minutes (card peak 56.0 GiB for both ranks, 145.6 GiB of host memory),
  lowered the first stage's cost by 29.7 % in three sweeps and the storm
  cost by 52.9 % in six (1.2.5 on two 32 GB RTX 50-series cards: 30.1 %
  and 52.1 %), set the number at all 20,981 new graupel points (graupel
  up to 2.54 g/kg, rain up to 6.50 g/kg) and kept temperature and
  vertical-wind increments within the 5 K and 5 m/s limits.
- Global driver (`woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar`):
  a trial step of the minimiser whose model state went non-finite ended
  the run. On the 60 km globe the first trial step left the density
  non-positive at the second model step, with the limiter's bounds held
  and differentiated alike, and no analysis was written. Such a trial is
  now a rejected step and the search goes on with a shorter one. The
  driver's receipt and log name the mesh they ran on; they named the 15 km
  mesh whatever the mesh.

Measured for this release, the global driver: from the release's wheels on
the 60 km globe (x1.163842: 163,842 cells, 59 levels), from the GFS
analysis of 31 March 2023 12Z with the GDAS observations of 12:00 to 13:00Z
(163,060 values from radiosondes, surface stations, satellite winds and
aircraft; no radio occultation file), a 60-minute window of 10 steps of
360 s, as two ranks on one 96 GB card (`--gpus 0,0 --max-vram-gib 44`).
Nine iterations lowered the cost from 70,960 to 58,212 (-18.0 %; the
observation term -22.8 %) in 246 s at a card peak of 50.4 GiB; temperature
increments reached the driver's 5 K clip, wind increments 4.8 m/s and
vapour increments 2.6 g/kg. Its gradient check (`--fd-steps`, new, off by
default): on a 30-minute window of 5 steps, centred differences gave 0.79
to 0.96 of the adjoint's prediction at steps 1e-3 to 1e-4 of the control's
scale; on the 60-minute window, where the driver passes the microphysics
seed through and holds the boundary layer's diffusion coefficients (its
rule for windows over 30 minutes), 0.87, 0.59 and 0.72 at steps 1e-3, 3e-4
and 1e-4 with the limiter's bounds held and 0.88, 0.59 and 0.77 with them
differentiated. Those ratios are the measured scope of the global gradient
on that case. The 15 km shape on eight cards is not measured in this
release.

Changed (all in the WOOF-RDA distribution, `recast-woof-rda`):

- `4dvar` engine, one card: a dynamics step whose reverse tape does not
  fit on the card beside the model is now taped and reversed in windows.
  The step is run again from its saved start once per window; each run
  records only its window and stops after it, and the cotangents of the
  buffers alive at a window's start go to the window before it. The
  gradient is word for word that of the whole tape taped kernel by kernel
  (`WOOF_RDA_TAPE_WINDOWS_CHECK=N` compares the two on N steps, and
  `WOOF_RDA_TAPE_WINDOWS_CHECK_REF=M` compares against the same step in M
  windows instead; on this release's code, 3 of 3 identical on the storm
  window). The number of windows is planned from the step's tape and the
  memory beside it, both measured on the first step, and bounded by the
  card's budget rather than by the snapshot pool's cap below it. The
  windows are of even size, so each keeps room to spare.
  `WOOF_RDA_TAPE_WINDOWS_EVEN=0` packs them from the end of the step
  instead: less of the step is run again (the record pass 261 to 247 ms a
  step on a 32 GB RTX 50-series card), but the last window keeps no room,
  and on the storm window on the 96 GB card it sent 132 snapshots to host
  memory, grew to 4 windows a step and took 430.1 s for the stage. On the
  storm window (one 96 GB card at `--max-vram-gib 27.8`, this release's
  code, even windows, 2 a step) a sweep's reverse after the first took
  28.7 to 29.0 s and the storm stage 384.9 s with no snapshot in host
  memory; with `WOOF_RDA_TAPE_WINDOWS=0`, 46.4 to 47.8 s a sweep, 113,129
  snapshots in host memory and 586.9 s for the stage. On one storm-stage
  analysis on a 32 GB RTX 50-series card (`--max-vram-gib 27.8`, 10
  iterations) the tape's trips
  to host memory fell from 110,976 to 1,670 and the stage from 644 s to
  467 s; on a second start of the same window no snapshot went to host
  memory in any sweep (2 windows over a 26.2 GiB tape), the stage took
  433 s and the cycle with its 3 h forecast 757.4 s, the cost falling by
  44.3 % over the 10 iterations. A step whose tape fits (a 96 GB card at
  its full budget, or a smaller mesh) is taped whole as before. Runs split
  over cards, which exchange halos, are taped whole.
  `WOOF_RDA_TAPE_WINDOWS=0` turns it off.
- `4dvar` engine: the reverse of the acoustic column sweep writes the
  gradient of the vertical momentum as each level is final, and the
  divergence damping's pass-through takes its cotangent as the gradient
  instead of adding it to a zeroed buffer. The words are the same (checked
  against the old path inside one run); over 4 steps at 129,042 cells x 59
  levels on a 32 GB RTX 50-series card the two operations took 55.5 and
  48.9 ms instead of 58.6 and 55.8 ms.
- `4dvar` engine: a forward trajectory's snapshots reach pinned host
  memory on a stream of their own while the steps go on. The bytes are
  those of the in-line copy (equal in 4 of 4 forwards of 36 steps at
  129,042 cells, 32 GB RTX 50-series card), and that forward took 6.22 s
  instead of 6.73 s. With the change below as well, on a second start of
  the storm window, the stage's forwards took 6.0-6.3 s instead of
  6.4-6.9 s and the stage 429.9 s instead of 433.1 s.
  `WOOF_RDA_ASYNC_SNAPSHOTS=0` copies in line as before.
- `4dvar` engine: the microphysics reverse's sedimentation kernels are
  built for four blocks a multiprocessor, and its two five-field column
  lists run in the order of their cells' branch flags. The outputs are
  the same bits; at 129,042 cells x 59 levels on a 32 GB RTX 50-series
  card the reverse took 111.7 ms a step instead of 119.4 ms.
  `WOOF_RDA_TEMPO_SEDI_MIN_BLOCKS=0` and `WOOF_RDA_TEMPO_STAGE_A_SORT=0`
  turn them off; both switches take 0, false, no or off, as the other
  `WOOF_RDA_` switches do. The first run after the upgrade builds the
  microphysics kernels anew (76 s more on that card); later runs read them
  from the kernel cache.

Experimental, off by default (each changes the gradient):

- `WOOF_RDA_DYN_COEF_AD=1`: the reverse of the acoustic coefficients in two
  passes (the column factorisation one thread a column, then one thread a
  level and column). Over 4 steps at 129,042 cells on a 32 GB RTX
  50-series card that operation took 12.2 ms instead of 56.9 ms; some
  products contract into other sums, and a step's gradient differs from
  the default by at most 2.4e-8 relative.
- `WOOF_RDA_TAPE_BF16=1`: the dynamics tape kept in bfloat16. On that case
  the step's tape fell from 25.0 to 12.4 GiB and fitted one window, and the
  dynamics reverse took 556 ms a step instead of 598; the gradient moved
  from the exact one by 3 to 10 % (relative L2 by field: density 0.028,
  vertical momentum 0.10, scalars 0.081).

## 1.2.5 (2026-12-16)

WOOF 1.2.5 is a patch release on 1.2.4. `recast-woof` and `recast-woof-data`
move to 1.2.5 with it and change in nothing but their version: the same
engines (gpuwm 3.0.14, gpuwm-hex 0.7.6) and the same forecasts. WOOF-RDA
analyses change: the gradients its solvers follow are corrected.

Scope of the figures below: they were measured on two cases, a summer
convective storm (15-minute analysis windows on meshes of 125,667 and
129,042 cells) and a 540 km case over Georgia (148,296 cells), on 32 GB
RTX 50-series cards except where a test on the CPU is named. A gradient check
compares the adjoint with centred differences of the cost along one
direction at steps 3 to 0.1 of the control's own scale; on the Georgia
case on one card they agree within 7.4e-4. The gradient is not bit for
bit repeatable from run to run: parts of the reverse add in the order
the card's threads finish.

Fixed (all in the WOOF-RDA distribution, `recast-woof-rda`):

- `4dvar` engine: the radar reflectivity, radar humidity, lightning and
  infrared terms left out their derivatives through temperature, density,
  pressure and saturation, so those parts of the gradient were zero. They
  are now included.
- `4dvar` engine: the 2 m and 10 m values that surface stations are
  compared with now pass the derivative through pressure and density
  (stability and saturation); it was zero before.
- `4dvar` engine: the inner model's boundary layer, land and radiation now
  return their derivatives with respect to pressure, density, Exner
  function and layer mass, and the momentum mixing coefficients are no
  longer held fixed in the reverse by default.
- `4dvar` engine: the TEMPO reverse lost the ice number response to ice
  mass through cancellation in single precision (about half of it in the
  test case); it is kept now. The smoothed TEMPO gate's reverse no longer
  overflows at very narrow gate widths.
- `fast` engine: the reverse of the directed fluxes recomputed the upwind
  weight and could pick the other cell, losing the incoming sensitivity; it
  now reads the forward's own weight. The composite reflectivity derivative
  now follows the floor on its level weights and the column maximum (a weak
  level could get a gradient of the wrong sign).
- Both engines: an observation time that is not a whole model step or lies
  outside the window was moved to another step or dropped without a
  message, and two observation times that round to the same step overwrote
  each other. Such input is now refused with a message.
- Runs with no lateral boundaries: the reverse of the boundary clamp erased
  the gradient on the padding entries; it now passes it through.
- `4dvar` runs split across several cards (`run_distributed_phase_da` in the
  Python API; `woof rda run --engine 4dvar` runs on one card):
  - every card now takes part in each boundary exchange of the reverse,
    including a card with no gradient to send, and all cards use the same
    exchange method; before, the cards could disagree on the packet layout;
  - the exchange flags use the 64-bit CUDA driver entry for device
    addresses (the 32-bit one was called);
  - an observation whose interpolation needs a cell outside a card's halo
    was moved onto another cell; the run now stops and names the cell;
  - the gradient clip, the block scaling and the step limit were computed
    over every control value, most of them zero where no observation
    reaches, so the step was much larger than on one card where the radar
    sees echo; they now follow the one-card rules, with the sums taken over
    all cards;
  - the analysis file kept graupel number and volume from the background,
    skipped the one-card limits on increments and on rain, snow and graupel
    and the deeper soil layers, and the forecast did not get the boundary
    files corrected by the first stage; a split run now writes its analysis
    and boundary files the way a one-card run does.
  - measured on a 540 km case over Georgia (148,296 cells) on two 32 GB
    RTX 50-series cards from the same start: 1.2.4 ran out of card memory at
    `--max-vram-gib 29`; at 21 it left the number of all 20,732 new
    graupel points at the background's (graupel up to 8.65 g/kg), made
    temperature increments of +21.7 / -10.3 K and stalled at -29 % of the
    storm cost. 1.2.5 finished in 13.5 minutes at card peaks of 29.7 and
    29.3 GiB, set the number at all 22,840 new graupel points (graupel up
    to 2.28 g/kg), kept temperature increments within 5 K and
    vertical-wind increments within 5 m/s, and lowered the storm cost by
    52 % in six sweeps.
- `4dvar` engine: the card check refused every card with less than 80 GiB
  free, whatever the mesh, although the tape goes to host memory once the
  `--max-vram-gib` budget is reached. It now sizes what the analysis keeps
  on the card from the mesh receipt (cells and levels) and refuses only a
  card or a `--max-vram-gib` below that, or a `--max-vram-gib` larger than
  the card. Without `--max-vram-gib` the budget is the card's free memory
  less 1 GiB, at most 88 GiB as before. The recipes' `min_vram_gib` is no
  longer a floor. `woof-rda doctor --engine 4dvar` checks the same way and
  takes `--mesh-receipt`.
- `4dvar` engine, one card: an analysis could not finish on a 32 GB card.
  `--max-vram-gib` bounded part of the card's memory and now bounds the
  card. The microphysics reverse reserved 8.7 GiB of kernel stack on a
  32 GB RTX 50-series card, whatever the mesh; its large arrays now use 1 GiB of ordinary
  card memory. The adjoint sweep kept copies of mesh arrays, about 4 GiB
  more each sweep at 129,000 cells; that growth is gone. The minimiser's
  history waits in host memory. Measured on one 32 GB RTX 50-series card
  at 125,667 cells x 59 levels with `--max-vram-gib 28.2`: card peak 29.2 GiB, host memory
  98 GiB, 19 minutes an analysis.
- `4dvar` engine: the analysis file held traces of rain (about 2e-6 kg/kg)
  with almost no drops over most dry columns, so a map of the analysis
  showed 15 to 30 dBZ there. Such rain now gets the drop number of a
  standard spectrum. On three analyses of a summer case the dry columns
  over 15 dBZ went from 84 to 97 % to none. Without the fix, one
  forecast looked at still had it in 5 % of them after 15 minutes.
- `4dvar` engine: the gradient of one microphysics step with respect to
  the rain number could grow without bound where trace rain held almost
  no drops. On one real analysis it reached 1.4e9 at one point (each
  field in its natural size); with a floor under the rain number it is at
  most 2,300 on the three analyses tried. The floor lies at a tenth of the fewest drops the
  scheme itself keeps for that much rain.
- `4dvar` engine: the inner model passed a small share of trace cloud ice
  to the microphysics with all of its crystals, which then looked far too
  light, and the gradient could grow from step to step. On 3,000 real
  columns a 15-minute reverse of the microphysics alone grew by 1e10 and
  more near 14 km; with the crystals split as the ice is, by at most 2e4.
  On the analysis window of a summer storm where such growth had stopped
  the minimiser (one 32 GB RTX 50-series card), this change, the rain number floor above
  and the microphysics build rule below together took the first gradient
  from 1.3e7 to 1.25e5; the ten sweeps that followed limited no point and
  lowered the storm cost by 60 %.
- `4dvar` engine: when a gradient is far too large at a few points, the
  minimiser limits those points before it sets its step, and the receipt
  lists them (`gradient_spikes_limited`). Before, one such point could
  set the scale of its whole field, which then barely moved. A gradient
  without such points is treated as before. Points that make up more than
  0.1 % of a field are not recognised.
- `4dvar` engine: the microphysics reverse is now built by the engine's
  own rule for RTX 50-series cards, whose direct build by NVIDIA's
  compiler the engine had found slightly wrong. This package had missed
  that rule.
- `global_4dvar` driver: for windows over 30 minutes it held the weights of
  the transport limiter fixed in the reverse. Held, the reverse of the
  inner model it shares with the regional engine gave a first gradient of
  2.6e21 on a 15-minute storm window (relative error 1.00 against centred
  differences at every step). The weights are now differentiated unless
  `--freeze-fct-limiter-ad` is given, which is experimental. The 15 km
  8-card driver itself was not rerun for this release.
- `4dvar` engine, one card and split: on a 32 GB card the dynamics tape
  now also gets the card memory the driver keeps for the microphysics
  reverse's per-thread stacks; before, that tape went partly to host
  memory. On one storm-stage analysis (129,042 cells, a 32 GB RTX
  50-series card, `--max-vram-gib 27.8`) the tape's trips to host memory fell from
  156,327 to 110,976 and the stage from 724 s to 644 s, from the same
  first cost to a final cost 1.4 % apart (the gradient is not bit for bit
  repeatable). Same kernels and arithmetic;
  `WOOF_RDA_RELEASE_LOCAL_MEMORY=0` turns it off.
- `woof-rda verify-receipt` refused the receipt of every run whose tape
  went to host memory. The count is recorded now, not judged.
- `4dvar` engine, on one card and split: of each observation family in a
  cycle's folder (dense surface stations, wind profiles, lightning,
  infrared) only the first file was read, and the others were left out
  without a message. Every file is read now. A row repeated across files
  counts once, and where two lightning sources see the same cell the larger
  flash density is used. Lightning files in the fetcher's sparse layout (one
  row per lit cell and five-minute bin) are read too; before, they stopped
  the cycle.

Known limit:

- `4dvar` engine, storm windows: the surface-station part of the gradient
  can be wrong at a few rain-shaft columns, where the reverse of the
  dynamics grows it about 1.5 to 2 times a step. On one 15-minute window of a
  summer storm (129,042 cells) the directional check of the
  surface-station term gave 181,345 against centred differences of 78,600
  to 81,500 (55 to 57 % off); one point under heavy rain carried a
  vapour gradient of 7.2e8, against 6.3e5 for the 99.99th percentile
  elsewhere. The analysis of that window still lowered the storm cost by
  60 % in ten sweeps. On the Georgia case the check agrees within
  7.4e-4. 1.2.4 has the same dynamics reverse. `ADJOINT.md` gives the
  detail.

Added (experimental, opt-in, off by default):

- `build-obs --echo-screen`: radar echo
  with no precipitation within 8 km (insects, sea-breeze fine lines,
  residual clutter) becomes no-echo reports. On the gates of one summer
  convective case it removed 83 to 85 % of the echo that was not rain,
  0.4 to 0.6 % of the rain gates and no gate of 20 dBZ or more. A gain in
  the forecasts was not shown.
- Direct surface-station terms in the `4dvar` inner solver (`w_asos` in the
  Python solver calls); in a split run each report goes to the card that
  owns its cell.
- Gradient checks on request: a tangent of the `fast` trajectory, sampled
  directional cost checks in both solvers, and check scripts under
  `tests/`. `ADJOINT.md` gives the measured scope and limits of each
  derivative.

Changed:

- The run receipt's physics lists now name the parts of the `4dvar` inner
  model that are skipped, damped or held fixed.

## 1.2.4 (2026-12-09)

WOOF 1.2.4 is a patch release on 1.2.3. `recast-woof` and `recast-woof-data`
move to 1.2.4 with it and change in nothing but their version: the same
engines (gpuwm 3.0.14, gpuwm-hex 0.7.6) and the same forecasts.

Fixed (all in the WOOF-RDA distribution, `recast-woof-rda`):

- The `4dvar` engine's kernel source
  (`woof_rda/engines/fourdvar/uf_zero_atomic_gather_ad.cu`) was missing from
  the 1.2.3 wheel and source archive, so every
  `woof rda run --engine 4dvar` stopped at start-up with a
  `FileNotFoundError`. The file ships from 1.2.4. A new test reads the built
  wheel and fails if any file the package opens next to its own modules is
  missing from it. The `fast` engine was not affected.
- On RTX 50-series and RTX PRO Blackwell cards with CUDA 12.9 (the NVRTC
  that the `gpu` extra installs), the `4dvar` engine's boundary-layer inner
  model computed wrong values in 1.2.3, with no compiler error: the compiler
  mistranslated two inlined tridiagonal solvers. They are no longer inlined,
  and the results match a debug build.
- The boundary-layer adjoint now takes the `freeze_diff_coeff` argument the
  `4dvar` inner model passes to it; in 1.2.3 that call raised a `TypeError`.
- A `4dvar` run split across several cards stopped with a `TypeError` when it
  loaded the optional extra observation files (three arguments the loader
  does not take).
- A `4dvar` cycle started with `--restart-from` handed the WOOF-HEX-A
  forecast the analysis time as its start and lengths counted from the
  analysis, so the restarted forecast was refused. It now passes the
  original start time and the lengths counted from it.
- In a `4dvar` run split across several cards, one card's failed trial step
  in the line search left the other cards waiting in the boundary exchange,
  and the run stopped on a buffer-size mismatch. The cards now check the
  exchanged state together, so all of them stop the trial step at once.

## 1.2.3 (2026-12-09)

WOOF 1.2.3 takes gpuwm 3.0.14 and gpuwm-hex 0.7.6; their own release notes
list what changes with them. Forecasts change.

Added:

- WOOF-RDA (experimental, opt-in, off by default): rapid data assimilation
  on GPUs, in its own distribution `recast-woof-rda`, installed with
  `pip install "recast-woof[rda]"`. It adds the `woof rda` door and nothing
  else: without it every `woof` command is as before. Its `fast` engine runs
  on one card from the plain install, with WOOF's own maps; its larger
  engine needs a card with 80 GiB free and has not yet run from a WOOF
  install. No forecast skill is claimed for either. See `docs/rda.md`.

Changed:

- WOOF-ArWen takes gpuwm 3.0.13's fast defaults: a plain run uses the fast
  numerics paths the engine turns on by default. `WOOF_FAST_DEFAULTS=0`
  restores the 3.0.12 default path: every history variable is
  word-identical to 3.0.12's (the files differ in the `GPUWM_VERSION`
  attribute).
- WOOF-HEX-A takes gpuwm-hex 0.7.6's `gfs_v17` default: the GFS physics
  state in binary32 with the fast forward physics
  (`GPUWM_HEX_GFS_V17_FAST_DEFAULT=0` runs the binary64 state of 1.2.2).
- `woof hex` runs with the numerics of the `gpuwm-hex` 0.7.6 command: gpuwm
  3.0.14 turns on WOOF-ArWen's fast defaults for each command it runs, and `woof
  hex` is handed to the hex model before that, as `gpuwm-hex`'s own command
  is.
- `recast-woof` now declares `numcodecs`, which hex 0.7.6's ERA5 climatology
  rows import.
- The README and `FAMILY.md` name the current versions of the separate
  projects: ArWen Global 0.5.2, woof-nam 0.3.2 and recast-woof-ocean 0.1.2.

Fixed:

- The wheel carries the engine's fast-physics kernel differences
  (`woof/core/kernels/fast/*.diff`, new in gpuwm 3.0.13); WOOF's package
  list did not name them.
- With `GPUWM_FWD_SPEED=1`, `woof hex regional` names its fast transport
  kernels as gpuwm-hex does, so the audited scrub skip of gpuwm-hex 0.7.6
  applies to them; WOOF 1.2.1 and 1.2.2 ran that scrub.
- `woof hex ... --ocean-mode coupled` and the fast `gfs_v17` derivative no
  longer name a `recast-woof` extra that does not exist: the coupled ocean
  needs `gpuwm-hex[ocean]` in an environment of its own, and the fast
  derivative needs the CUDA toolkit's `nvcc` on PATH.
- Split across cards (`--devices N`), a domain with `sf_lake_physics = 1`
  (the packaged HRRR recipe `hrrr_v4_gsd41`, and so `woof race hrrr --devices
  8`) no longer refuses at its first frame, and a Noah-MP domain with
  prognostic sea ice no longer stops at its second step (both in gpuwm
  3.0.14): the split frame derives the lake history rows from the lake fields
  it holds, and a rank with sea ice keeps the full-grid Noah-MP layout. On 3 km
  domains split two ways, every history variable equals the one-card run's.
- `woof hex regional --stage lbc` with a producer suite (hrrrv5) returned
  after the first two boundary hours while a background producer still wrote
  the rest (2 of 5 files listed, on this release's own build); the stage now
  waits for every scheduled hour and its receipt names the schedule (a fix
  made in gpuwm-hex after 0.7.6).
- A `gfs_v17` run on several ranks no longer stops rank 0 at every hourly
  frame to write the `gfs-sfcf` stream: the frame is queued (two ranks at 120
  km: the frame wait drops from 1.276 s to 0.013 s, the files identical; a fix
  made in gpuwm-hex after 0.7.6).

Known issues:

- On a 32 GB card the 60 km `gfs_v17` global run is refused by name before
  any download: the binary32 default needs 35,134 MiB free and the card had
  31,643 MiB free of 32,607 MiB (`WOOF_GFS_V17_FP32_POOL=1` the same). Run it
  across cards (`--devices`), on a larger card, or with MPAS-A's own physics
  (`--physics-row mpas`).
- On a machine with an empty kernel cache, the first `gfs_v17` run compiles
  the `gfs_v17` kernels the kernel packs do not carry, once, while the
  other ranks wait (gpuwm-hex 0.7.6 measured about 282 s on an 8-card 60 km
  run); later runs read the cache and no forecast value changes.
- On a zoom globe or region whose map views reach high ground, sea ice or
  open sea, `woof hex` adds a regime map to those views (snow level, sea ice,
  sea surface temperature) and the renderer then imports each such view
  whole: measured on gpuwm-hex 0.7.6's renderer (the same binary WOOF's
  helper archive carries), one hour's map drawing of a 96 to 3 km zoom globe
  took 388 s on 8 cores, of which the two largest views' imports took about
  155 to 161 s each against 30 to 37 s for the maps they draw.
- The other known issues of gpuwm 3.0.14 and gpuwm-hex 0.7.6 stand as their
  release notes state them.

## 1.2.2 (2026-12-04)

WOOF 1.2.2 takes gpuwm 3.0.10 and keeps gpuwm-hex 0.7.3; their own release
notes list what changes with them.

Changed:

- The engine's own shape list for the experimental fast mode
  (`GPUWM_FWD_SPEED=1`) on global `gfs_v17` runs is gone (gpuwm 3.0.10);
  under `woof hex` it was already lifted in 1.2.1. Strict numerics still
  refuses fast mode.
- `woof adjoint-test` and `woof sensitivity` run on a card architecture their
  kernels were not checked on, with one warning line, instead of refusing it;
  a CUDA major they were not checked under is still refused by name (gpuwm
  3.0.10).

Known issues:

- Maps drawn by `woof hex` can still show wind barbs just past the edge of the
  map's data: one row above a whole-globe map at upper levels, a few past its
  left and right edges, and a few at the rim of a regional core; the fix is in
  the renderer the hex helpers are built from and arrives with the next helper
  build.

## 1.2.1 (2026-12-03)

WOOF 1.2.1 takes gpuwm 3.0.9 and gpuwm-hex 0.7.3; their own release notes list
what changes with them.

Changed:

- The experimental fast mode (`GPUWM_FWD_SPEED=1`) under `woof hex` no longer
  refuses a run for its shape (gpuwm-hex 0.7.3).

Fixed:

- `woof hex doctor` on a fresh install, before `woof fetch-geog --datasets
  mesh` has run, reports the geography as not fetched yet with that command
  and exits 0. A geography folder left half-extracted is still a required gap.
- Wind barbs stay inside the drawn domain on maps drawn by WOOF's own renderer
  (`woof` / WOOF-ArWen maps and `woof render`): a barb is drawn only when all
  of it lies inside the map's data, so no barb crosses the edge of a
  whole-globe map.

Known issues:

- Maps drawn by `woof hex` still show one row of wind barbs above the edge of
  a whole-globe map at upper levels; the fix is in the renderer the hex
  helpers are built from and arrives with the next helper build.

## 1.2.0 (2026-12-02)

WOOF 1.2.0 takes gpuwm 3.0.8 and gpuwm-hex 0.7.0. Forecasts change.

ArWen Global 0.5.0 (`gpuwm-global`), woof-nam 0.3.0 (`recast-woof-nam`) and
recast-woof-ocean 0.1.0 are separate projects, not extras of `recast-woof`:
each needs the engine's own `gpuwm` package, which cannot share an
environment with `recast-woof`. The README and `FAMILY.md` give one install
line for each, in an environment of its own.

New:

- WOOF-HEX-A, experimental and opt-in: `--physics-suite gfs_v17` (on
  `woof hex global`, `--forecast-arg=--physics-suite=gfs_v17`) runs GFS v17's
  physics on the MPAS dynamics: the UFS develop GFS v17 suite with TEMPO and
  RRTMGP (ufsatm's `suite_FV3_GFS_v17_p8_ugwpv1_tempo` with the RRTMGP
  radiation group), from CUDA ports of ccpp-physics 8b1a00854f, called each
  step as GFS's physics group. It is not the operational GFS v17
  configuration (Thompson, RRTMG).
- WOOF-HEX-A, with `gfs_v17`: the start adds GFS v17's surface, land,
  sea-ice and ozone fields made from the GFS analysis; NOAA's fix files and
  the MERRA-2 aerosol months are fetched from NOAA's public bucket before a
  card is taken, each checked by size and SHA-256, and none is in a wheel;
  a GFS-format history stream, `gfs-sfcf.<valid>.nc`, is written beside
  each history frame.
- `WOOF_GFS_V17_FP32_POOL=1` (experimental, opt-in) holds the GFS v17
  physics state in single precision under fast numerics; it changes values.
- WOOF-HEX-A, experimental and opt-in: the four derivative commands on
  `gfs_v17`, `woof hex tangent`, `adjoint-test`, `sensitivity` and
  `param-grad` with `--suite gfs_v17 --mesh MESH --init RUN` (RUN: a `woof hex global` run made
  with `--forecast-arg=--physics-suite=gfs_v17`). Each runs the coupled step
  over a window of the forecast's own steps on one card and ends with its own
  check. Read at 120 km over 2 steps: `tangent` and `sensitivity` AGREE TO
  FIRST ORDER; `adjoint-test` and `param-grad` did not complete their check
  on this release's code (earlier builds of the same window read AGREES TO
  FIRST ORDER and AGREES). Known limit: the adjoint of the precipitation
  hand-over from the microphysics to the next step's land surface fails an
  independent transpose check, so a sensitivity through it is not verified to
  the transpose bar. With the commands unused no forecast changes.
- `woof adjoint-test --suite gfs_v17` (experimental) lists which pieces of a
  `gfs_v17` step have a tangent-linear and adjoint twin, and with
  `--columns` runs their checks on real columns.
- `[regional-torch]` and `[regional-torch-cu12]`: the PyTorch front of WOOF-ArWen's adjoint (experimental, opt-in); `[torch]` is unchanged.
- WOOF-ArWen, experimental and opt-in: an adjoint of the regional engine for
  one physics suite (Thompson, YSU, revised MM5 surface layer, Noah,
  RTE+RRTMGP, no cumulus, specified boundaries, no sea ice).
  `woof adjoint-test storm32 --steps 1` runs its checks on a built-in case,
  `woof sensitivity`
  writes the gradient of an end-state box mean with respect to every
  starting field, and `--wrfinput DIR` takes a real domain from a WRF-style
  start folder. Any other configuration is refused by name.
- WOOF-ArWen, experimental and opt-in: the regional adjoint also covers the
  100 m large-eddy configuration (built-in cases `les-smag-kessler`,
  `les-smag-thompson`, `les-tke-kessler`, `les-tke-thompson`), and holds a
  named scheme at its recorded value with `--held`.
- WOOF-ArWen: `woof adjoint-test --kernels` checks the tangent-linear and
  adjoint of the engine's own kernels (`--reach` for the 95 it offers), and
  refuses by name a kernel not checked on the card's architecture.
- WOOF-ArWen, experimental and opt-in: TEMPO over a long model step
  (`tempo_sedi_semi = 1`, or `tempo_inner_seconds`), and TEMPO as GFS v17
  runs it (`tempo_profile = "gfs_v17"`).
- WOOF-ArWen, experimental and opt-in: single precision for the SA-TKE-EDMF
  and GFS SAS columns (`satmedmf_precision`, `gfs_sas_precision`) and mixed
  precision for TEMPO (`tempo_precision = "mixed"`), in fast numerics; each
  changes values.
- WOOF-ArWen, experimental and opt-in: WRF's CLM lake model
  (`woof domain --lake-model clm`).
- `--lake-state acspo-l3s` starts lakes anywhere from NOAA's ACSPO L3S
  satellite lake surface temperature.
- Zero-centred diverging colour scales for difference maps (`div_bwr`,
  `div_brbg`).
- WOOF-HEX-A, experimental and off by default: the `tempo_edmf` suite
  (`--physics-suite tempo_edmf`): TEMPO v3.2.5 with SA-TKE-EDMF, GFS SAS and
  NSCV convection, Noah-MP, the GSL orographic drag and RTE+RRTMGP.
- WOOF-HEX-A, experimental and off by default: `--ngw` adds UGWP v1's
  non-orographic gravity-wave drag to `tempo_edmf`.
- WOOF-HEX-A: a 127-level globe grid with its lid at 66.3 km,
  `--vertical-spec l127-v3`, on `woof hex global` and `woof hex s2s`.
- WOOF-HEX-A: limited-area start rows `icon-eu` and `icon-d2`.
- WOOF-HEX-A: runs with ArWen physics also run across hosts (`--hosts`).
- WOOF-HEX-A: `--memory-margin FRACTION` on the forecast and global commands
  sets the one-card admission's margin over the measured peak.
- WOOF-HEX-A, experimental and off by default: `--reverse compiled` on
  `woof hex adjoint-test` and `woof hex sensitivity` runs the tangent and
  adjoint of the dry dynamical core step through compiled derivative rules,
  on one card of compute capability 12.0, on global meshes of 60 km spacing
  or coarser.
- WOOF-HEX-A, experimental and off by default: `--history-codec
  deflate-fast` writes history with faster compression; every value is the
  default file's.
- WOOF-HEX-A: `woof hex lbc-wait LBC_DIR` waits until every scheduled
  boundary hour of a regional run is complete.

Changed:

- Starts carry no negative water vapour: relative humidity below zero after
  the horizontal step is read as zero, in WOOF-HEX-A's starts and
  boundaries.
- TEMPO no longer makes water where its depletion limiters act: WOOF-ArWen
  scales the whole collection in fast numerics (`tempo_rain_snow_limiter =
  "upstream"` runs TEMPO as written; strict numerics keeps it as written),
  and WOOF-HEX-A's correct mode, the default, does the same
  (`config_physics_correct_skip='TP7'` keeps TEMPO as written).
- CAPE, CIN, LFC and EL come from the parcel's dominant buoyant layer on the
  soundings, maps and composites, and CIN is the negative area from the
  parcel's start up to that layer's LFC; an empty CIN, LFC or EL map says
  why.
- WOOF-HEX-A: one parcel for every map, point sounding, meteogram and click
  sounding, and the mixed-layer parcel is the pressure-weighted mean of its
  lowest 100 hPa.
- WOOF-HEX-A: the hour-0 2 m temperature and humidity are the model's own
  first diagnosis.
- WOOF-HEX-A: updraft helicity is cyclonic in either hemisphere.
- WOOF-HEX-A: a state moved onto another mesh keeps its surface pressure
  where the ground changes; `--height-remap terrain` keeps the previous map.
- WOOF-HEX-A: maps read anywhere on Earth: southern-hemisphere wind barbs,
  units by place, sea-surface temperature and sea ice over water only, and
  pressure-level maps only where the ground stands below them.
- WOOF-HEX-A: the product stage keeps the run's store hour by hour while the
  forecast runs, and `woof hex redraw` draws from the store alone.
- Sea-level pressure maps on global and coarse grids are smoothed over high
  ground across at least 3.5 grid lengths.
- Morrison reflectivity leaves out WRF's melting-snow term except in exact
  mode.
- The `wofs` ensemble's fill members follow the base suite, so a
  Thompson-family base keeps a Morrison member.

Fixed:

- Kain-Fritsch and the other cumulus schemes that hold their rain rate give
  their convective rain again when the adaptive time step is on.
- Multiscale Kain-Fritsch and KF-CuP no longer accumulate negative
  convective rain.
- CAM-MG microphysics with RTE+RRTMGP runs, and Multiscale Kain-Fritsch with
  RTE+RRTMGP no longer stops a few hours in.
- Lin microphysics runs on 129 to 256 levels, and MYNN's WRF 4.7.1
  generation runs at level counts other than 49 or 50.
- With `sst_skin = 1` a cold start keeps the lake water temperature; a
  slab-ocean run started from WRF files keeps its initial mixed layer; AFWA
  precipitation type finds the cloud top as WRF does; wind turbines read from
  WRF's own files land in the cells WRF puts them in.
- Hail maps of a WOOF-HEX-A run draw in the right unit.
- The RRFS ensemble member route (`--source rrfs-ens`) prepares again, and
  RRFS starts no longer stop once lakes freeze.
- `woof go --recipe time-lagged --max-lag-hours H` uses H.
- Several accounts on one Linux host can fetch, share one geography archive
  and one bridge folder, and take card locks.
- ICON global, ICON-EU and ICON-D2 are fetched from DWD's v1 open-data tree,
  which replaces the old addresses after 30 Nov 2026.
- Soil at 600 m and finer is read from ISRIC's file server.
- 20CRv3 fetches wait out the server's rate limits and keep a machine-wide
  cache, and regions across the date line or 0 E fetch.
- Sea ice that melts becomes open water on both engines.
- RRTMGP runs columns deeper than 128 layers and under a lid near 80 km, and
  its longwave closes the column above a top higher than about 43 km.
- HAILCAST keeps its column arrays in a workspace, so the full HRRR fits one
  96 GB card again.
- `woof go CONFIG --prepare-only`, then `woof go CONFIG` into the same
  output folder, forecasts that preparation.
- Ensembles from mapped sources (ECMWF, AIFS, ICON, GEM) prepare every
  member.
- WOOF-HEX-A: a region's lateral boundaries carry the driving model's water
  vapour on every boundary road, `--source rrfs` with its default GFS
  boundaries and a `--boundary-source gfs` split from the start included.
- WOOF-HEX-A: a regional storm merge on `gfs` runs through to the forecast.
- WOOF-HEX-A: `woof hex render` on a plain install ends with its soundings
  and exit status 0.
- WOOF-HEX-A: runs on several cards with an engine cumulus or with
  `tempo_edmf` no longer stop rank 1.
- WOOF-HEX-A: an `hrrrv5` zoom globe started from RRFS no longer stops at
  the soil handover.
- WOOF-HEX-A: a global row resumes from its own checkpoint.
- WOOF-HEX-A: `tempo_edmf` runs, graded globes and runs on several cards are
  priced from their measured runs, so a card too small is refused before
  the run.
- WOOF-HEX-A: the 127-level grid with its lid at 45 km (`l127-v2`) damps its
  top winds, and an init for a lid above 50 km keeps the source's levels
  above 1 hPa.
- WOOF-HEX-A: `woof hex lbc --physics-mode exact` writes the engine's exact
  boundaries.
- WOOF-HEX-A: the 120 km full-physics adjoint row
  (`hrrrv5-full-x1.40962`) runs the cloud scheme's tangent in double
  precision and is offered; `--cumulus cu_grell_freitas` on the derivative
  commands is refused before a card is taken.

## 1.1.7 (2026-11-17)

WOOF 1.1.7 takes gpuwm 3.0.4 and gpuwm-hex 0.6.2. Forecasts change.

The two models have product names. `woof` runs WOOF-ArWen, the WRF engine,
and `woof hex` runs WOOF-HEX-A (hexagonal mesh; A for Atmosphere, as in
MPAS-A), the MPAS engine. Packages, commands, imports and saved
configurations do not change. `FAMILY.md` says which is which.

New:

- WOOF-ArWen takes WRF 4.8.0 as its reference: in strict numerics a build of
  gpuwm 3.0.3 matched stock WRF 4.8.0 in every stored value on two one-hour,
  3 km cases, on one card and one process. WRF 4.7.1 stays selectable.
- WRF 4.8.0 physics: Grell-Freitas-Li cumulus (now the `cu_physics = 3`
  default), YSU, the Shin-Hong rewrite, revised KIM gravity-wave drag,
  MYNN-EDMF and MYNN-SFC 4.8.0 (opt-in), Fitch wind farms with the induction
  correction and dynamic lightning.
- TEMPO microphysics follows its newest upstream release by default.
- Over the contiguous US the starting snowpack comes from NOHRSC's SNODAS
  analysis by default, and Noah-MP snow layers start on a conduction profile.
- New opt-in Noah-MP options, written from the published papers: snow
  compaction, scale-aware snow cover, separate runoff, snow conductivity, a
  wetland store and SNICAR snow albedo choices.
- Opt-in ocean waves also run on large lakes.
- `woof check --met-em DIR` prices card memory from a WPS metgrid directory
  alone; `--lake-state` chooses where lake state comes from.
- A domain at 600 m or finer takes 100 m land cover and SoilGrids soil by
  default.
- Maps of the u and v wind components at 10 m, 850, 700 and 500 hPa.
- A nest under a WOOF-HEX-A parent can run at the parent's 15-minute frame
  spacing.
- WOOF-HEX-A: a plain `--physics-suite hrrrv5` forecast runs NOAA's hrrrv5
  deck (RRFS v2). With `--physics-mode exact --numerics strict`, gpuwm-hex
  0.6.0's one-hour forecasts on a 12 km and a 3 km limited-area mesh match
  the patched native RRFS-MPAS 44c0849 in every stored value, on one card and
  one process.
- WOOF-HEX-A: the derivative commands `woof hex tangent`, `adjoint-test`,
  `sensitivity` and `param-grad`, the tangent-linear and adjoint of the
  exact-mode hrrrv5 forecast, on NVIDIA cards of compute capability 12.0.
  They need `recast-woof[ad]` in a Python 3.14 environment of its own.
- WOOF-HEX-A: New Tiedtke convection on the RRFS route, and the newest
  upstream physics as defaults (MYNN v6.1 and TEMPO v3.2.5 on the RRFS
  route), with every pinned version still selectable by name.
- WOOF-HEX-A: correct mode, the default, fixes seven defects inherited from
  RRFS; exact mode keeps them.
- WOOF-HEX-A: regional views draw the severe-weather set (CAPE, CIN,
  helicity, shear, STP, EHI) and the 2-5 km updraft-helicity tracks.
- WOOF-HEX-A: hail size (HAILCAST, HRRR's hail fields) wherever the mesh is
  finer than 4 km, with its maps; `WOOF_HEX_HAILCAST=0` turns it off.
- WOOF-HEX-A: ranks on several hosts (`woof hex forecast ... --hosts`), with
  checkpoints sealed and resumed across hosts. Every host needs NCCL
  (`pip install nvidia-nccl-cu12`).
- WOOF-HEX-A: three surface and boundary-layer options on the hrrrv5 suite
  (a surface-flux network, a neural boundary layer and an 8-parameter
  closure), each off unless named, one at a time, and each acts only on
  land columns, never over water or sea ice; the two networks need
  `recast-woof[torch]`. No skill is claimed for them.
- WOOF-HEX-A: a learned column correction from your own checkpoint
  (`WOOF_HEX_LEARNED_CORRECTION`), off by default; no weights ship.
- WOOF-HEX-A: a start row `ifs-gfs-top` (ECMWF IFS open data with GFS above
  50 hPa), selected by name.
- WOOF-HEX-A: hrrrv5 with Grell-Freitas convection
  (`--physics config_convection_scheme=cu_grell_freitas`) runs on the GPU.

Changed:

- MYNN runs the upstream v6.1 fixes by default, so it no longer deletes dew
  and frost, and the BouLac downward mixing length takes the corrected sign;
  `physics.mode = "exact"` keeps WRF's lines.
- Runs of 48 h or longer no longer switch on the 3-D ocean mixed layer by
  themselves.
- Grid and spectral nudging refuse a strength that cannot be stable.
- `woof go` and `woof fetch` refuse a cycle more than 24 h ahead unless
  `--wait-for-cycle` is given.
- Rain maps draw one colour per band.
- WOOF-HEX-A: a 60 km MPAS-physics globe starts on a 16 GB card, and the
  memory check for hrrrv5 runs uses measured runs.
- The README's install puts `woof fetch-geog --datasets mesh` before
  `woof hex doctor`.
- WOOF-HEX-A: the meshes `woof hex` generates use the new generator's
  geometry 2 by default: every spacing as asked, one growth rate per cell and
  no obtuse triangle. `--geometry 1` builds 0.6.1's meshes byte for byte. The
  generator runs on at most 32 threads unless `RAYON_NUM_THREADS` or
  `RW_MPAS_MESH_MAX_THREADS` is set; its mesh is the same on any thread count.
- WOOF-HEX-A: seven transport and restart settings for runs on several
  ranks are on by default; each `=0` turns one off, and none changes a stored
  value.
- WOOF-HEX-A: updraft helicity on several ranks is the same, value for
  value, as on one card.
- WOOF-HEX-A: `woof hex regional` refuses a region whose cut and boundary
  rings leave the HRRR grid, and `woof hex regional` and `woof hex global`
  refuse a convection choice that has no GPU route beside the run's other
  schemes, naming the choices that do; each refusal comes before anything is
  built or downloaded.

Removed:

- The experimental `woof local-da` command and its pages. `woof local-da`
  now exits 2 with a one-line notice.

Fixed:

- A nest under a 59-level WOOF-HEX-A parent on the hrrrv5 suite prepares and
  runs.
- Land use and soil beside 180 degrees are repaired as the tiles are read.
- The stability check no longer stops a forecast over steep ground while its
  flow is healthy.
- Runs on the adaptive time step reset their hourly maxima at every history
  write, as WRF does.
- Regional runs from a mapped source accept up to 21 domains.
- WOOF-HEX-A: starts from ICON on the RUC-soil suites have soil, IFS reads
  every archived cycle from 2024-03-18 12Z, and ERA5 regions take their
  boundaries from ERA5's own analyses.
- WOOF-HEX-A: `woof hex doctor` reports two CuPy packages in one environment
  as a gap, and prints the command that leaves one.
- WOOF-HEX-A: surface-station (ASOS) scoring of a global run measures, and
  `woof hex global` and `woof hex country` end by saying whether scoring is
  still running.
- WOOF-HEX-A: `woof hex regional --point` runs on generated meshes; a
  `--local-timestep` run no longer stops at its first step; `woof hex ...
  --help` works on Windows, also into a pipe or a file.
- WOOF-HEX-A takes thirteen fixes from the public fork
  github.com/jacobbieker/woof (Apache-2.0), by its author Jacob Prince-Bieker:
  pull requests 137, 216, 224, 239, 302, 379, 433, 447, 473, 488, 495, 497 and
  509. NOTICE section 19 names the files each one changed.

## 1.1.6 (2026-11-05)

WOOF 1.1.6 takes engine 2.9.12 and the hex model 0.4.12. Forecast answers change.

New:

- More WRF 4.7.1 options, each opt-in: cumulus schemes (BMJ, multi-scale
  Kain-Fritsch, old SAS), the CAM5 suite, more microphysics, boundary-layer,
  surface-layer, land and dynamics options.
- Starts from RRFS v1, and from ECCC HRDPS and RDPS, on regional runs and hex.
- Opt-in hurricane line: HAFS starts, storm merge, cyclone surface exchange
  and storm-following nests and regions.
- Opt-in ocean waves coupled to the forecast, with wave maps.
- SPPT and SKEB stochastic physics, written from the published method (opt-in).
- 0-1, 0-2 and 0-3 km updraft helicity maxima in history and on maps.
- An ensemble maximum map beside the mean, spread, probability and paintball maps.
- A 10 km hex global mesh, and storm-following hex regions on several cards.

Changed:

- Map drawing, comparison sheets and ensemble maps use every core and read
  only the fields they draw.
- hrrrv5 runs faster on hex and on the regional model, and hex uses less
  device memory (a 120 km MPAS-physics globe from 10.44 to 5.49 GiB).

Fixed:

- Four-card MPAS-physics hex runs start, and 1 km hex runs split across
  cards no longer stop at random.
- Resumed forecasts keep the HAILCAST stone model and their maps' start time.
- Runs that write checkpoints no longer write zeros for boundary-layer
  height, surface heat fluxes and reflectivity in their first frame.
- Reflectivity maps include the rain from active cumulus schemes.
- `--dynamics KEY=VALUE` reaches hex runs on the MPAS-physics route.
- A crashed start no longer blocks the next start.

## 1.1.5 (2026-10-31)

WOOF 1.1.5 stays on engine 2.9.11 and the hex model 0.4.11. Forecast answers do not change.

Fixed:

- A hex run missing its geography now tells you to run `woof fetch-geog`.
  Other messages, tables and pages that named a command WOOF does not install
  name the `woof` command.
- The README said the hex model runs only on CUDA 13. It runs on either extra.
- Comments, docs and test records are tidied, and stray bytecode is gone from
  the source tree.

## 1.1.4 (2026-10-31)

WOOF 1.1.4 takes engine 2.9.11 and the hex model 0.4.11. Forecast answers change.

New:

- Hex runs NOAA's RRFS v2 `hrrrv5` suite with no native library, from
  RRFS's own start state, on zoom globes and on any region (circle, ellipse
  or drawn outline), on one card or several.
- Wind farms (`--wind-farms uswtdb|PATH`, opt-in): turbine drag and
  turbulence inside the boundary layer, with turbine and farm power in
  history, on regional runs and hex globes.
- Nudging toward the source analyses (`--nudging spectral|grid`, opt-in).
- Simulated radar at C- and X-band as well as S-band.
- Optional Icechunk output (`--output-format netcdf,icechunk`).

Changed:

- History frames are written lossless-compressed: the same values in about
  a third of the disk. `--history-compression none` writes classic frames.
- Starts from HRRR, GFS, GDAS, GEFS, RRFS, IFS, AIFS and ERA5 download only
  the records they read (an HRRR start moves about 40 % of the bytes); the
  prepared start is unchanged.
- Hex multi-card runs use one process per card and scale on any Python.

Fixed:

- Hail: HAILCAST now uses the hail stone model NOAA's operational HRRR runs,
  by default. WRF 4.6.1's model melted most stones before they reached the
  ground and left thin, broken hail swaths; it is still selectable with
  `hailcast_version = "wrf_461"`. HAILCAST is a diagnostic, so the forecast
  itself does not change.
- Runs with Kain-Fritsch cumulus and Thompson microphysics no longer show
  the cumulus scheme's drizzle as 20-30 dBZ echoes or strips along a coarse
  grid's edges.
- A source that carries cloud and rain (HRRR and others) no longer streams
  convective cells in through the grid's edges as straight rain bands.
- Nest-downs at 600 m or finer take 100 m land cover and soil, and those at
  250 m or finer run as LES.
- A nested run on a source that posts lead by lead starts on the first
  leads instead of waiting for the cycle's last one.
- HRRR-recipe runs with a companion export no longer exit 1 after a
  finished forecast.
- A case prepares the same lake temperatures from a cold or a warm cache.
- Starts from ECMWF open data and AIFS have sea ice.
- Sea-level pressure maps are smoothed over high terrain.
- Soundings show MOSHE as `--` without an inflow layer and colour the MCS
  Index the right way round.
- Hex starts from GFS and HRRR begin with the source's cloud, rain, ice,
  snow and graupel, so the first radar map shows the starting storms.
- Hex storm-following regions on MPAS physics move about four times faster.

## 1.1.3 (2026-10-28)

WOOF 1.1.3 takes engine 2.9.9 and the hex model 0.4.9. Forecast answers change.

New:

- A hurricane map theme, `woof-light-tc`: 10 m wind bands with edges at 34,
  50, 64, 83, 96, 113 and 137 kt, and isobars every 4 hPa.

Fixed:

- Forecasts that start a RUC or Noah land surface from another model's soil
  (ERA5, GFS, GEFS, IFS and others) map its soil moisture onto the land
  model's own scale, so the surface no longer starts too wet and too cold.
- Every physics choice the catalog offers runs.
- Runs of 48 h or longer with sea ice on the grid start again.
- A moving step-down draws hourly window products such as 1 h rain, over the
  ground the grid reached during the hour.
- A restart continues a checkpoint taken while GFS boundaries were still
  streaming, and runs that keep one checkpoint set no longer stop on a
  missing checkpoint.
- A forecast no longer waits up to five minutes on a stuck kernel warm-up,
  and no longer spins a CPU core while it waits for the card.
- The column store, GFS preparation, analysis bundles and restart checksums
  run on every core.
- Hex on MPAS physics no longer stops with non-finite columns after weeks of
  model time, and a checkpoint resumes under a changed timestep.
- Hex 30 km globes no longer run out of GPU memory, and large ranks fit a
  32 GB card.
- Hex local time stepping picks the fastest plan for the mesh: a 96 -> 3 km
  zoom globe runs about 1.2x faster than the fixed step on MPAS physics.
- Hex zoom globes rotate a stored mesh instead of generating one, and
  MPAS-physics start-up and history output run on every core.
- Hex storm-following runs no longer stop when a reused member is unsafe
  for the storm.
- A stalled hex source download is retried after 10 s instead of 300 s.

## 1.1.2 (2026-10-27)

WOOF 1.1.2 takes engine 2.9.8 and the hex model 0.4.8. Forecast answers change.

New:

- Hex runs MPAS physics by default: a run that names no physics runs
  MPAS-A's `convection_permitting` suite on the GPU. The regional model's
  physics stays one flag away; `woof hex physics list` shows every suite.

Fixed:

- `woof hex` with MPAS physics (the default), `woof hex physics list` and
  `woof hex physics resolve` no longer stop with "No module named 'hexcore'".
  The RRFS physics route, the ocean mixed layer, the UGWP orographic drag
  tables and the hex preparation cache work again too.
- Hex local time stepping on the full step, column-suite restore and
  rollback, product redraws after a moving run's controller restarts, and
  settings handed to hex child processes work again.
- `install.sh` and `install.ps1` run `woof` (they called the old command
  name), and package version lookups and documentation links name
  recast-woof.
- `pip install recast-woof` installs threadpoolctl and psutil, and the
  `hydro-conus` extra exists.
- `python -m tools.import_sweep` and `tools/battery/run_stage1.py` run on
  the public tree, and the test suite is green on it.
- Everything engine 2.9.8 and hex 0.4.6, 0.4.7 and 0.4.8 fix, as their notes
  list it. Among them: storm-following runs no longer refuse a move, a cycle
  that is not posted yet is fetched from the next source, and GOES-17 ABI
  windows fetch.

## 1.1.1 (2026-10-25)

WOOF 1.1.1 takes engine 2.9.7 and the hex model 0.4.5. Forecast answers change.

New:

- Soundings at any point and hour after a run: every run and ensemble member
  writes a column store that `woof soundings` draws from.
- Run controls: per-nest history intervals, a quick-look stream between full
  frames, an LES closure below 250 m, the storm nest size and an inner nest.
- Moving nest-downs: `woof downscale --follow storm|parent|fixed|target` and
  `--warm-from`. Children finer than 4 km default to the HRRR-shape suite.
- IFS HRES open data at 0.1 degree, and RRFS ensemble members that start with
  their same-cycle deterministic companion.
- Branched ensembles (`woof ensemble --branch-from`) share each card among
  several members and draw their maps on every core.
- A cyclone rain swath product, and 5 km CONUS forecasts that stream on a
  32 GB card.
- Hex: the MPAS physics route runs every hex shape (limited-area and
  storm-following regions, ensembles, local time stepping, Hex with Regional,
  restart, IAU, stochastic physics, two or more cards) and runs faster.
- Hex with Regional in three shapes: a nest placed at launch, a nest added
  mid-run, and a nest that spawns when a storm attribute crosses a threshold.
- Hex doors start from any posted forecast hour (`--lead-hours`) of GFS, GEFS,
  IFS, IFS ENS, AIFS and AIFS ENS; regions take drawn shapes and can be kept
  as inits; maps stream from the first hour.

Changed:

- The spectral global model (`woof global`) is retired. Global forecasts run
  on `woof hex global`, which exports to the regional model on both physics
  routes.

Fixed:

- Everything engine 2.9.6 and 2.9.7 and hex 0.4.4 and 0.4.5 fix, as their
  notes list it. Among them: `woof go` no longer waits on a RAP or HRRR native
  cycle that has already posted, preparation has no single-core stages, and
  hex exports on the MPAS physics route carry terrain height and
  reflectivity.

## 1.1.0 (2026-10-23)

WOOF 1.1.0 takes engine 2.9.5 and the hex model 0.4.3. Forecast answers change.

New:

- `woof hex` carries the GPU port of MPAS-Atmosphere v8.4.2: both physics
  suites and their scheme options, initialization and static fields, IAU,
  limited-area boundaries, streams, restart and diagnostics. WOOF's own
  physics stays the default suite.
- `woof hex global --row R --cycle C --work-dir W` runs a global forecast end
  to end: mesh, static, start, forecast, products, export and score. It is the
  main global model; the spectral `woof global` stays a full option.
- From hex 0.4.2 and 0.4.3: one-command limited-area forecasts
  (`woof hex regional`, `woof hex country --region`), variable-resolution
  global meshes, storm-following regions and ensembles (`woof hex moving`,
  `woof hex moving-ensemble`), subseasonal ensembles with weekly products and
  scores, a mixed-layer ocean and sea ice on the mesh, aerosol transport in
  global forecasts, keyless ERA5 starts, and an 80-level high-top row.
- WoFS-shape ensembles (`woof ensemble --recipe wofs`) from any start source,
  with ensemble soundings, and hurricane ensembles with cyclone products.
- From engine 2.9.4: the packaged HRRR recipe follows operational HRRR v4
  physics; `woof race` and `woof standby`; storm-following 1 km nests
  (`woof go --storm-nests N`); HRRR-Smoke with `--smoke`; coupled hydro wherever a
  hydrofabric covers the domain, opt-in with `--hydro on`; coupled ocean waves and storm surge (`woof ocean run`); a GPU
  mixed-layer ocean and prognostic sea ice; live aerosol optics; solar
  eclipse shading; hail size and HAILCAST; storm tracks fetched automatically
  (`woof cyclone-setup --storm auto|ID|NAME`) and `woof go --cyclone-products`;
  new default products (IVT, IWV, freezing level, atmospheric rivers,
  visibility and fog, snowfall, heat index, WBGT, HDWI, Haines, lightning
  threat); hub-height wind and solar power products; fire danger indices;
  archived GFS, dated GEFS and ECMWF ENS sources; polar stereographic domains;
  and `woof setup --with-geog`, a permissively licensed default geography set.

Changed:

- Coupled hydro is opt-in: a run has no hydro unless it asks with
  `--hydro on`.
- The bridge bundle carries the engine's tools and the global model's
  observation decoders. Maps read `WOOF 1.1.0`.

Fixed:

- Everything engine 2.9.4 and 2.9.5 and hex 0.4.2 and 0.4.3 fix, as their
  notes list it. From 2.9.5: coastal sea surface temperatures in the
  mixed-layer ocean no longer drift, hydro start-up runs its spin-up on the
  GPU, and `install.sh` installs the required Rust when the system Rust is
  too old.

## 1.0.3 (2026-10-06)

WOOF runs the operational HRRR configuration: its static file, its
Thompson, MYNN, RUC, surface-layer and radiation forms, its fixed 20 s
clock and fifth-order vertical advection, from `woof import-namelist` on
an HRRR namelist or from the shipped HRRR recipes. Ensembles, simulated
radar volumes and verification against observations join the forecast
doors. Isobaric heights, RUC soil water and legacy RRTMG longwave are
corrected. Forecast answers change.

New:

- HRRR configuration recipes ship in the installed package's `configs/recipes/`
  folder: `hrrr_configuration_cut.toml` (a 401 x 301 3 km cut, started from
  native RAP columns), `hrrr_configuration_clock.toml`,
  `conus_hrrr_configuration.toml` and `hrrr_v4_gsd41.toml`. Run one by its
  installed path:
  `RECIPES=$(python -c "import configs, pathlib; print(pathlib.Path(list(configs.__path__)[0], 'recipes'))")`
  then `woof fetch-geog` and `woof fetch-geog --static-source hrrr-conus-v4`
  (once; the operational static file is 1.1 GB) and
  `woof go "$RECIPES/hrrr_configuration_cut.toml"`. Each recipe ships the
  WPS namelist its staged route reads beside it. They select the
  operational branch forms below explicitly; generic configurations keep
  the WRF v4.6.1 defaults.
- `woof import-namelist` on a supported `hrrr_wrf.nl` selects the HRRR
  physics forms: GSD v4.1 MYNN, the operational Thompson, MYNN surface
  layer, RUC irrigation, snow, ground-vapour cold start and logarithmic
  2 m diagnostic, prescribed monthly leaf area and albedo, legacy RRTMG
  with the operational cloud form, aerosol optics 3, shortwave
  interpolation 1, sun-angle land albedo (`alb_sol = 1`), the sixth-order
  filter, microphysics zero-out and upper wind limiter of that branch, and
  fifth-order vertical advection. An adaptive clock whose start, minimum
  and maximum are equal (HRRR v4: 20/20/20) imports as a fixed step with
  `terrain_clock = "pinned"` and the acoustic substep count WRF derives
  for it (6 for HRRR's grid at 20 s, where its namelist spells 4). The
  import report lists each substitution. The namelist importer also
  accepts 43 inert `&time_control` output-stream settings it refused.
- `[static] source` selects a published static file. HRRR configurations
  take the pinned operational CONUS static file by default, on its native
  grid and contained cuts; soil, land use, terrain, monthly vegetation,
  lakes and drag fields keep the source values, and analyzed vegetation
  fraction comes from the initialization GRIB.
- `terrain_clock = "pinned"` runs `time_step` and `time_step_sound`
  exactly as written when `use_adaptive_time_step = false`. The terrain
  clock and steep-ground substep rule still report what they would have
  done, as advice in their receipts, and apply nothing. `"measured"`
  stays the default.
- New physics selectors, each off or at the WRF v4.6.1 form by default:
  `bl_mynn_version = "gsd_41"` (the operational RAP/HRRR MYNN boundary
  layer, with dew and frost water, mixing length 2, subgrid stratus and
  shallow cumulus, and an optional mass-flux plume population),
  `thompson_version = "wrf_39_noaa"` with its own lookup tables, fetched
  once from pinned public source with hash checks,
  `mynn_sfclay_variant = "gsl_wrf39"`, `fractional_seaice = 1`,
  `ruc_qvg_cold_start = "air"`, `ruc_2m_diagnostic = "log_profile"`,
  `ruc_irrigation = "wrf_45"`, `ruc_snow = "wrf_45"`, `alb_sol = 1`,
  `diff_6th_form`, `diff_6th_factor2`, `mp_zero_out`,
  `upper_wind_limiter_form`, and advection orders `v_sca_adv_order`,
  `v_mom_adv_order` and `h_mom_adv_order` (defaults 3, 3 and 5).
  `bl_mynn_version = "gsd_41"` lowered daytime 2 m dewpoint bias against
  the operational model on a 3 km cut from +0.93/+0.95 K to +0.69/+0.85 K
  at f01/f02. The GSD v4.1 MYNN port is partial.
- `rap-native` fetches and prepares RAP's 13 km hybrid-level columns.
  `hrrr-native` supplies a native hybrid analysis, with the same cycle's
  pressure product supplying the soil column. `woof prep --initial-inputs
  JSON` starts a domain from a separate analysis while every lateral frame
  comes from the boundary source. `use_rap_aero_icbc = true` takes
  aerosol number initial and boundary values from the analysis. HRRR
  plans stage the monthly aerosol climatology in the shared cache before
  forcing transfer, with exact size and SHA-256 checks; dry runs report
  it as pending.
- A domain that is its source's own Lambert grid (for `hrrr-prs` and
  `hrrr-native`, the full 1799 x 1059 HRRR grid) prepares untrimmed, each
  point copying its own source cell. It was refused before.
- MYNN supports WRF mixing length 2 and `scalar_pblmix = 1`. RUC mosaic
  land use and soil (`mosaic_lu`, `mosaic_soil`) and WRF's CLM lake model
  (`sf_lake_physics = 1`) run, off by default.
  `zadvect_implicit_variant = "wrf_legacy"` selects the older WRF
  implicit vertical-advection split.
- Ensembles: `woof ensemble CONFIG --members N` (also `woof go` and
  `woof run` with `--members N`, or `[ensemble] members = N`) runs N
  members, each from its own source trajectory: the source's operational
  ensemble (`gefs` for `gfs`, `aigefs` for `aigfs`, `ecmwf-ens` for
  `ecmwf-open-data`), `--recipe time-lagged`, or multi-model members from
  `--trajectories FILE`. A source with no ensemble and no recipe is
  refused before any download, because copies of one forecast have no
  spread. The run draws mean, spread, minimum, maximum, threshold
  probabilities, paintball and postage-stamp maps as members finish.
  Members of matching physics and forcing advance as one batch per card,
  with every product byte-identical to members run one at a time. Packed
  members can carry a parent and its nest. An interrupted streamed nested
  forecast or ensemble continues from its last checkpoint. Random
  perturbations (SPPT, SKEBS, SPP and related switches) are refused at
  every door, because their spread has not been calibrated against
  observations. `woof fetch --source ecmwf-ens` fetches ECMWF open-data
  ENS members p01 to p50 and `--source rrfs-ens` the five public RRFS
  members, which preparation refuses because their files carry no soil.
- `[simulated_radar]` writes native radar volumes (Level II and CfRadial 1
  by default; CfRadial 2 and ODIM optional) and PPI loops while a forecast
  runs, off by default. `woof simulated-radar` replays saved histories;
  `--describe` and `--estimate` report support, memory and output size.
  PPIs draw ZDR, CC and KDP when the volume carries them. Radar colours
  follow the AWIPS reflectivity table and a green-red velocity table;
  `[simulated_radar] color_tables = "classic"`, `woof render
  --radar-colors classic` or `RUSTWX_RADAR_COLORS=classic` restores the
  earlier colours byte for byte.
- A finished forecast is verified against observations by default:
  station dots and scorecards, and MRMS reflectivity and hourly rain
  panels, scored and drawn in Rust. The run waits at most 2 seconds for
  it; downloads and scoring continue in the background, and `woof
  verify-visuals RUN_DIRECTORY` runs it on demand. A verification failure
  never changes a forecast's result; `WOOF_VERIFY_VISUALS=0` turns it off.
  A regional rain scorer adds Rust hourly rain, echo and fractions skill
  score kernels with a native MRMS decoder.
- Comparison sheets draw MRMS and RRFS as reference panels, in a stated
  order. Maps and sections name the model WOOF for files WOOF wrote.
- Multi-card `[devices]` forecasts step their slabs at once under a
  free-threaded Python 3.14 (`python3.14t`); `woof` re-executes once with
  `PYTHON_GIL=0` on such a build. Full HRRR physics on the 1797 x 1057 x
  50 grid: 4 x RTX PRO 6000 130.0 s per forecast hour against 333.8
  before, 8 x RTX 5090 83.8 s. Histories are byte-identical across 2, 4
  and 8 cards and both interpreters.
- `woof fetch --source 20crv3-cf` reads the 20th Century Reanalysis v3
  ensemble mean (1836 to 2015), so a forecast can start from a historical
  date.
- `[physics_params]` (or `WOOF_PHYSICS_PARAMS`) applies a named set of
  physics parameter values, recorded in the run's identity. Default runs
  are unchanged.
- Generated adaptive nests declare a maximum step growth of 5 percent,
  and `woof check` names a nest whose growth is above 5 (WRF's own nest
  value, 51, ended a nested forecast with a non-finite vertical velocity).

Fixed:

- Isobaric heights no longer read high: each pressure-level height had
  paired a layer's mean height with its mid-level pressure (500 hPa read
  5.3 m high on a 3 km frame). The fix reaches height charts, pressure
  planes, soundings, post-processed files, ML export, the moving-nest
  tracker and GNSS-RO data assimilation. Answers change for every
  isobaric and sounding height product.
- RUC soil water no longer refills a dry top level at the WRF v4.6.1
  rate. `ruc_soilprop` defaults to `"wrf_45"`, the operational RAP and
  HRRR form; in one cycle 2 m dewpoint bias against stations went from
  +1.16/+1.59 K to +0.92/+1.22 K at f01/f02. `"wrf_461"` reproduces the
  earlier output. RUC also runs its water branch on lake cells when the
  lake model is off. Answers change for every RUC run.
- Legacy RRTMG longwave applies each stratospheric optical-depth
  correction once; parallel bands had raced on shared outputs. Legacy
  RRTMG shortwave follows WRF on columns with no layer above the
  troposphere switch, where it had read stale memory. Answers change.
- Fifth-order vertical scalar transport no longer creates mass: a 12 h
  3 km forecast had gained 181,000 t of cloud ice through its zero clamp,
  now 25 t. Order 3, the generic default, is unchanged.
- HRRR-configuration runs: surface shortwave excess against HRRR fell
  from about +31 to +4 W/m2 on a full-grid cycle, and the afternoon 2 m
  dewpoint bias came down from about +0.5 to +0.8 K to HRRR's own on two
  cycles, with 2 m temperature error unchanged. RUC keeps prescribed
  leaf area on those paths, and the Q2 cap applies over land and water
  under the logarithmic 2 m diagnostic.
- MYNN initializes turbulent moments from water vapour, as WRF does, and
  a physics template's own parameters win over its component options.
- An HRRR-native start no longer refuses when the source's top moist
  level sits a fraction of a millipascal above the model top. Native
  hybrid analysis can initialize at its own model-top interface.
- Nested forecasts: a nest keeps its fresh CFL after an output alarm on a
  full step, a nested health failure is retried at most twice from a
  verified checkpoint with a lowered step ceiling, and each retry is
  written to the receipt.
- Multi-card forecasts: the GPU memory watcher no longer stalls the
  forecast (a busy 8-card nested run went from 130.5 to 8.0 s per
  forecast hour), cross-NUMA halo copies are staged, slab threads run on
  their card's local CPUs, halo seams move in one launch each, history
  writes select the owning card, split domains pass orographic and
  topographic wind inputs to each tile, and admission prices MYNN, RUC,
  microphysics and boundary workspaces.
- Process start to first output on a 1797 x 1057 x 50 case fell from
  113.8 to 26.6 minutes with identical output, and such cases run within
  the usual 1,024 open-file limit. High-resolution static preparation
  holds about 160 MiB per reader instead of climbing to 322 GiB, with
  identical fields. GFS preparation budgets its decode against host
  memory.
- Preparation honours explicit worker counts, runs host interpolation and
  prepared-file writes in Rust workers, prepares grids larger than a
  card's workspace on that card, and starts split forecasts from the
  first boundary interval.
- More host work runs in Rust with unchanged bits: hex geometry and
  initialization checks (a 157,859-cell geometry job from 28.46 to
  0.223 s), observation scoring, Noah soil liquid water, health scans,
  ozone interpolation and prepared-store hashing. Legacy RRTMG frees
  326 MiB to 5,145 MiB of unused ozone grids.
- The shared NetCDF reader accepts arrays above 134,217,728 values and
  signed and unsigned 64-bit coordinates; compressed NetCDF-4 files with
  dense attributes read without a checksum mismatch. GRIB2 readers keep
  complex-packed all-missing fields as missing.
- Two WOOF versions on one machine no longer overwrite each other's Rust
  bridges: a release stages its bundle in its own folder under
  `~/.woof/bridges/`, and `woof doctor` names the folder in use.
- A completed forecast keeps its exit status and final digest when
  another process deletes history frames during the run. Simulated-radar
  requests survive preparation. Forecasts run one after another in one
  process release their microphysics and land tables.
- Windowed products (6 h precipitation and similar) on latitude-longitude
  grids, such as a WOOF Global map, no longer streak across the date line
  or shrink on a regional crop.
- High-resolution geography fetches serialize shared cache entries and
  verify hashes before reuse; damaged packaged tables in the user cache
  are repaired by verified replacement.
- A WPS namelist whose `ref_x`/`ref_y` name the grid centre imports to
  the same bytes on Linux and Windows.
- A packed data-assimilation step resumed with `--resume-ensemble`
  reproduces the uninterrupted run, and the radar observation operator no
  longer zeroes graupel in the model state.
- Scientific documentation separates code verification, solution
  verification and validation against observations; old physics profile
  IDs are accepted as aliases.

## 1.0.2 (2026-10-02)

WRF-fidelity fixes correct moisture pressure terms, edge vertical velocity,
diffusion and map factors, and the 2 m humidity cap. Forecast answers change.

New:

- `[devices]` in a single-domain or tree config, or `woof go --devices N`,
  splits a forecast across cards, with per-card memory checks and an
  execution receipt. `domains` selects split grids, defaulting to all;
  split nests take forcing each parent step and return two-way feedback
  to split parents. `woof sim --devices N` or `--devices-table` sets a
  prepared forecast's split without changing its configuration.
  `woof check CONFIG --devices N` prices every card, grid and pinned host
  store, exiting 2 for an unknown VRAM budget. Frames reach the host while
  the model steps on. Split parents over resident nests, moving nests and
  late-starting split grids are refused. Split grids refuse Noah mosaic
  and slope radiation (`slope_rad = 1`) before allocation, naming the
  missing state; resident grids retain both. Splitting is off by default.
- `woof run-plan` starts GFS and native HRRR single domains and trees from
  the first posted hours, as `woof go` does. Both start single `hrrr-prs`,
  `rap`, `rrfs`, `icon-eu` and `gem-gdps` domains the same way. A `[tiles]`
  root, including `woof cyclone-setup` trees, waits at each boundary seam,
  instead of for the whole cycle. Output is unchanged. An earlier forecast
  failure keeps its own error beside any later input timeout.
- `WOOF_FETCH_POLICY=aws` pins sources with an AWS host to that host without
  NOMADS fall-through; sources with no AWS host retain their usual host.
  `latest` selects the newest cycle whose first hours are on AWS;
  `--whole-cycle` retains the whole-cycle rule. Forecasts still stream from
  their first posted hours. Unset, fetching is unchanged. `woof fetch`
  probes hosts refusing HEAD with a one-byte GET.
- `woof import-namelist` accepts `domain_wizard`, `mod_levs`, `plotfmt` and
  bare `30s` geography, and fills 17 of 33 formerly required keys from WRF
  and WPS defaults. Unknown sections are refused by name.
- `diff_opt = 1` runs WRF's coordinate-surface horizontal diffusion with
  `km_opt` 2 or 4 and either `mix_full_fields` setting, including restarts
  and streamed forecasts. It is off by default (`diff_opt = 2`).
- `topo_wind` runs under YSU, excluding BEP and BEP+BEM;
  `gwd_opt = 1` or `3` runs KIM or GSL gravity-wave drag under every PBL
  scheme. GPU column checks match WRF 4.7.1 bit for bit. Static preparation
  adds orographic statistics from WPS geography, and namelist imports keep
  both keys. Orographic statistics are byte-identical on Linux and Windows.
  A streamed `[tiles]` domain stops at its first drag call.
  Both options are off by default.
- `woof ml-export` converts regional histories, converted hex frames,
  global tapes or their ZIPs into one Zarr store per domain. It offers
  WeatherBench 2's 13 pressure levels, ERA5's 37 or model levels, ERA5
  and WeatherBench 2 names and units, earth-relative winds, a
  `below_ground` mask over ERA5's below-ground fill, an optional regular
  latitude-longitude grid and a ZIP that opens in place. Levels above the
  model top are omitted and listed. `xarray.open_zarr` works with
  zarr-python 2.18 and 3. On Windows, ZIP history files with WRF's colon
  filenames unpack with underscores; see `docs/ml-export.md`.
- GPU preparation rotates winds, interpolates vertically and builds the
  Thompson cold start with the CPU route's arithmetic, matching its
  prepared arrays. Forecasts prepared on the card change. A full HRRR
  forcing preparation took 154 s instead of 640 s.
- Acoustic, advection, horizontal diffusion and per-step glue kernels move
  less memory, with byte-identical output. The horizontal diffusion change
  alone reduced an hour of an 800 x 600 x 50 forecast from 95.7 to 88.4 s
  on an RTX 5090.

Fixed:

- Legacy RRTMG longwave radiation keeps the correct spacing above the
  model top. A pressure guard had compressed valid layers, changing their
  temperatures and heating. Forecast answers change.
- `woof go --cycle` accepts an exact match to a prepared bundle,
  checkpoint or declared forcing's actual initial time, recording a no-op.
  Conflicting or unreadable input times remain refused. Forcing fetched by
  the run is checked after acquisition and before preparation.
- Every shipped profile and configuration leaving `moist_cq` unset applies
  WRF's moisture correction to pressure terms, including passive vapour
  with microphysics off. Dry states bypass it; an explicit setting wins.
  Unmatched configurations had omitted it, and WSM6 and Kessler profiles
  had disabled it. Forecast answers change.
- The dynamical core corrects vertical-velocity damping and float32
  rounding, geopotential tendencies at open and specified outer rows,
  vertical advection at an open model top, mapped open-boundary map
  factors, and diffusion's sixth-order filtering, boundary deformation,
  outer-row TKE and prescribed surface heat flux. Routine output words
  are checked against compiled WRF 4.7.1. Forecast answers change.
- Surface vertical velocity at open and specified edges uses WRF's
  clamped terrain slope. Copying the interior slope outward had doubled
  its terrain-following term there. Periodic domains and interior cells
  are unchanged; edge answers change.
- Land points cap 2 m humidity at 1.05 times the lowest model level's
  vapour after the surface schemes, as WRF's surface driver does.
  Answers change for 2 m humidity.
- WRF `wrfinput` starts initialize unfrozen Noah soil liquid water from
  soil moisture and terrain-following vertical wind from surface flow,
  instead of retaining zeros. First-hour latent heat flux RMSE against WRF
  fell from 239 to 0.4 W/m2 on a 3 km comparison. With `usemonalb` off,
  Noah keeps WRF's seasonal background albedo instead of the file's monthly
  albedo. Answers change for these forecasts.
- `woof downscale` children of saved runs, including `--point`, build
  terrain, land use and soil at their own spacing, using Copernicus GLO-30
  terrain at 1 km or finer. Parent states and every boundary frame are
  blended and rebalanced as WRF's `ndown` does, within a few float32
  epsilons of compiled WRF 4.7.1 on column checks. A WPS_GEOG tree is
  required (`woof fetch-geog` or `--geog-root`); a missing tree is refused.
  `--parent-terrain` retains the old route, and `[static]` records the
  choice. Answers change for these children.
- Downscaled children and DA nests take steep-terrain acoustic substeps
  and the `epssm` floor from their own terrain, keeping automatic parent
  choices. Lower explicit `epssm` values are refused. Answers change when
  the child's terrain needs the rule and the parent's terrain did not.
- Adaptive steps land on history, radiation, cumulus, surface and
  boundary-layer times; history intervals need only be whole seconds.
  Prepared forecasts honor adaptive history alarms and delayed domains
  start on time. Answers change where those times fell between steps.
- Disk estimates count each domain's physics fields, `history_vars` and
  output window. Trimmed runs that fit start; insufficient space is
  refused before starting.
- BEP+BEM workspace estimates count urban columns, including forecasts
  starting while their source posts, keeping a forecast that fits on the
  card. Configuration checks explain their upper bound.
- A resident nest under a streamed or split parent restores from the
  shared scratch arena without a `KeyError`.
- Streamed final-state digests use the resident forecast's model time.
  Fractional adaptive steps no longer leave identical forecasts with
  different digests through a 0.27 ms time difference after 3 h.
- Resident, streamed and out-of-core checkpoint writers record the run
  configuration alike. Checkpoints of the same state no longer differ in
  their header.
- CPU-only validation and SASE resource accounting work without CuPy.
  Windows numerical receipts resolve their own paths.

Available since 1.0.1:

- `sf_urban_physics = 1` runs single-layer urban canopy under Noah or
  Noah-MP; `2` runs BEP with YSU or MYJ; `3` adds BEP's building energy
  model. Local Climate Zones and NLCD urban classes are retained. A
  single-layer canopy above the first model level is refused. Urban
  physics is off by default; BEP under YSU applies nonurban drag once.
- `sf_surface_mosaic = 1` runs Noah land-use tiles per cell. With the
  single-layer canopy, `mosaic_urban_canopy = "every_tile"` also treats
  town tiles in mostly rural cells. Mosaic is off by default.
- The UW moist-turbulence PBL (`bl_pbl_physics = 9`) runs on the GPU and
  imports from WRF namelists. `[shared] zadvect_implicit = 1` runs
  implicit-explicit vertical advection with `w_crit_cfl`, including the
  two corrected boundary terms. Implicit advection is off by default;
  answers change.
- Terrain accepts WPS GEOGRID.TBL smoothers or no smoothing through
  `woof domain --terrain-smoothing`, domain static settings or GEOGRID.TBL
  import. `smooth_precision = "wps-float32"` or
  `--terrain-smoothing-precision` matches default `geogrid.exe` smoothing;
  float64 remains the default.
- WRF namelists retain `history_begin`, `history_end`, `smooth_cg_topo`,
  `topo_shading` and `slope_rad`, and imports name all unsupported keys
  together. Restarts can change history windows where cadence can change.
  WUDAPT Local Climate Zones import with their urban land cover.
- Byte-identical physics speedups remain included: per call, legacy
  RRTMG 7x, RUC 7 to 22x, Noah-MP 5.8x, MYNN 4.5x, NSSL 1.9 to 3.1x,
  P3 1.5 to 2.2x, RTE-RRTMGP 1.6x, Thompson 1.3 to 1.6x, Morrison
  1.2 to 1.5x, and Milbrandt-Yau, Kain-Fritsch, New Tiedtke, Shin-Hong
  and Grell-Freitas 1.1 to 1.5x. Dycore bookkeeping and nest forcing
  use fewer launches.
- `[shared] adaptive_nest_lattice = true` selects the root step with the
  fewest nest cell-steps; the three-domain 250 m comparison was 6% faster.
  It is opt-in and changes answers.
- `woof fetch` takes posted leads in order and records their first
  availability or an already-up marker; late leads exit 75, AIGFS waits
  for its GDAS donor, and events carry every source's leads.
  GFS, native HRRR and mapped-source trees prepare their start and nests
  first, then stream later boundaries; storm-following trees start at
  that head too.
  `woof sources` shows posting schedules and lateness budgets; fetch
  `latest`, `--readiness` and `--whole-cycle` remain available, and
  `woof go --cycle` selects the cycle. HRRR DA uses expected posting
  times, and `latest` probes AIFS f360 from +5 h 26 min. Config preparation
  can pin its CPU or GPU backend with `woof run --preprocess-backend` or
  `[case_data] preprocess_backend`, and `--preprocess-workers` sets decode
  concurrency. A 48 h HRRR decode on 24 cores took 140 s instead of 480 s.

## 1.0.1 (2026-10-01)

The engine's speed work, forecasts that start before their inputs finish
posting, and the fixes made since 1.0.0.

New:

- Faster physics, output byte-identical: legacy RRTMG radiation about 7x
  faster per call (product-suite forecasts up to 13% faster), RTE-RRTMGP
  1.6x faster per call, MYNN about 4.5x faster per call, and RUC land
  surface as six fused kernels instead of up to 3,000 launches (7 to 22x
  faster per call). The dycore step and nest forcing make fewer launches
  and host waits (nest forcing takes 25% less time).
- `WOOF_PHYSICS_MEGAKERNEL=1` runs the physics glue as a few fused kernels:
  a 100 x 80 default-suite step is 1.12x faster and forecasts are
  byte-identical. It is off by default, and a receipt names it when on.
- `[shared] adaptive_nest_lattice = true` picks the adaptive outer time step
  with the fewest nest cell-steps (6% faster on a three-domain 250 m tree).
  Opt-in: answers change.
- Sources are fetched as they post: `woof fetch` takes each forecast time as
  soon as a host has it, `--cycle latest` needs only the first ones, a time
  that passes its late limit exits 75, `--whole-cycle` keeps the old rule and
  `--readiness` says whether a run can start. `woof sources` shows each
  source's posting schedule and lateness budget.
- Domain trees from HRRR pressure levels, mapped sources and GFS prepare
  their start time and nests first, then one boundary interval at a time, and
  the forecast starts on that head, waiting at any interval not yet prepared.
  Output is identical to waiting for the whole preparation.
- The source decode uses every core (`woof prep --preprocess-workers` sets
  the count): a 48 h HRRR decode on 24 cores took 140 s instead of 480. Prepared arrays
  are unchanged.
- GEM GDPS, and every regular latitude/longitude source, decodes only the
  window its domains read: a 6 h GDPS preparation took 32 s and 1.5 GB of
  memory instead of 175 s and 12 GB.

Fixed:

- With `hypsometric_opt = 2`, which `woof domain` writes, a CPU-prepared
  state takes glibc's `log1pf` on every machine, so it no longer differs in
  the last bits on AVX-512 machines (the 1.0.0 known issue). The default
  hybrid coordinate and the preparation's exp, log and pow are also the
  same on every machine now.
- Under the adaptive clock, the steep-terrain cap on `max_time_step` comes
  from three-hour runs of the adaptive clock itself: a 2.25 km ridge under a
  24 m/s crest wind keeps 30 s and a 3 km CONUS domain keeps 24 s up to
  30 m/s, where 1.0.0 capped them shorter.
- `--cycle latest` waits each publisher's measured delay for that cycle hour
  and no longer skips posted cycles of seven sources. ECMWF's "slow down"
  answer is retried for up to 10 minutes.
- An AIFS forecast starting after f000, and a GEM GDPS window starting after
  f000, now prepare: the land mask and terrain come from the cycle's f000.
- A storm-following nest's 1 h rain draws at the hours it moved, and ground
  it moves onto starts from the parent's rain total.
- A nest that starts after the forecast draws live and through
  `woof render`, where every frame was refused.
- A forecast waiting for a boundary interval says so on its heartbeat,
  progress file and events, and `woof go` no longer stops it after 120 s.
- Two card preparations of the same inputs now publish identical prepared
  caches; per-run measurements stay in the receipt.
- In a cloud-cover picture, clear sky under the first level (10%) draws
  nothing, so the map shows through instead of a white sheet.
- Hex and global maps and cross-sections name their model, WOOF Hex and
  WOOF Global, in the line under the title, where they said WRF.
- The global model's quickstart configurations name the `woof` commands to
  fetch its analysis and run it.
- The identity texts name WOOF (the 1.0.0 known issue): the pin tables
  `woof global pins` and `python -m woof.globe.spectral pins` print, and the
  hex model's contract texts and messages. They carry new ids (global pins
  v3, Level-3 pins v2, hex adapter contract v3) and no arithmetic moved.
  1.0.1 reads the 1.0.0 ids as the same arithmetic, so a global checkpoint,
  export or receipt written by 1.0.0 resumes and validates.
- A global receipt's `libraries` block records the `recast-woof` version.
  1.0.0 receipts recorded `recast-woof-data` and not the package itself.

## 1.0.0 (2026-09-29)

Recast WOOF 1.0.0 is the regional engine of release 2.8.0 and the fixes made
since, under the WOOF name, with the hex and global models inside it and the
next plots.

New:

- One install, `pip install recast-woof`, carries the regional model (`woof`),
  the hex model (`woof hex`, preview) and the global model (`woof global`,
  preview). One version covers all three.
- The Python package is `woof`, the command is `woof`, the table companion is
  `recast-woof-data` and settings are spelled `WOOF_*`. Settings spelled
  `GPUWM_*` keep working.
- Plots take the shape of their domain: a square or tall domain fills the
  picture instead of leaving white space, the header runs the full width, the
  colour bar matches the map's length, wind barbs are larger and place names
  are drawn on every domain. County lines are left off at continental scale.
- `woof render --diff A_RUN B_RUN` draws any product as run A minus run B on a
  zero-centred colour bar, frame by frame at each valid time both runs hold.
  Runs on different grids or times are refused by name.
- `woof hex` runs on any NVIDIA GPU that can run its kernels (compute
  capability 7.5 and newer, with a CUDA 13 runtime). Each run's receipt
  records whether the card is anchored, meaning its architecture's numerical
  contract was measured against the reference card's: the RTX 40 series and
  the L40S (sm_89) are anchored, as are sm_86 (the RTX 30 series) and sm_120
  (the RTX 50 series). Any other card runs unanchored, and its receipt says
  so. `woof hex doctor` names the card, its compute capability and whether
  it is anchored.
- The global model reads its trace-gas and ozone climatology from a shipped
  table instead of the RFMIP input file; its forecasts are unchanged, bit for
  bit.

Fixed:

- A forecast from HRRR (native or pressure levels), ICON-D2 or a mapping that
  declares cloud water, rain, ice, snow and graupel now brings them in through
  its outer edges, instead of water vapour alone, so the analysed cloud and
  snow no longer drain out of the domain. Sources that publish none, such as
  GFS and ERA5, are unchanged. A forecast started from WPS met_em files or
  from wrfinput and wrfbdy files keeps water vapour alone at its edges, as
  WRF's real.exe writes them.
- Snow-covered land whose analysed top soil is more than 30 K colder than the
  snow surface, as older HRRR analyses carry under western snowpack, now
  starts with its soil rebuilt from the skin temperature down to the deep soil
  temperature. On a 2017 Idaho case the 2 m temperature bias at snow-covered
  stations over the first 3 hours went from -2.5 K to -0.2 K.
- A nested domain on its parent's vertical levels, including one spawned or
  moved during a run, now gets the same pressure correction as the outer
  domain. Its base state was held at single precision, which zeroed that
  correction.
- A nest spawned during a run is checked against the card's free memory
  before it is built. A card that cannot hold it stops the run with a message
  naming the nest's sizes and the memory free, instead of a CUDA out-of-memory
  error part-way through. Moving a nest from Python now stages through host
  memory by default, instead of holding the old and the new nest on the card
  at once.
- A forecast prepared with engine release 2.8.0 still runs, on
  water-vapour-only edges (it says so in one line) and with the soil it was
  prepared with. Prepare it again to get the fixes above.
- A forecast too big for the card's free memory is refused before anything is
  allocated, naming what it needs and what the card has, instead of stopping
  in a CUDA out-of-memory error part-way through. `woof run` (one domain or
  a domain tree, before anything is downloaded), `woof downscale`, the
  prepared and domain-tree forecasts and the loaders price the state,
  physics and boundary tables first, and `--no-memory-gate` skips the check
  wherever a forecast runs. A pinned `[tiles]` tiling that does not fit
  names the largest tile that does.
- Every memory check prices the tables that carry a source's cloud and
  precipitation at the edges: the `[tiles]` decision, the check before a
  forecast is built, the card reservations of `woof stream` and `woof
  multi-run`, and the host memory a streamed forecast keeps its edges in.
  They priced water vapour alone, so a HRRR-forced run could be let onto a
  card or a host that could not hold it. `woof check`, `woof run-plan
  --estimate` and the sizing table of `woof domain` count the same tables in
  every figure they print.
- A `woof run` preparation on the card prices the memory pool's reserve at
  1.25 times its arrays instead of 1.20, which a measured run exceeded, and
  `woof check` prices it the same way.
- A `woof run` domain tree whose nest starts after the forecast and streams
  through `[tiles]` now runs past the nest's start, where it stopped at the
  nest's first step. A nest that starts late is checked against the card's
  free memory before it is rebuilt at its start, and no longer holds two
  copies of itself in memory there.
- A domain finer than 1 km made by `woof domain` with no physics named now
  runs Thompson microphysics with MYNN and RUC instead of the source's YSU
  and Noah default. Scored against stations and ceilometers on marine fog
  days at 750 m, that suite kept more coastal fog and low stratus (stratus
  CSI 0.71, against 0.52 with Noah and 0.55 with YSU and Noah). This is
  limited observation evidence: the selection record publishes neither a
  case count nor a reproducible score receipt. A source whose soil RUC
  cannot start from keeps its own default.
- `woof domain` refuses a RUC land-surface suite on a source whose soil RUC
  cannot start from (GEM GDPS publishes one soil layer and RUC needs two),
  instead of leaving the refusal to the preparation after the download. A
  `--source hrrr` domain with nests now runs a RUC suite.
- `woof local-da` on a rung finer than 1 km with no physics named now runs
  Thompson with MYNN and RUC, as every other door does at that spacing,
  instead of the source's YSU and Noah default. A published local DA case on
  `--source hrrr` now launches, where it was refused as an incomplete roster.
- A nested domain no longer gets stronger sixth-order damping than its
  parent. A suite that sets `diff_6th_factor` below 0.10 on the outer grid
  wrote 0.10 on its first nest.
- A forecast with nests that names its physics suite now runs from every
  source, with that suite on the outer grid and the nests as `woof domain`
  wrote them. On every source but GFS and ERA5 it was refused after the
  download and the preparation.
- A stock-WRF export handed no physics choice writes the schemes its
  preparation was made with into each wrfinput and wrfbdy, instead of the
  WSM6 and Dudhia values of the bundled reference file.
- Under the adaptive clock, a 3 km domain over steep, high ground under a
  strong crest-level wind has its `max_time_step` capped where a longer step
  was measured to stop. A 3 km CONUS domain keeps the default 24 s under a
  20 m/s crest-level wind and is capped at 15 s from 30 to 40 m/s. A cap
  only ever shortens the step.
- A native `hrrr` configuration with no route namelists beside it now runs:
  the run writes them from the configuration. One the route cannot carry is
  refused by `woof go --dry-run`, where it used to pass the dry run and fail
  seconds into the real run.
- `woof warm-kernels --all-profiles` warms all 28 shipped physics suites. A
  suite that still fails is named with its remedy and the pass goes on to the
  rest, where the first failure used to stop it.
- `woof cycle --parent-kind mpas-cuda` checks the hex mesh against the card's
  free memory before the first leg, and refuses a mesh the card cannot hold
  with both numbers, where it used to fail inside the forecast worker.
- `woof cycle --parent-kind mpas-cuda` runs against an MPAS port checkout in
  the port's current package layout. The forecast worker imported only the
  package's older name, so such a checkout passed the memory check and then
  stopped at its first import. A checkout holding neither package is refused
  by name.
- A prepared DA cycle's memory check (`python -m tools.da_cycle_prepared`,
  which the storm nowcast also drives) counts each leg's analysis, sized the
  way the solve sizes its chunks, and each member perturbation's FFT work
  areas, which are now released after each draw instead of staying on the
  card.
- A state prepared on the CPU and the Python map projections no longer
  depend on NumPy 2.5's AVX-512 math, which most cloud Linux machines run:
  the prepared pressure takes glibc's `powf` on every machine, and the
  projections take tan, atan, log, exp and pow from the C library, as the
  native tools do. With `hypsometric_opt = 2` one step still does (see
  Known issues).
- `woof render` imports each frame once instead of twice. Every picture is
  byte-identical; the nine long windows of a 37-frame run took a quarter of
  the CPU time.
- The 10 m wind maximum pictures are drawn from the stored maximum
  (`WSPD10MAX`) when a history carries it. From an hourly history without
  one they are titled as the largest hourly snapshot, where they called the
  top-of-hour wind a maximum.
- `simulated_ir_satellite` drawn from a wrfout shows the model's cloud tops.
  Its cloud optical depths were a thousand times too small, so most cloud
  showed the ground's temperature; it now matches WRF-Python's cloud-top
  temperature to 2e-5 K in every column.
- A domain tree whose configuration carries a `[perturbation]` block now
  prepares from native HRRR, HRRR pressure levels, the other mapped sources
  and ERA5 as it did from GFS, and the forecast applies the bubbles at its
  start. Those preparations used to refuse the block.
- `woof hex doctor` reports a bridge that is present but not executable as a
  gap and prints the `chmod` that fixes it, instead of reporting it found.
- `woof hex render` reads the renderer's catalog rows, which gained a sixth
  field in release 2.8.0. The hex model on its own refused every render
  against that renderer with "produced no catalog rows".
- A `woof hex` forecast's hour-0 frame carries a real 2 m humidity and
  surface pressure. It published a 2 m humidity of 0 and a surface pressure
  of 100000 Pa in every cell, so the hour-0 2 m dewpoint map was drawn from
  zero humidity while every later hour was right.
- Hex receipts name the machine by a salted digest, never its network name.
- The global model's level weights take pow and exp from the C library, so a
  configuration's identity, which checkpoints and receipts record, no longer
  depends on the CPU's vector math. With numpy 2.5 on an AVX-512 machine every
  shipped global configuration had a different identity.
- `woof global doctor` exits 0 on a correct install. It graded two engine
  functions that no documented command reaches as gaps and exited 1; both
  now print as optional notes, and calling either still refuses by name.
- The global model's six observation decoders (`rw_atms`, `rw_gnssro`,
  `rw_ndbc`, `rw_igra2`, `rw_amv`, `rw_wis2`) ship in WOOF's bridge bundle,
  which now carries 34 programs and libraries. `woof global doctor` grades
  all fourteen Rust doors against WOOF's own pins and exits 0 on a clean
  install, and `woof global fetch-doors` says there is nothing for it to
  stage.

Known issues, each fixed in 1.0.1 for the reason it names:

- A configuration with `hypsometric_opt = 2`, which `woof domain` writes,
  still takes NumPy's float32 `log1p` when it is prepared on the CPU, so on
  a machine with AVX-512 its prepared `al`, `alt` and `p` can differ from
  another machine's in the last bits. The fix is made in the engine and
  ships in 1.0.1: it changes prepared bytes, and 1.0.0's release checks ran
  on the engine before it, so it goes in with the next engine re-point
  and its checks.
- Two kinds of identity text still print the engine's earlier name: the
  pin table `woof global pins` prints, and the contract texts `woof hex
  forecast --preflight` prints. Their bytes are hashed into every global
  pin and every hex receipt, so a changed word changes every digest, and a
  global checkpoint written before would stop resuming. They keep their
  bytes in 1.0.0 and are reworded in 1.0.1.
