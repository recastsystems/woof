# `hrrrv5` and NOAA's RRFS v2

`--physics-suite hrrrv5` runs NOAA's own suite, the MPAS model that becomes HRRR version 5: the schemes of the RRFS fork of
MPAS (MPAS-Model 1d6e370e and 44c0849) with NOAA's workflow settings (rrfs-workflow 570c81f). With NOAA's settings and
strict numerics it was compared with the Fortran, value by value, on global meshes of 120 and 60 km
([what was run](mpas-compatibility.md)).

A plain run changes these parts of it. Each has its reason and its setting; `--noaa-settings` on `regional`, `country` and
`forecast` sets all of them to NOAA's.

| Part | A plain `hrrrv5` run | NOAA's | One setting alone |
|---|---|---|---|
| Microphysics | TEMPO v3.2.5, with a hail category | TEMPO v3.0.3 ([what differs](tempo-versions.md)) | `--physics config_tempo_version=v3.0.3` |
| Coding errors in MYNN, TEMPO, Grell-Freitas and the first radiation call | corrected ([the list](manual/mpas-physics-seam.md)) | kept | `--physics-mode exact`, which also takes TEMPO v3.0.3 |
| Melting of thin snow | the HRRR's: a few per cent of snow no longer hold the whole cell at freezing | RUC's as in the fork ([both forms](physics-suites.md#inputs-a-suite-needs)) | `WOOF_HEX_RUC_SNOW=ruclsm` |
| Transpiration of crops, grass and forest | by leaf area: a canopy of leaf area 2 or more transpires at 0.8 of the potential rate, as RUC's authors' own alternative has it | 0.40 for crops and grass and 0.55 for forest until the leaf area passes 4 ([both forms](physics-suites.md#inputs-a-suite-needs)) | `WOOF_HEX_RUC_TRANSPIRATION=ruclsm` |
| Water between RUC's snow, soil and air | closed: melt of patchy snow reaches the ground, the soil takes dew once and gives the vapour the air receives, and `udrunoff` holds what drains at the bottom | melt of patchy snow is weighed by the cover twice, dew enters the soil twice, wet bare soil gives up to 1.6 times what the air receives, and the drainage is in no output ([both forms](physics-suites.md#inputs-a-suite-needs)) | `WOOF_HEX_RUC_WATER=ruclsm` |
| Heat between the soil and the skin under plants | passes through the plants: 85 % of grassland, crops and forest and 50 % of shrubs and tundra have their conductance, 10 W/m2/K, in series with the soil's; towns, deserts and ice have none | the bare soil's conductivity under any plants, so on calm clear nights the soil holds the skin up ([both forms](physics-suites.md#inputs-a-suite-needs)) | `WOOF_HEX_RUC_GROUND_COVER=0` |
| Vapour over wet ground, heat between dry and wet soil, heat of dew and frost | wet ground holds the vapour of saturated air, the soil keeps the heat that crosses from a dry into a wet layer, and the skin gets the heat of all the dew, and of all the frost on snow | wet ground holds 2 to 8 % less vapour and gives 5 to 10 % less in the sun, heat is lost or made between layers, and the skin gets the heat of a part of the dew and of the frost on snow ([both forms](physics-suites.md#inputs-a-suite-needs)) | `WOOF_HEX_RUC_GROUND_STEP=ruclsm` |
| Soil water from four layers (GFS, GEFS, IFS) | the column keeps the source's water, moved onto RUC's soils | about a third less in the top metre ([amounts](rrfs-init.md#rucs-soil-from-four-layers)) | `WOOF_HEX_RUC_SOIL_STEP=1d6e370e` |
| Snow depth at the start | the source's own depth | every snow at 200 kg/m3 ([starts](init-sources.md)) | `WOOF_HEX_SNOW_DEPTH=mpas` |
| Snow on the ground over the US at the start | with gpuwm 3.1 the national snow analysis, carried to the hour of the start ([starts](init-sources.md#snow-on-the-ground-over-the-us)) | the source's | `WOOF_HEX_SNOW_DEPTH=mpas`, or `WOOF_HEX_SNOW_ANALYSIS=off` alone |
| Cloud of a start whose files have it under names NOAA's start does not read (IFS) | read | none | `WOOF_HEX_SOURCE_CLOUD=off` |
| Drop, cloud and ice counts where the source has mass alone (GFS), at the start | made from the mass | zero, which TEMPO reads as the largest drops it allows | `WOOF_HEX_START_NUMBERS=zero` |
| Faults in the text of the start and edge programs | seven are repaired, each under a name ([the list](start-corrections.md)) | the programs' text as NOAA has it | `WOOF_HEX_START_REPAIRS=none` |
| Open water between HRRR's sea ice | each ice cell takes how much of it is covered from GFS ([ice](start-corrections.md#ice)) | HRRR's yes or no: closed ice | `WOOF_HEX_SEA_ICE_SHARE=off` |
| Ground above the source's own, from a source on pressure levels (GFS, GEFS, IFS, AIFS), at the start | its temperature falls with height as the source's air does, by 6.5 K per km at most ([starts](init-sources.md#ground-above-the-sources-own)) | 6.5 K per km everywhere | `WOOF_HEX_RIDGE_TEMPERATURE=fixed` |
| The same counts at the edge of a region | made from the mass | zero: a ring of false echoes with GFS ([numbers](rrfs-init.md#what-this-matrix-proves-on-boundaries-and-where-the-default-differs)) | `--boundary-recipe noaa` |

The option keeps a word or a setting that the line names itself, so one part can be compared alone:

```bash
woof hex regional --point 41.6,-93.6 --cycle 2026-07-28T12 --hours 6 --work-dir run --noaa-settings
WOOF_HEX_RUC_SNOW=hrrr woof hex regional --point 41.6,-93.6 --cycle 2026-07-28T12 --hours 6 --work-dir run --noaa-settings
```

`forecast` starts from an init that is there already, so on it the option sets the first seven rows. `init` and `init-source`
take the others by their own settings.

Three things stay outside the option:

- **Deep-soil temperature.** A region's static file holds ERA5's annual mean, on average 1.6 C warmer over the CONUS than
  the ISLSCP-I field NOAA reads, whose licence is unclear. `--deep-soil-temperature islscp-i` takes NOAA's where the
  geography folder has it ([the difference](rrfs-init.md#deep-soil-temperature-era5-not-noaas-islscp-i)).
- **Lakes.** Small lakes take NOAA's ice map of the day and the Great Lakes NOAA's lake analysis ([ice](start-corrections.md#ice)).
- **Arithmetic.** Fast numerics round differently from the Fortran. They also find z/L in the surface layer where the
  scheme's search gives up and takes its first guess, over snow-covered trees in light wind, 1 in 470 stable land columns of a winter
  night. `--numerics strict` gives the Fortran's words ([fast mode](fast-mode.md)).

`rrfs_v2_dev` and `rrfs_v2_tempo_candidate` are stand-ins from before NOAA's suite ran here. The option refuses them.
