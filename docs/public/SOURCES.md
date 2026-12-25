# Sources at the domain wizard

`woof domain` plans a domain FOR a source. The source decides three
things about the file it emits: the boundary cadence written into the
companion `namelist.wps`, whether the domain has to sit inside a regional
grid, and how far into a forecast the window may reach. All three are
declared in that source's row in the source registry
(`woof/source_adapters.py`), so the wizard reads them rather than
carrying its own table -- and a source added to the registry reaches this
door with no change to the wizard.

List the whole registry with `woof prep --list-sources`, or one row with
`woof prep --show-source <id>`.

## What the wizard plans for today

`--source` takes any registered id or any of its aliases.

| source | aliases | boundary cadence | forecast horizon | native grid |
|---|---|---|---|---|
| `hrrr` | -- | 1 h | f048 | 1799x1059 Lambert at 3 km (CONUS) |
| `hrrr-prs` | `hrrr-pressure`, `hrrr-wrfprs` | 1 h | f048 | 1799x1059 Lambert at 3 km (CONUS) |
| `hrrr-native` | `hrrr-mapped-native` | 1 h | f048 | 1799x1059 Lambert at 3 km, native hybrid levels; same-cycle pressure product supplies analysis soil |
| `gem-gdps` | `gem`, `gdps`, `gem-global` | 3 h | f240 | global |
| `gem-hrdps` | `hrdps`, `gem-hrdps-continental`, `hrdps-continental` | 1 h | f048 | rotated lat-lon at 2.5 km (Canada and the northern United States) |
| `gem-rdps` | `rdps`, `gem-regional` | 1 h | f084 | rotated lat-lon at 10 km (North America) |
| `icon-global` | `icon`, `icon-13km`, `dwd-icon`, `dwd-icon-global` | 3 h | f180 (00/12Z), f120 (06/18Z) | global, 2,949,120-cell icosahedral mesh at nominally 13 km |
| `icon-eu` | `dwd-icon-eu`, `icon-eu-regular` | 1 h | f120 | lat 29.5..70.5, lon -23.5..62.5 |
| `icon-d2` | `icon-2km`, `dwd-icon-d2` | 1 h | f048 | lat 44.0..57.3, lon 0.0..17.3, 542,040-cell icosahedral mesh at nominally 2.2 km |
| `gfs` | `gfs-0p25`, `gfs-0.25` | 1 h to f120, 3 h for a run that goes past it and for cycles before 2021 | f384 | global |
| `gdas` | `gdas-0p25`, `gdas-0.25` | 1 h | f009 | global |
| `gefs` | `gefs-ensemble` | 3 h | f384 | global |
| `gefs-v11` | `gefs-legacy` | 6 h | f384 | global, 1 degree; cycles from 2018-07-27 00Z to 2020-09-23 06Z (`--source gefs` on those cycles selects it) |
| `gefs-v11-flat` | -- | 6 h | f384 | global, 1 degree; cycles from 2017-01-01 00Z to 2018-07-26 18Z (`--source gefs` on those cycles selects it) |
| `gefs-reforecast` | -- | 3 h | f003 to f384 (no f000: `--forecast-start-hour 3`) | global, the GEFSv12 reforecast's five daily 00Z members; land and sea ice from its two surface donors |
| `gefs-reforecast-weekly` | -- | 3 h | f003 to f840 (no f000: `--forecast-start-hour 3`) | as `gefs-reforecast`, the eleven Wednesday members (`--source gefs-reforecast` on a Wednesday selects it) |
| `gfs-pressure` | -- | 3 h | f120 | global, GFS's whole 0.25-degree pressure product |
| `hafs-a` | `hfsa` | 3 h | f126 | the storm's parent grid, or its storm-following grid with `DOMAIN=storm`; name the storm with `--source-parameters STORM=09l` |
| `hafs-b` | `hfsb` | 3 h | f126 | as `hafs-a`, from HAFS-B |
| `aigfs` | `ai-gfs` | 6 h | f384 | global |
| `aigefs` | `ai-gefs` | 6 h | f384 | global |
| `ecmwf-open-data` | `ecmwf`, `ifs` | 3 h | f360 | global, 0.25 degree; what `--source ifs` and `--source ecmwf` fetch for cycles before 2026-10-20 12Z |
| `ecmwf-open-data-0p1` | `ifs-0p1`, `ifs-hres`, `ecmwf-hres`, `ecmwf-0p1` | 3 h | f360 (00/12Z), f144 (06/18Z) | global, 0.1 degree; cycles from 2026-10-20 12Z, and what `--source ifs` and `--source ecmwf` fetch from then on |
| `ecmwf-ens` | `ifs-ens`, `ecmwf-ensemble` | 3 h | f360 | global, one perturbed member (`p01`..`p50`) |
| `aifs` | `aifs-v2`, `aifs-single` | 6 h | f360 | global |
| `rap` | `rap-awip32` | 1 h | f051 | AWIPS 221, 349x277 Lambert at 32 km (North America); what `--source rap` fetches for cycles before 2021-04-26 (`--source rap-awip32` asks for it on any date) |
| `rap13` | `rap-wrfprs` | 1 h | f051 (03/09/15/21Z), f021 otherwise | RAP's own 13 km grid, 953x834 rotated lat-lon (all of North America), 39 pressure levels, and what `--source rap` fetches from 2021-04-26; from 2021-04-26, and the 00 to 09Z runs from 2021-02-22 (experimental) |
| `rap-native-na` | `rap-wrfnat` | 1 h | f051 (03/09/15/21Z), f021 otherwise | the same 13 km grid, 50 native hybrid levels; the same dates (experimental) |
| `rap-native` | `rap-awp130bgrb` | 1 h | f051 | AWIPS 130, 451x337 Lambert at 13.545 km, 50 native hybrid levels (CONUS) |
| `rrfs` | `rrfs-ops` | 1 h | f084 | 1799x1059 Lambert at 3 km (CONUS; HRRR's grid, measured identical) |
| `rrfs-public` | `rrfs-retro`, `rrfs-retrospective` | 1 h | f084 | `rrfs`'s 3 km CONUS grid; NOAA's public RRFS v1 retrospectives only: 00/06/12/18Z cycles from 2023-07-01 to 2023-07-31, 2024-01-08 to 2024-02-08 and 2024-05-02 to 2024-05-31 (experimental) |
| `hrrr-ak` | `hrrrak`, `hrrr-alaska` | 1 h | f048 (00/06/12/18Z), f018 otherwise | 1299x919 polar stereographic at 3 km (Alaska); cycles every 3 h from 2018-07-11 (experimental) |
| `nam` | `nam-12km`, `nam12`, `nam-awphys` | 3 h | f084 | AWIPS 218, 614x428 Lambert at 12.19 km (CONUS); NOAA's AWS archive from 2021-09-16 00Z to the last NAM cycle, 2026-11-03 06Z (experimental) |
| `nam218` | `nam-218`, `namanl` | 6 h | analysis only | AWIPS 218 analyses from 2012-01-01 to NAM's last run, 2026-11-03 06Z, from NCAR's archive, with NCEI as the second door from 2017-04-01; a series of analyses drives the boundaries (experimental). A window may not cross 2013-07-25 12Z, 2017-03-21 12Z or 2019-08-21 12Z, where the model's terrain changed |
| `era5` | -- | 1 h | analysis only | global |
| `era5-l137` | `era5-model-level`, `era5-ml` | 1 h | analysis only | global |
| `20crv3` | `20cr`, `twentycrv3`, `20crv3-member` | 3 h | analysis only | global |
| `20crv3-cf` | `20crv3-netcdf`, `20cr-netcdf`, `20cr-cf` | 3 h | analysis only | global |
| `earth2` | `earth2studio` | 6 h | as far as the model was run (f8784) | 0.25-degree global, or the crop the file carries |

A model's plain name typed at `woof domain` or `woof fetch` means its finest
files on the date asked for: `--source rap` is RAP's own 13 km grid (`rap13`) from
2021-04-26 and the 32 km files before, and `--source ifs` or `--source ecmwf` is the
0.1 degree feed (`ecmwf-open-data-0p1`) from the 2026-10-20 12Z cycle and the
0.25 degree files before. The command prints which files it took and the name that
asks for the other set (`rap-awip32`, `ecmwf-open-data`). A configuration file
keeps the source it was written with: `source = "rap"` in a TOML is still the
32 km files.

`rap-native` preserves RAP's 50 hybrid levels and their explicit pressure
fields. The producer interpolates those levels horizontally onto AWIPS grid
130. Its model lid is 10 hPa; `hrrr-native` has a 15 hPa lid. Both packaged
profiles carry analyzed cloud, ice, rain and aerosol number concentrations.
The older `rap` pressure product remains a separate 32 km source with a
50 hPa uppermost pressure level.

`rap13` and `rap-native-na` read RAP on the grid the model runs on, which
reaches Alaska, all of Canada, Mexico and the Caribbean, so a domain outside
the CONUS can start from RAP at 13 km. `rap13` has the 39 pressure levels of
`rap` (top 50 hPa) with the published specific humidity, and its start also
reads the file's cloud, ice, rain, snow and graupel; its boundary rows carry
water vapour. `rap-native-na` has the 50 hybrid levels of `rap-native`, with
vertical velocity, the five condensates and the droplet, ice, rain and aerosol
numbers. Each hour is about 90 MB (`rap13`) or 255 MB (`rap-native-na`): the
fetch takes only the records the preparation reads, by the index beside each
file. NOAA's archive holds no index beside `wrfnat` before April 2024, and
those files (about 310 MB) are downloaded whole.

### Experimental dry ERA5 preparation

For a standalone specified-boundary dynamics test, set
`WOOF_EXPERIMENTAL_DRY_ERA5=1` when running `woof prep --source era5`
with `--preprocess-backend cpu`. Set `moist=false`, `moist_cq=false`
and `use_theta_m=0`, and disable microphysics, cumulus, radiation,
the boundary layer and the surface schemes. The analysis supplies
temperature, pressure and winds for the initial and boundary states.
Preparation uses zero water loading and the dry equation of state.
The seal carries the opt-in into `woof sim`, which advances dynamics
without a physics driver. This route records the
companion stock-WRF export refusal for `mp_physics=0` in its proof.

The boundary cadence column is the default. `--cadence N` writes another
spacing when the publisher posts every lead of the window at it and the
source's preparation takes it: `gdas`, `icon-eu`, `icon-d2`, `icon-global`,
`gefs`, `ecmwf-open-data`, `gem-gdps`, `hrrr-prs`, `rap`, `rap13`, `rrfs`, `aigfs`,
`aigefs` and `aifs` take any whole multiple of the spacing their publisher
posts (`icon-global` posts hourly to f078, then every 3 h), so
`woof domain --source gdas --hours 9 --cadence 3` writes
`interval_seconds = 10800` and prepares from f000, f003, f006 and f009.
A cadence the preparation does not take is refused by `woof domain`,
`woof fetch` and the `[fetch]` table check before anything is downloaded,
naming the spacing the preparation takes. A spacing whose leads the cycle
does not publish (`--cadence 1` past f078 on `icon-global`) is refused the
same way, naming the lead and the cycle's ladder.

A registered source that is NOT in this list refuses by name and says why:
either its row has no runnable initialization route yet, or its boundary
cadence is not a property of the source at all (`--source mapped` reads it
from the mapping document a caller supplies).

## Regional sources are bounded at plan time

Where a row declares a native grid, the wizard bounds the fitted ladder by
it and refuses a domain that cannot be reached -- before anything is
downloaded. The refusal names the offending point, where that point lands
in the source's OWN index space, and the window the source covers:

```
$ woof domain --point=38.5,-97.5 --card 16gb --root-dx 3 --hours 6 \
      --source icon-eu --cycle 2026-08-17T00 --out kansas.toml
woof domain: ladder 3 cannot be forced by icon-eu even at the minimum
layout (60x48 root): the 60x48 root's point at lat/lon (37.8377, -98.5408)
maps to source index x=-1200.652 y=133.404, and the source covers
x=0..1376 (lon -23.5..62.5) y=0..656 (lat 29.5..70.5); 2989 of 2989 root
mass points are outside it.  icon-eu's grid is centred at (50.00, 19.50)
-- move --point inside that grid, shrink the ladder, or choose a source
whose coverage includes this domain
```

(Verbatim, `gpuwm 2.5.0`, exit 2, nothing written.)

That is the same answer the preparation stage gives on real bytes, in the
same coordinates, arrived at from the registry instead of from a download.
The 2026-08-17 model battery paid a full ICON-EU acquisition and 73
seconds of preprocessing to learn it, and read it as a traceback.

Where the domain fits but the *margined* fetch box overruns the grid, the
box is clamped into coverage and the clamp is reported as an advisory --
`--area` is a coverage check for a regional source, not a crop.

HRRR keeps its own, stricter check: its certified route needs real source
cells outside the target on every side for the interpolation stencil, the
surface-fallback halo and the donor search, so it refuses domains that the
bare grid rectangle would accept.

## Cloud, rain and snow in the air at the start

A run starts with the cloud and precipitation its source publishes, and its edges bring in the same fields at every
forcing time:

| source | cloud water | cloud ice | rain | snow | graupel |
|---|---|---|---|---|---|
| HRRR, HRRR Alaska, RAP (13 km, 32 km and on model levels), RRFS, ICON-D2, GFS, GDAS | by level | by level | by level | by level | by level |
| REFS members (`rrfs-ens`) | the start takes the deterministic RRFS run's, the edges none | the same | the same | the same | the same |
| ERA5 from the Climate Data Store | by level | by level | by level | by level | none |
| ERA5 from Google's ARCO archive | by level | by level | none | none | none |
| NARR | by level | by level | none | none | none |
| GEFS, both versions | by level | none | none | none | none |
| ICON-EU, ICON global | placed | placed | placed | placed | none |
| ECMWF IFS and ensemble, open data from December 2026 | placed | placed | placed | none | none |
| ECMWF IFS, open data from May to July 2026 | placed | placed | none | none | none |
| ECMWF IFS, open data before that | placed where the column holds 0.05 kg/m2 or more | the same | none | none | none |

The files woof reads from the Canadian models, NAM, 20CRv3, the GEFS reforecasts and the AI models hold none of the
five, and a run from them says that its start is clear and its edges carry water vapour only.

ECMWF's open data and ICON's pressure-level files have cloud for the whole column only: the amounts of cloud water, cloud
ice and rain (ICON's snow too), and the low, middle and high cloud cover. "Placed" means that a cell whose cover is at least a half has that amount of cloud in the moistest
layers of each height band, which are brought to saturation, and that the rain lies below the cloud. The older files give
total water less water vapour, and no cover.

An ERA5 file fetched by an older release holds no cloud, and the run says so at its start. Fetch it again with `--force`.

The model carries the weight of cloud and rain in its pressure. Whether a source's published pressure already holds that
weight decides how much dry air the start is given:

| source | its pressure holds the cloud and rain | how that is known |
|---|---|---|
| HRRR, HRRR Alaska, RAP | yes: the start takes them out before the model adds them | HRRR's model levels, 21 May 2024, in columns with more than 20 Pa of cloud and rain: 0.995 of the weight at 12 UTC, 1.003 in the 7 h forecast. The others are the same model and were not measured |
| GFS, GDAS | no | GFS's model levels, 20 December 2026 12 UTC, 6 h forecast: layers fall short by their condensate, and the published surface pressure does not hold it either. GDAS is the same model |
| RRFS | taken as no | not measured: it publishes no model levels in its public files. Its dynamical core, FV3, is that of GFS |
| the other sources | taken as no | not measured |

`python tools/condensate_weight.py` in a source checkout repeats both measurements.

`[ingest] cloud_fields = "wrf"` starts runs from GFS, GEFS, NARR, ERA5, ECMWF, ICON-EU, ICON global and RAP at 32 km
without cloud, and leaves the edges of runs from RRFS and `rap13` with water vapour only ([CONFIGURATION.md](CONFIGURATION.md)).

## Snow and sea ice at the start

A start takes the snow on the ground and the sea ice its source publishes. Where the US
snow analysis (SNODAS) reaches, it has the last word on the snow. That analysis is of 06Z, so it is carried to
the hour of the start: HRRR's hourly temperature and dew point melt it, and the snow HRRR gained since is added.
Snow the source has within 200 km beyond the analysis's edge is corrected toward it.
ERA5's thin snow (under 50 mm of water) on land above 1,500 m, which ECMWF's analysis does not
check against a satellite map, is kept only as far as the daily snow map (the U.S. National Ice
Center's IMS) sees it. A coastal land cell whose surface starts above freezing and where that
map sees only open sea loses the snow a 0.25 degree source spread onto it from inland. Without a
network both stay, and the start says so.
`WOOF_SNOW_ANALYSIS=off` keeps the source's snow everywhere.
Ice on the sea and on lakes starts with the snow the source has on its own ice, at the source's depth and density (GFS,
HRRR, RRFS; ERA5 has none there). Only ice points give it, so ice beside the coast takes none of the land's snow. WPS
gives ice no snow, and the land model then starts it under 10 mm of water; strict numerics keep that, and
`water_temperature_policy = "wrf_compat"` does for every source but HRRR and RRFS.
Ice on the sea starts at the source's own thickness where the source has one: GFS, GDAS, GEFS, ICON global and ICON-D2, and
with the thickness of the GFS or GDAS ice they borrow, ECMWF's open data and ensemble, AIFS, AIGFS, AIGEFS, HAFS and ICON-EU.
A cell takes the mean of the ice next to it, held between 0.1 and 8 m as GFS's own ice model holds it. Ice of any other
source, of GFS files before 22 March 2021 and under strict numerics starts 1 m thick. `seaice_initial_thickness` set to a
number other than 1 gives that thickness everywhere.

**Water on the leaves** (dew, or rain held by the canopy) starts as the source publishes it: HRRR (since 23 August 2016), HRRR Alaska, the native RAP
files, RRFS and its ensemble, GFS, GDAS, GEFS, NAM and NARR. Each land model takes it up to what its leaves can hold: Noah and
RUC 0.5 mm, Noah-MP, Pleim-Xiu and SSiB an amount set by the leaf area. The start prints the average; from HRRR on
24 January 2026 12Z round northern Lake Michigan it was 0.33 mm. Leaves start dry from every other source, and before 3.1 from all of
them. Under strict numerics only RUC keeps it, and only where the WRF Preprocessing System would hand it on (NAM, NARR and
met_em files with `CANWAT`): that is what WRF does.

**The surface of dry ground from GFS, ECMWF and ERA5.** These sources have no soil water at the surface itself. WRF draws a line
through their two top layers, and over dry ground RUC then starts with about twice the water in its top half centimetre that
HRRR's own soil has there (90 % too much on the High Plains in July 2024, 140 % in Arizona in August 2026), which bare ground
evaporates from. A RUC start now gives that level the share of the water 1 cm down that HRRR has: half over dry ground, all of it
over wet ground. The levels below keep the source's water. `GPUWM_WRF_EXACT=1` and `flag_sm_adj = 1` keep WRF's surface.

**Frozen soil from HRRR, RRFS and RAP** is colder in these models than in the ground. Against 114 stations of the US Climate
Reference Network on 45 winter days HRRR's frozen soil stood 5 to 6 C too cold at 5, 10 and 20 cm, with and without snow, RAP's
4 to 5 C; soil above freezing was right to 0.4 C on average. A start keeps the source's soil. `WOOF_FROZEN_SOIL=repaired` (experimental, off by
default) brings frozen soil nearer to 0 C: a fifth of what lies below 0 C stays, and no level gets warmer than the surface plus
0.5 C for each centimetre of depth. The error at 5, 10, 20 and 50 cm falls from 7.2, 7.1, 6.6 and 5.8 to 6.7, 6.0, 4.5 and 2.3 C.
On one frozen day without snow (Kansas, 15 December 2025, 3 km, 30 h, 2,198 airport reports) the 2 m temperature error falls from
1.89 to 1.76 C rms, by night and by day. On a calm night in the Midwest (16 December 2026, 1,298 reports: 1.26 and 1.25 C), over snow in New York
(3 February 2026, 97 reports: mean absolute error 2.65 and 2.69 C) and in Colorado (20 December 2026, hour 6, 46 airports: 2.67 and
2.69 C) it makes no difference to speak of. With `GPUWM_RUC_HEAT_BOOKS=1`, which is off by default, Kansas's error of 2.03 C fell by
about 0.1 C; with snow on the ground it did not (Illinois, 27 January 2026, 30 h: 2.36 to 2.39 C; Colorado, 20 December 2026, 6 h:
no change beyond 0.05 C). Without the 0.5 C limit the soil is nearer to the stations, and the
nights are 1 to 2 C too warm. Soil at or above 0 C, water, ice and places outside 21-53 N, 134-61 W do not change; strict numerics and
starts from met_em files, which do not name their source, keep the source's soil.

| source | snow on the ground | sea ice |
|---|---|---|
| GFS, HRRR, HRRR Alaska, RAP, RRFS, REFS, NAM, HRDPS, ICON-D2, ICON global | its own water and depth | its own |
| GDAS, GEFS (current and version 11) | its own water and depth | its own |
| GEFS reforecast | its own water | NCEP Reanalysis 1, the day of the start |
| ECMWF IFS and ensemble, open data | its own water from 20 Nov 2025 12Z and its own density from 11 Feb 2026 12Z; before November 2025, the GFS analysis's water and depth | the GFS analysis's |
| AIFS | the GFS analysis's water and depth | the GFS analysis's |
| AIGFS, AIGEFS, HAFS | the GFS analysis's water and depth | the GFS analysis's |
| ERA5 | its own water and density | its own |
| GDPS, RDPS | its own depth and density | its own |
| ICON-EU | its own water and depth | the GFS analysis's, 3 to 8 h before the start |
| NARR | its own water and depth | none |
| 20CRv3, ensemble-mean NetCDF (`20crv3-cf`) | its own water | its own |
| 20CRv3, member files (`20crv3`) | its own depth | its own |

NCEP's global files (GFS, GDAS, GEFS and its reforecast) publish too little snow water, and WPS doubles it. So does every
start that reads it or borrows it: AIFS, AIGFS, AIGEFS, HAFS, older IFS cycles and Earth-2 starts on GFS land too. Against
SNODAS over the US at 06Z, means over the points with more than 1 mm:

| file | days, points | SNODAS | as published | error as published | error doubled |
|---|---|---|---|---|---|
| GFS and GDAS analysis | 10 days of 2024 to 2026, 41,900 | 64.6 mm | 15.0 mm | 51.3 mm | 45.8 mm |
| GEFS control | the same 10 days, 10,779 | 66.5 mm | 15.4 mm | 52.4 mm | 46.0 mm |
| GEFS version 11 control | 5 days of 2019 and 2020, 2,126 | 96.5 mm | 21.0 mm | 77.0 mm | 63.3 mm |
| GEFS reforecast, 6 h | 5 days of 2018 and 2019, 31,567 | 85.4 mm | 17.6 mm | 70.2 mm | 61.2 mm |

The errors are mean absolute ones. On sea ice the water stays as published: GFS's ice model keeps its snow at 330 kg/m3,
the files give water and depth in that ratio, and doubled it would weigh 660. `[ingest] snow_depth = "wrf"` doubles it
there too, as WPS does. `[ingest] gfs_snow_convention = "raw"` keeps the published water on every one of these
routes. `woof source-intermediate` writes the water as published.

The depth of the snow is the source's own too. real.exe lays snow water that comes without a depth at 200 kg/m3:

| source | gives with its water | density at the start, 3.0.19 | density at the start now |
|---|---|---|---|
| GFS | depth | 200 | its own |
| GDAS, GEFS (current and version 11), AIGFS, AIGEFS | depth | its own | its own |
| AIFS, IFS before 20 Nov 2025, HAFS, Earth-2 on GFS land | the lending analysis's depth | 200 | the lender's |
| IFS and ensemble from 11 Feb 2026 12Z | density | its own | its own |
| IFS and ensemble, 20 Nov 2025 to 11 Feb 2026 | neither | 200 | 200 |
| Earth-2 on IFS land | density | 200 | its own |
| ERA5, by every door; Earth-2 on ERA5 land | density | 200 | its own |
| GDPS, RDPS | depth and density, no water | 200 | its own |
| GEFS reforecast, 20CRv3 NetCDF | neither | 200 | 200 |
| 20CRv3 member files | depth, no water | no snow was read | 200 |
| HRRR, HRRR Alaska, RAP, RRFS, REFS, NAM, NARR, HRDPS, ICON, hex output; Earth-2 on HRRR land | depth | its own | its own |

On the 3 km grid over southern Norway on 19 Dec 2026 12Z the snow from GFS, GDAS, AIFS and GEFS lies at 253 to 254 kg/m3 on
average. Over Alaska on 15 Jan 2026 12Z ERA5's lies at 169 off the glaciers. For GDPS and RDPS it is the water that changes: it is
their depth times their density.

A cell's density is that of the source points round it, weighted by their snow water. The densities of NCEP's global files, of
ECMWF and of GDPS and RDPS are held to 58.8 to 500 kg/m3, the range RUC keeps; water without a depth lies at 200, and where there is no water there is no depth.
ERA5 files fetched by an earlier release have no density: their start says so, and fetching again adds it.
`[ingest] snow_depth = "wrf"` brings the middle column back. It is the default under
`water_temperature_policy = "wrf_compat"`. A start from met_em files takes the files' own `SNOW` and `SNOWH`.

GDAS, GEFS, the reforecast, the ECMWF and AI sources, ERA5 and 20CRv3 place their snow by height on warm ground, so that one glacier
point does not spread snow over the valleys round it. Between points with and without snow a cell keeps all of the averaged
snow from the height of the lowest snowy point up. Below that the snow fades, to none at the highest bare point, or at 300 m
below the snowy one where a bare point stands nearer its height or above it.

ERA5 marks a glacier with 10 m of snow water, and its 0.25 degree files have the marks interpolated over the points round
them. ECMWF's open data had such marks over Norway, the Alps and the Himalaya until the first half of May 2026, and has some left
in Iceland, Alaska, Svalbard and Patagonia. GFS has none there. A point with 3 m of snow water or more is a mark, and so is one from
1 m up with more than five times the median of its neighbours: a small glacier in a part of its cell. Up to two points from a
mark of 3 m, 0.3 m is enough if it is more than five times the most that any point up to two from it holds that is clear of the
marks and not over 300 m lower. On twelve days from December 2025 to May 2026 that added three to seven points a day to
ECMWF's marks, in the Karakoram, Tibet, the Himalaya, Iceland and Alaska, and none in the Alps or Norway, where one of those
points always held more than a third as much. The Sierra Nevada and the Cascades have no mark of 3 m, so none is judged there.
A mark, or a point that touches one, gives way to the nearest land point clear of them, with that point's snow and depth in
every season and with its ground temperature where that ground is warm (none of it at 2 C, all of it from 5 C). A covered cell
on cold ground keeps at least 20 mm. The land-use map's ice keeps the glacier's snow, and so does a cell as high as the highest
mark among its own points. On cold ground it does not where those marks hold less than 1 m or have bare land as high next
to them: ice that ground as high does not share is not there for its height.
`water_temperature_policy = "wrf_compat"` in `[case_data]` keeps the plain average, as real.exe has it, for a start from
ERA5's pressure-level files.

A start whose source has no snow or no sea ice says so in its first lines (`warning: snow: the ground begins bare`,
`warning: sea ice: the sea begins without ice`).

## Which sources `woof fetch` downloads

Every row in the table above except `era5-l137` and `20crv3` (see
"Sources with no fetch door" below). Most of them are rows in the
packaged acquisition-route document
(`woof/authorities/rw-wps-fetch-routes.v1.json`), read by the one engine
in `woof/fetch_routes.py`; four keep the hand-written transports that
predate it, and `20crv3-cf` reads the NOAA PSL annual CF archive through
the native CF subset contract (`woof/authorities/native-cf-fetch.v1.json`,
1836 to 2015, 3-hourly). The route document also has rows the wizard does
not plan. `rrfs-ens`: `woof fetch` downloads its public member subset,
and the wizard does not plan it, because that column stops at 250 hPa and
carries no land state (its registry row is `explicit_composition_required`).
A preparation that composes a member with its deterministic companion
(`woof go`, `woof prep`) composes one valid time per engine process, as
`woof source-intermediate` does, with as many engine workers as the host's
available memory holds beside one valid time (`--preprocess-workers` names
the count). The companion is read over the domain, not over the whole US: one
valid time of a 240 x 220 domain at 0.03 degrees holds 1.7 GB, where it held
9.6 GB (REFS member 1, 20 Dec 2026 12Z). Members of one ensemble share it:
the first unpacks a valid time and the others read what it wrote, which is
deleted after the last. A start from a member (`rrfs-ens`, its own or inside the
`refs-gfs` blended start) also takes the companion's cloud water, ice, rain,
snow and graupel, level for level, because the member publishes none
(`rrfs-ens-member-companion-condensate-grib2-v1`, since 3.0.17); its boundary
times are read without them. A roster row's `rrfs-ens` edges come from the
row's own start member.
`rrfs-ens-ak`, `rrfs-ens-hi` and `rrfs-ens-pr` are the same member subset on
NOAA's other RRFS v1 domains, each with the deterministic RRFS run of the same
domain as its companion: Alaska 1649x1105 polar stereographic at 2976 m,
Hawaii 321x225 and Puerto Rico 544x310 Mercator at 2.5 km (true at 20N),
cycles from 2026-09-09 12Z to f060 (experimental); the wizard does not plan
them, for the same reason. A start from one of them takes the clouds and
precipitation of that same RRFS run
(`rrfs-ens-ak-member-companion-condensate-grib2-v1` and its `hi` and `pr`
forms).
`gefs-reforecast-land` (the reforecast's static land-surface file) and
`ncep-r1-seaice` (the NCEP reanalysis' yearly sea-ice file): one time each,
the surface donors a `gefs-reforecast` fetch downloads beside its members;
neither can start an atmosphere alone (`adapter_mapping_required`), so the
wizard refuses them by that state.
`docs/public/DATA.md` publishes the working command for each.

| how the bytes arrive | sources |
|---|---|
| table route (in parallel: the records the mapping reads, by the publisher's index, where the row declares one; whole published objects otherwise; DATA.md names which) | `hrrr-prs`, `hrrr-native`, `hrrr-ak`, `rap`, `rap13`, `rap-native`, `rap-native-na`, `rrfs`, `rrfs-public`, `rrfs-ens`, `rrfs-ens-ak`, `rrfs-ens-hi`, `rrfs-ens-pr`, `nam`, `nam218`, `narr`, `gefs`, `gefs-v11`, `gefs-v11-flat`, `gefs-reforecast`, `gefs-reforecast-weekly`, `gefs-reforecast-land`, `ncep-r1-seaice`, `gfs-pressure`, `hafs-a`, `hafs-b`, `aigfs`, `aigefs`, `ecmwf-open-data`, `ecmwf-open-data-0p1`, `ecmwf-ens`, `aifs`, `icon-global`, `icon-eu`, `icon-d2`, `gem-gdps`, `gem-hrdps`, `gem-rdps` |
| native CF subset (the publisher's own subsetting service) | `20crv3-cf` (NOAA PSL THREDDS, annual per-variable files) |
| hand-written transport (publisher-side subsetting) | `gfs`, `gdas` (NOMADS grib-filter or the S3 archive), `hrrr` (`.idx` byte ranges, live-cycle wait), `era5` (the public ARCO Zarr store with no key, or a Copernicus CDS retrieval under your own key) |

`woof domain` emits the `[fetch]` table and the runnable step 1 for every
one of them, because the wizard asks the fetch module the question rather
than carrying a list:

```
next:
  1. woof fetch --source rap --cycle 2026-08-17T00 --hours 6 --out .../data/area_38p50n_97p50w
```

**`--area` is only for the four.** A table route takes records or whole
published objects, never an area -- there is no spatial subsetting
service in front of them -- so the emitted `[fetch]` table carries no crop key for one, and passing `--area`
to it refuses by name. The crop for those sources happens at `woof prep`,
where the namelist geometry is the crop. The wizard's coverage advisories
still print: they are a statement about whether the source reaches your
domain, which is a different question from how many bytes come down.

## Sources with no fetch door

Three runnable rows refuse a download by name, and the refusal states the
breakage rather than reporting a gap:

| source | why there is no route | what to do instead |
|---|---|---|
| `era5-l137` | ERA5 model-level data is a queued Copernicus CDS MARS request (dataset `reanalysis-era5-complete`, `levtype=ml`), not files at a predictable URL, and the request runs under your own CDS account | submit the model-level request yourself into a folder DIR, fetch the same hours' surface analysis beside it with `woof fetch --source era5 --era5-provider cds --cycle CYCLE --hours HOURS --area AREA --out DIR`, then `woof prep --source era5-l137 --source-root DIR --experiment-config CONFIG.toml --wps-namelist CONFIG.namelist.wps` |
| `20crv3` | the every-member GRIB2 archive is not published on an anonymously readable public endpoint; only the ensemble-MEAN NetCDF distribution is, and a member state is not a mean | stage the member's files in DIR, then `woof prep --source 20crv3 --source-root DIR --author-only --author-input-manifest DIR/member-manifest.json`, which prints the `--source-manifest` pair the run binds |
| `mapped` | the generic declarative adapter is not a product: it names no publisher, no bucket and no file grammar, so there is nothing to resolve | it *is* the door for bytes you already have -- supply the mapping and composition documents with the files (`--mapping`, `--composition`, `--provenance`, `--input`, `--supplement`) |

`--source-root` binds the folder by the source's own row in
`woof/authorities/rw-wps-fetch-routes.v1.json`: which files are the
ordered inputs (by name pattern and by the format their leading bytes
carry) and which file is each supplement role. It authors the input
manifest as `DIR/inputs.json`, and with no `--output-root` it writes the
prepared tree beside the experiment config as `CONFIG-prepared`, then
prints the `woof sim` line that runs the forecast and draws every
product from each output as it lands. Run again, it prepares into the
next free `CONFIG-prepared-N`, since a folder that exists is never
written over. It keeps `DIR/inputs.json` while the folder's files are
unchanged; after they or this WOOF-ArWen's decoders change it writes a new
one and says which one it replaced. Each preparation keeps its own copy
of the manifest it was made from. Adding a hand-staged source is a row
there, not a code path.

For `era5-l137` and `20crv3`, `woof domain` emits a
`[fetch]` table carrying the source, cycle, hours and the folder the
bytes go in, and step 1 of the printed
next-steps block is the staging note rather than a `woof fetch` line
that would refuse: for `era5-l137` it spells the model-level request for
this config's hours and area and the `woof fetch --source era5 --era5-provider cds` line
that writes the surface analysis into the same folder. Step 3, `woof go
CONFIG.toml --data-dir DIR`, binds that folder by the same row and runs
the whole chain. Everything else in the file is complete: geometry,
levels, physics, time step, radiation cadence and the boundary interval.

Eleven further registry rows are registered but **not runnable**
(`hgefs`, `hiresw`, `href`, `nbm`, `refs`, `rrfs-a`, `rrfs-firewx`,
`rtma`, `sref`, `urma`, `wrf`). They are not
planned by `woof domain` and not downloaded by `woof fetch`, and both
doors say which of the four states the row is in -- `adapter_mapping_required`,
`explicit_composition_required`, `member_selection_and_mapping_required`
or `wrf_archive_mapping_required` -- rather than "invalid choice":

```
woof fetch: error: argument --source: --source nbm: no fetch route.
  why: the registry row is not runnable (explicit_composition_required); nothing in this WOOF-ArWen could read the bytes a download produced.
  see: `woof sources` for what each registered source can do today, or `woof sources nbm` for this row in full.
```

`narr` (NCEP's North American Regional Reanalysis, 32 km, 3-hourly from
1979) is downloaded by `woof fetch --source narr` but builds no start:
NARR's fixed-file terrain is not the surface its analyses' surface pressure
sits on (61.7 m RMS apart at 400-800 m terrain in the Kentucky window on
2 March 2012 12Z), so a start's surface pressure came out 10 to 15 hPa
wrong at 134 mountain points of a 12 km Kentucky start where `nam218` and
ERA5 agree within 0.5 hPa. `woof domain` and `woof prep` refuse it with
that reason and name `--source era5 --era5-provider arco` (1940 on) and
`--source nam218` (2012-01-01 to 2026-11-03 06Z).

Adding a download route for one of them is a row in the route document
plus the profile work its status names. It is not a new code path.

## ICON-D2

`--source icon-d2` (aliases `icon-2km`, `dwd-icon-d2`) starts a forecast
from DWD's convection-permitting ICON-D2: nominally 2.2 km, Germany and
its neighbours, a run every 3 hours (00, 03, ... 21 UTC), each to 48
hours at one-hour steps. DWD publishes a run about 45 minutes after its
start and all of it within about 1 h 25 min, and keeps each run for about
a day, so only the last day of starts can be downloaded.

```
woof domain --point 50.1,8.7 --card 16gb --root-dx 1 --hours 3 \
      --source icon-d2 --cycle latest --out frankfurt.toml
woof go frankfurt.toml
```

It reads DWD's native icosahedral objects through the same GDT-101
normalization as `icon-global`, remapped onto your domain plus a
0.25-degree halo at 0.02 degrees. DWD's regular lat/lon ICON-D2 product
is not used: it leaves the part of its bounding box outside the model
domain empty in every field.

The domain must lie inside lat 44.0..57.3, lon 0.0..17.3. DWD leaves the
outer 13 km of the model domain empty, and the model domain is a tilted
shape, so that box is the largest one whose every cell is published.

The default route reads all 65 model levels and their 66 invariant height
interfaces, extending to about 22 km. It reads pressure and water vapor on
those levels and initializes cloud water, ice, rain, snow and graupel from
the published fields. The generated configuration uses a 60 hPa model top;
the 5 km damping layer therefore stays above the deep troposphere.
Mass-level heights are the means of their bounding interfaces. Published
water fractions are converted to the forecast's mass basis by declared
mapping operations, including the condensate contribution to moist mass.

Data: Deutscher Wetterdienst, https://opendata.dwd.de, CC BY 4.0. Anything
you publish from it carries the attribution "Source: Deutscher
Wetterdienst".

## NVIDIA Earth-2 models

`--source earth2` starts a forecast from an NVIDIA Earth-2 model run through
Earth2Studio: FourCastNet 3, SFNO, Pangu, Aurora, FengWu, GraphCast or AIFS.
It reads the NetCDF file Earth2Studio's own `NetCDF4Backend` writes, as
written: one variable per field and level (`t850`, `z500`, `q700`, `u10m`,
`msl`), dimensions `(time, lead_time, lat, lon)`, no units in the file
(Earth2Studio's lexicon fixes them, and the packaged mapping carries that
lexicon). A domain may start at any lead of the file: valid times are the
initialization plus `lead_time`.

These models publish no soil, land mask, orography, skin temperature, SST,
sea ice, snow, surface pressure or 2 m humidity. The land surface comes from
the ERA5 analysis at the model's initialization (the same rule the `aigfs`
row applies with GFS), and surface pressure is derived at every lead from
the model's own mean-sea-level pressure at the analysis terrain.

One command runs the model and fetches that analysis:

```
WOOF_EARTH2_PYTHON=/path/to/earth2studio-env/bin/python \
woof fetch --source earth2 --model fcn3 --cycle 2015-09-27T00 --hours 96 \
      --area 0,-105,55,-15 --out data/fcn3
woof domain --source earth2 --polygon box.geojson --root-dx 2.5 --hours 48 \
      --cycle 2015-09-27T00 --forecast-start-hour 48 --out storm.toml
woof prep --source earth2 --input data/fcn3/earth2-fcn3-20150927T00.nc \
      --geog-root ~/.local/share/woof/WPS_GEOG \
      --supplement physical_analysis_surface_data=data/fcn3/analysis/era5-combined.nc \
      --author-input-manifest data/fcn3/inputs.json \
      --experiment-config storm.toml --wps-namelist storm.namelist.wps \
      --output-root prepared
woof sim prepared --experiment-config storm.toml \
      --wps-namelist storm.namelist.wps --outdir forecast --render-products all
```

A file you produced with Earth2Studio yourself goes straight to `woof prep`
with the ERA5 analysis at its initialization
(`woof fetch --source era5 --era5-provider arco --retrieve --cycle INIT
--hours 0 --area AREA`, over an area that contains the file's crop).
`WOOF_EARTH2_PYTHON` names an environment with `earth2studio` and the
model's extra installed; nothing is installed and no account is created.
Which models qualify, where their weights live and what the others need is
the table `woof/authorities/earth2-models.v1.json`; adding a model whose
output carries the same vocabulary is a row there.

`woof earth2` combines acquisition, track-based storm placement, preparation,
simulation and native map rendering. The forecast writes a history frame every
hour, on the regional grid and on a storm nest, and the maps are composite
reflectivity, 10 m wind, MSLP and precipitation (each hour, each 6 hours and the
total since the start), drawn from the whole history as one series. Its `--dry-run --spec-out spec.json`
writes the canonical job contract; `woof earth2 --spec spec.json --out DIR`
runs that saved job. Runtime help lists the installed table rows.

Completed fetch directories can be supplied with `--earth2-input DIR`, including
with `--spec spec.json`. This runtime input does not change canonical JobSpec
bytes. Model, cycle, initial data, member, horizon and artifact hashes must match;
longer forecasts and spatial supersets are accepted. A bounded explicit input
defines automatic search reach, and the authored parent and moving corridor
must fit inside it before preparation starts. An incompatible explicit input
refuses instead of launching replacement inference. Omitting it retains normal
model acquisition when no matching cache exists.

Completed fetch-v2 receipts can also be shared through
`WOOF_EARTH2_FETCH_RECEIPTS=/path/to/earth2-run.json` (a path-separated list
also works). Reuse checks the complete model row, cycle, initial data
source, member, area, complete lead ladder and forecast file hashes. A longer
forecast may supply the requested leads; automatic cache discovery does not
replace a global storm search with a cropped forecast. The door reads shared arrays in place and
writes its own preparation handoff. A copied acquisition directory may resolve
retired producer paths relative to the original request output directory;
forecast hashes remain mandatory and the original paths stay in relocation
lineage. Original producer timings stay in the
parent receipt; the current job records verification time and zero model time.
The producer table digest is retained as lineage; an unrelated row added to
the installed table does not invalidate an identical model row. Original
single-member fetch-v1 receipts also require a checked installed default public
weight revision, native seed policy, runtime version and native NetCDF clock
and global extent. Nondefault loader settings without evidence are refused.
The local index defaults to `fetch-receipts` inside the model weight cache;
`WOOF_EARTH2_FETCH_CACHE` overrides that index directory. Retired arrays make
an ordinary cache miss; changed retained bytes cause a named refusal.

## Adding a source

Nothing in `woof/domain_wizard.py` names a model. A new row reaches this
door by declaring, in `woof/source_adapters.py`:

- `runnable=True` and the profile/runner the decode route uses;
- `forcing_interval_seconds` -- the spacing between valid times a door
  writes when none is named. For a row with a packaged profile this is the
  mapping document's `target.boundary_interval_seconds`, or a whole
  multiple of it that the mapping takes and the source's route row names
  as its `default_cadence` (`icon-global`: hourly published, 3 h by
  default), and a test fails otherwise, for every row that has one. It
  reproduces the number the 2026-08-17 battery typed into its hand-written
  namelists by hand. When
  the product can be read at any whole multiple of that spacing, the
  mapping's `target` also declares `"accept_boundary_interval_multiples":
  true`, and a test fails if the source's fetch offers a cadence the
  mapping does not take;
- `max_forecast_hour` -- 0 for an analysis or reanalysis, which also turns
  off `--forecast-start-hour` with that reason named;
- `coverage=` a `RegularLatLonWindow` or a `LambertGridWindow` if the
  product is regional; nothing at all if it is global.

`tests/test_wizard_sources.py` proves the claim rather than asserting it:
it installs a synthetic registry row and drives the real CLI, checking
that the emitted `namelist.wps` carries the cadence the row declared and
that a regional variant refuses outside the window the row declared, with
no code added anywhere.

## Parameterized model sources

A registry row can declare a model table. Its concrete source keys use
`<row>-<model>` and model aliases use the same prefix. `earth2` reads
`woof/authorities/earth2-models.v1.json`; bare model names are not source
aliases. Each row retains its own output cadence and weight licence.
Rows without a preparation profile refuse initialization with their declared
missing inputs. Restricted or unresolved weight terms require an explicit
`--accept-licence` naming those terms, before acquisition or planning.
The shared decoder accepts whole multiples of its minimum cadence.

| source | default output spacing | preparation profile | weight licence class |
|---|---|---|---|
| `earth2-fcn3` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-sfno` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-pangu` | 6 h | earth2-pl13-q-netcdf-v1 | research_only |
| `earth2-aurora` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-fengwu` | 6 h | earth2-pl13-q-netcdf-v1 | unresolved |
| `earth2-aifs` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-fuxi` | 6 h | earth2-pl13-rh-netcdf-v1 | unresolved |
| `earth2-fcn` | 6 h | unavailable, see model table needs | unresolved |
| `earth2-stormcast` | 1 h | unavailable, see model table needs | unresolved |
| `earth2-corrdiff` | unspecified h | unavailable, see model table needs | unresolved |
| `earth2-dlwp` | 6 h | unavailable, see model table needs | unresolved |
| `earth2-atlas` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-atlas-si` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aifs2` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aifs-ens` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aifs2-ens` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aurora15` | 1 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aurora15-6h` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aurora15-ensemble` | 1 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-aurora15-ensemble-6h` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-gencast-mini` | 12 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext2` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext2-mini` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext2-model2` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext2-model3` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext2-model4` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext-cyclones` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-weathernext-cyclones-mini` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-dlesym` | 6 h | unavailable, see model table needs | permissive |
| `earth2-ace2` | 6 h | unavailable, see model table needs | permissive |
| `earth2-ucast` | 12 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-graphcast-operational` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-graphcast-small` | 6 h | earth2-pl13-q-netcdf-v1 | permissive |
| `earth2-interpmodafno` | 1 h | unavailable, see model table needs | research_only |
| `earth2-fuxi-s2s` | 24 h | unavailable, see model table needs | research_only |

Hugging Face packages can be fetched independently of a forecast:

```console
woof hf-fetch fcn3
woof hf-fetch hf://owner/model@revision
woof hf-fetch hf://datasets/owner/dataset@revision/path
```

The Earth-2 table's `weights` object supplies `host: "huggingface"`,
`repository`, `revision`, and `files` records containing `path`, `size`, and
`sha256`. A null `sha256` denotes a small Git-stored file; its size and Git
blob ID from the pinned API response are verified. LFS files are checked
against both the table digest and the API digest. Dataset
rows additionally set `repo_type: "dataset"`. With no file list the command
fetches the repository, or the URL's file/directory prefix. Branches and tags
resolve to a commit before transfers start. The cache is
`WOOF_HF_CACHE` (default `~/.cache/woof/hf`), with a JSON receipt beside
each commit directory. Dataset packages live under its `datasets/` prefix.
Repeated fetches verify sizes and checksums before reusing files.

Only `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` from the environment supplies
credentials. Public packages work anonymously; denied packages raise an error
with the repository name and HTTP status. The command reads no token files.
`--connections` or `WOOF_HF_CONNECTIONS` sets the HTTP pool size (default and
maximum 30). Large files need at least two connections and download in
parallel resumable ranges. Fetches share a host admission lock, including across different cache roots.
`WOOF_HF_GOVERNOR` can relocate the lock file for an isolated environment. Interrupted `.part` files resume on the next invocation.

For Earth-2 rows whose `weights.host` is `huggingface`, the forecast door
fetches the pinned package and passes its local directory to the runtime.
The runtime uses `Package(local_directory, cache=False)` and `load_model`,
so it does not ask Earth2Studio to fetch a second package.

The ensemble door accepts registry keys and aliases, including RAP's hourly
cycles. Mixed families use `--source earth2-fcn3:18,gefs:18`, or `[ensemble]`
`sources = [{source = "earth2-fcn3", members = 18}, {source = "gefs", members = 18}]`.
Counts must sum to `--members` when it is supplied. A single uncounted source
takes `--members`, with 36 as its default. Each family fills its own source,
lagged-cycle and perturbation rungs. Member indices and seeds span all families.
The first family supplies the geometry; every other family must cover it.

Explicit storm names and ATCF ids also work with unlabelled model tracks.
The generic cyclone selector looks up the NHC catalogue entry active at the
cycle, then requires exactly one model track within 300 km of its cycle fix.
The catalogue covers the Atlantic and eastern/central North Pacific. Ambiguous
or absent matches refuse with the requested id and cycle. The receipt seals the
catalogue and best-track references; model fixes drive the forecast and moving
nest. `--storm auto` uses only model strength at the cycle and never consults
this identity catalogue.

Local schedulers may set `WOOF_EARTH2_STAGE_PREFIX` to a JSON object of stage names
and argv prefixes. Each prefix wraps the public stage command; unspecified
stages run normally. For example, a pool can admit `setup`, `prep` and `sim`
while tracking and Rust rendering run on the CPU. Receipts separate admission
wait from stage wall time and retain both the scheduler and underlying argv.
This execution setting does not change the canonical JobSpec.

<!-- model-sources:begin -->
## Model source IDs

Generated by `python tools/source_registry_doc.py` from the source registry.

Rows share acquisition and preparation routes. Runtime availability and weight
licence checks still apply; a listed ID does not imply a measured forecast.

| Source | Model | Packaged profile |
|---|---|---|
| `earth2-fcn3` | FCN3 | `earth2-pl13-q-netcdf-v1` |
| `earth2-sfno` | SFNO | `earth2-pl13-q-netcdf-v1` |
| `earth2-pangu` | Pangu6 | `earth2-pl13-q-netcdf-v1` |
| `earth2-aurora` | Aurora | `earth2-pl13-q-netcdf-v1` |
| `earth2-fengwu` | FengWu | `earth2-pl13-q-netcdf-v1` |
| `earth2-aifs` | AIFS | `earth2-pl13-q-netcdf-v1` |
| `earth2-fuxi` | FuXi | `earth2-pl13-rh-netcdf-v1` |
| `earth2-fcn` | FCN | Not declared |
| `earth2-stormcast` | StormCast | `earth2-stormcast-hrrr-netcdf-v1` |
| `earth2-corrdiff` | CorrDiff (km-scale diffusion downscaling) | Not declared |
| `earth2-dlwp` | DLWP | Not declared |
| `earth2-atlas` | Atlas CRPS, selected member | `earth2-pl13-q-netcdf-v1` |
| `earth2-atlas-si` | Atlas stochastic interpolant | `earth2-pl13-q-netcdf-v1` |
| `earth2-aifs2` | AIFS2 | `earth2-pl13-q-netcdf-v1` |
| `earth2-aifs-ens` | AIFSENS | `earth2-pl13-q-netcdf-v1` |
| `earth2-aifs2-ens` | AIFS2ENS | `earth2-pl13-q-netcdf-v1` |
| `earth2-aurora15` | Aurora1p5 | `earth2-pl13-q-netcdf-v1` |
| `earth2-aurora15-6h` | Aurora1p5_6h | `earth2-pl13-q-netcdf-v1` |
| `earth2-aurora15-ensemble` | Aurora1p5Ensemble | `earth2-pl13-q-netcdf-v1` |
| `earth2-aurora15-ensemble-6h` | Aurora1p5Ensemble_6h | `earth2-pl13-q-netcdf-v1` |
| `earth2-gencast-mini` | GenCastMini | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext2` | WeatherNext 2 | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext2-model2` | WeatherNext 2 (training run 2) | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext2-model3` | WeatherNext 2 (training run 3) | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext2-model4` | WeatherNext 2 (training run 4) | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext2-mini` | WeatherNext 2 Mini | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext-cyclones` | WeatherNext2Cyclones | `earth2-pl13-q-netcdf-v1` |
| `earth2-weathernext-cyclones-mini` | WeatherNext2CyclonesMini | `earth2-pl13-q-netcdf-v1` |
| `earth2-dlesym` | DLESyMLatLon | Not declared |
| `earth2-ace2` | ACE2ERA5 | Not declared |
| `earth2-ucast` | UCast | `earth2-pl13-q-netcdf-v1` |
| `earth2-graphcast-operational` | GraphCastOperational | `earth2-pl13-q-netcdf-v1` |
| `earth2-graphcast-small` | GraphCastSmall | `earth2-pl13-q-netcdf-v1` |
| `earth2-interpmodafno` | InterpModAFNO | Not declared |
| `earth2-fuxi-s2s` | FuXiS2S | Not declared |
| `earth2-stormcast-conus` | StormCastCONUS | `earth2-stormcast-conus-hrrr-netcdf-v1` |
| `earth2-atlas-crps` | Atlas CRPS | `earth2-pl13-q-netcdf-v1` |
| `earth2-derived-ws10m` | Derived 10 m wind speed | Not declared |
| `earth2-windgust` | Wind Gust AFNO | Not declared |
<!-- model-sources:end -->
