# RRFS-MPAS initial conditions and boundaries

`woof hex init --physics-suite hrrrv5` (or any RRFS-MPAS suite: `rrfs_mesoscale_reference`,
`rrfs_convection_permitting`, `rrfs_none`) makes the initial condition the way RRFS itself does
from GFS: NOAA GSL's `init_atmosphere` fork (MPAS-Model-rrfs at 1d6e370e), case 7 for the initial
state and case 9 for hourly boundaries. The fork's init is ported to Rust (`rw_mpas_init_v831`,
all cores); no Fortran runs.

What a plain `hrrrv5` start and run change from NOAA's, in one table, and the option that runs NOAA's choices:
[`hrrrv5` and NOAA's RRFS v2](hrrrv5-and-noaa.md).

The repairs of the start and its edges, by name, and how to leave them out: [repairs of the start](start-corrections.md).

## What it makes

| Piece | Recipe (the fork's `parm/hrrrv5/namelist.init_atmosphere`) |
|---|---|
| Soil | RUC's nine nodes (0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.0, 1.6, 3.0 m) made from the first guess's four layers (see below); a first guess with RUC's own nine, as HRRR and RRFS have, is copied |
| Vertical grid | v8.3.1 terrain-following grid on the RRFS L60 levels (59 layers, top 25,878.712 m, 30 surface smoothing passes) |
| Aerosols | TEMPO's `nwfa`/`nifa` from the first guess when it carries them, else the monthly `QNWFA_QNIFA_SIGMA_MONTHLY.dat` climatology |
| Hydrometeors | interpolated from the first guess when present |
| Static | MODIS 15 s land use, BNU soils (16 classes), `landusef`, `soilf`, `lai12m`, `nvegopt = 2`; deep-soil temperature from ERA5 (see below) |
| Drag statistics | `ugwp_oro_data.nc` from the GSL generator (`rw_mpas_gsl_oro`), the file RRFS's `bl_ugwp_gwdo` reads; hex's own method stays selectable (`--ugwp-oro hex-ugwp-oro`) |
| Boundaries | case 9 per hour with RRFS hydrometeors (`--lbc-met TIME=MET`, repeatable) |

The recipe is one row of `data/profiles/init-producers.v1.json`. A model with its own init is a new
row there, not a new code path. Suites with no producer row (the MPAS-A v8.4.2 suites and the
WOOF-route suites) keep the door's own case-7 init.

Both RRFS producer rows enable `case7.tempo_rap` by default. This also sets
case 9's `tempo_rap`: the worker retains the mapped QNWFA/QNIFA pair when it
is available, and uses the monthly climatology otherwise. The native pair
uses the ordinary scalar horizontal interpolation, nonnegative donors, and
linear interpolation in height with constant end extrapolation. The existing
worker treats a globally zero member of the pair as unavailable.

The case-7 stage receipt now includes `aerosol_selection.selected` (`native`,
`climatology`, or `unknown`) and its source path. This is based on the worker's
actual audit, not just the requested recipe. The older worker's
`result.aerosols.source_present` refers to the climatology file; it does not
say whether native aerosols were present. Forecast TEMPO must retain
`config_tempo_aerosolaware=true`, as the hrrrv5 suite already does. No forecast
`tempo_rap` override is needed; that switch belongs to the initializer.

## Running it

```bash
woof hex init --physics-suite hrrrv5 \
  --met GFS:2023-07-08_12 --static mesh.static.nc --grid mesh.grid.nc \
  --out init.nc --start-time 2023-07-08_12:00:00 --nfglevels 34 --nfgsoillevels 4 \
  --geog WPS_GEOG
```

`--met` is the WPS intermediate for the start time (rw-wps writes it). If `--static` already
carries the fork's static fields it is used as is; otherwise `--grid` and `--geog` build the fork
static first (the geography needs `modis_landuse_20class_15s`, `bnu_soiltype_top` and
`lai_modis_30s`). With `topo_ugwp_30s` and `topo_ugwp_2.5m` in the same geography the GSL drag
statistics are written beside `init.nc`. The receipt `init.nc.provenance.json` records the
producer, its recipe, every stage's time and the output hash.

`--boundary-recipe noaa` on `init` or `lbc` selects NOAA's parent-dependent boundary
hydrometeors: GFS writes mass only, RAP/HRRR/RRFS write all species, and other parents
write water vapour only; absent numbers stay zero. The parent comes from the atmospheric
intermediate's metadata and the receipt records the selection. Case 7 and the default
boundary recipe stay unchanged. The GFS option can produce reflectivity rings and strong
edge strips (the comparison below shows why). It applies to every RRFS producer suite
and pin, including boundaries built from intermediates through `country` and `regional`;
routes using `rw_mpas_lbc` instead refuse because that worker cannot write the selected
condensate and number fields. With no boundary times (including a country row with no
lateral boundaries) it is recorded as unapplied; a region
from kept parent frames transfers their existing species and records the option as unapplied.

## RUC's soil from four layers

GFS, GEFS, ECMWF and most other sources have four soil layers, and RUC runs on nine levels. NOAA's
`init_soil_properties_ruc` interpolates between the layers and scales the water to the four layers' amount divided
by 0.9. The start differs from that code in four places, two of them as pull request 332 of `ufs-community/MPAS-Model`
proposes. The column's water is summed over its levels, where the code keeps the last level's alone. The deep-soil
temperature sits at 3 m, below the fourth layer, where the code puts it at the third layer's place. Since 0.8.0 each
layer's value sits at the layer's middle (5, 25, 70 and 150 cm), as in WRF, where the code holds it at the lower edge and
so sets the whole column half a layer too deep; and the water of the levels' first two metres is the layers' own, where
the code matches 2.3 m of it to 2 m over 0.9. `--ruc-soil-step pull-332` has the first two alone; it was the default
before 0.8.0 and is what strict numerics takes.

HRRR carries RUC's nine levels itself, so the step has a known answer: its levels averaged to four layers and put back
(21 May 2024 12Z, 40,465 land columns), root mean square error of the temperature by depth and mean error of the water:

| Step | 4 cm | 10 cm | 30 cm | 60 cm | 1 m | 1.6 m | Water, 0 to 2 m |
|---|---|---|---|---|---|---|---|
| `corrected` | 0.13 K | 0.92 K | 0.69 K | 0.43 K | 0.68 K | 0.43 K | -2 mm |
| `top-kept` | 0.13 K | 0.92 K | 0.69 K | 0.43 K | 0.68 K | 0.43 K | 0 mm |
| `pull-332` | 0.51 K | 1.21 K | 0.80 K | 2.05 K | 2.27 K | 2.35 K | -20 mm |
| `1d6e370e` | 0.51 K | 1.21 K | 0.80 K | 3.02 K | 5.17 K | 6.90 K | -128 mm |

The tables below were made with the step as it was before 0.8.0.

At 3 km the top metre over land holds, in millimetres of water:

| Start | four layers given to the step | this step | `top-kept` | `1d6e370e` |
|---|---|---|---|---|
| GFS, Iowa, 28 July 2026 12Z | 189 | 199 | 202 | 129 |
| IFS, Iowa, 28 July 2026 12Z | 206 | 197 | 202 | 145 |
| GFS, eastern France, 7 July 2026 06Z | 178 | 179 | 185 | 113 |
| IFS, eastern France, 7 July 2026 06Z | 159 | 166 | 171 | 126 |

Water from ECMWF's or Noah's land model (GFS, GEFS) is first moved to the soils RUC runs on (docs/init-sources.md),
whose wilting points lie above Noah's, and to the depths of Noah's four layers. This is woof's soil-moisture index
remap with its one table, as woof's own RUC starts use it. NOAA's code gives GFS water to the step as published;
`--soil-remap off` does the same. Sea ice and open water keep what the producer gives them.

NOAA's code also dries the top five levels, 45 cm of soil, of a column that is drier upward by a further 25 to 5 %, as
"typical for daytime", whatever the hour. The start did the same up to 0.7.13. HRRR's own levels say where that is right:
averaged to four layers and put back (360,000 columns of six hours of May 2024 to August 2026, 200,605 of them drier upward),
water less HRRR's own, in per cent:

| Columns | Step | 0 cm | 1 cm | 4 cm | 10 cm | 30 cm |
|---|---|---|---|---|---|---|
| drier upward, by day | top five levels dried | +12 | -19 | -16 | -12 | -5 |
| | not dried | +50 | +1 | -1 | -2 | +1 |
| | this step | +4 | +1 | -1 | -2 | +1 |
| drier upward, by night | top five levels dried | +21 | -20 | -16 | -11 | -4 |
| | not dried | +61 | 0 | -1 | -1 | +1 |
| | this step | +5 | 0 | -1 | -1 | +1 |
| all | top five levels dried | +21 | -10 | -9 | -6 | -1 |
| | this step | +2 | 0 | -1 | -1 | +2 |

Only the surface is much drier, by night as by day, and in columns that are not drier upward too. The start now leaves the
levels below it as the source has them and gives the 0 cm level, half a centimetre of soil, HRRR's own share of the water
1 cm down: half where that soil holds 0.3 or less of the way from its least water to field capacity, all of it from 0.9 on, a
straight line between. It holds for cold ground as well: over bare ground below 0 C (66,042 columns of four hours of March,
October and December) the surface is -3 to +13 % off with this step, by the hour, and +22 to +47 % with NOAA's drying. On the
High Plains of 15 July 2024 22Z, a day outside those hours, the surface goes from 63 to 15 % too wet and the level at 1 cm
from 13 to 1 % too dry.

RUC was run over the land of five 3 km cases (Iowa, Florida twice, Oklahoma and the High Plains, 115,000 land cells, 4 to 6 h)
under each case's own hourly weather, from HRRR's own nine levels and from the same put back from four layers. The 2 m
temperature then differs by 0.050 to 0.178 C rms with NOAA's drying and by 0.035 to 0.136 C with this step, the 2 m vapour by
0.047 to 0.149 and by 0.033 to 0.108 g/kg, the latent heat by 11 to 47 and by 7 to 33 W/m2: nearer with this step in every case.

`--ruc-soil-step top-kept` leaves the surface's drying out (experimental). Mean absolute error of 3 km `hrrrv5` forecasts
against stations over the four hours scored on each day, with 45 cm dried and with `top-kept`:

| Start | Stations | 2 m temperature, C | 2 m dew point, C |
|---|---|---|---|
| GFS, Iowa, 28 July 2026 12Z | 61 | 1.85, 1.69 | 5.10, 4.71 |
| IFS, Iowa, 28 July 2026 12Z | 61 | 4.16, 3.64 | 4.13, 3.64 |
| GFS, Arkansas, 12 August 2026 12Z | 58 | 1.02, 1.25 | 2.06, 1.93 |
| IFS, Arkansas, 12 August 2026 12Z | 58 | 2.50, 2.80 | 2.78, 2.96 |
| GFS, Spain, 24 June 2026 06Z | 11 | 1.15, 1.35 | 2.82, 3.00 |
| IFS, Spain, 24 June 2026 06Z | 11 | 1.42, 1.28 | 3.35, 3.15 |
| IFS, eastern France, 7 July 2026 06Z | 38 | 1.44, 1.64 | 2.13, 2.15 |

Without the drying the dew point is better on four of the seven starts and the temperature on three: where a forecast is too
cool for another reason, drier ground hid a part of it. All seven begin in the morning; no start at night has been scored.

The dry Iowa afternoon of 28 July 2026 comes from RUC's transpiration, not from this step: a start from HRRR, with
HRRR's own soil water, was as dry ([the transpiration forms and their scores](physics-suites.md#inputs-a-suite-needs)).

`--ruc-soil-step 1d6e370e` runs the producer's own step, for comparison with NOAA's code. `WOOF_HEX_RUC_SOIL_STEP`
sets the same choice on every start door. The receipt's `source_soil` block records the step, the source's soil model
and the water of the top metre before and after.

## Deep-soil temperature: ERA5, not NOAA's ISLSCP-I

When the init builds the fork static (any region or mesh whose static lacks the suite's fields), its
deep-soil temperature (`soiltemp`, the temperature RUC holds its lowest soil level toward) comes from
`soiltemp_era5_1deg`: ERA5's 1990-2019 annual-mean 2 m temperature reduced to sea level at 0.0065 K/m,
on the same 1-degree layout. `woof fetch-geog` builds it from ERA5 (Licence to Use Copernicus
Products: commercial use allowed, attribution required).

NOAA's recipe reads `soiltemp_1deg` (ISLSCP-I) instead. Its licence is unclear (CEDA states
"Permitted Use: Unstated"), so it is held out of the default geography. The two differ over land by:

| | ERA5 minus ISLSCP-I |
|---|---|
| all land, mean (area-weighted) | +1.9 K (+1.8 K) |
| 95 % of land cells | -0.6 to +4.8 K |
| CONUS / Europe / East Asia, mean | +1.6 / +2.1 / +2.4 K |
| largest | -6.7 K to +11.1 K (a few mountain and desert cells) |

So a region built here starts its deep soil about 2 K warmer than NOAA's recipe would. NOAA's own
static (the conus3km preset reads NOAA's published file) is not rebuilt, so that preset keeps NOAA's
field exactly. `--deep-soil-temperature islscp-i` selects NOAA's dataset by name (it prints its licence
note); the receipt's `deep_soil_temperature` block records which one a run used.

## Regions of any shape (country and regional doors)

`woof hex country` and `woof hex regional` with `--physics-suite hrrrv5` take the
producer end to end on the region they cut: case 7 on the cut (its fork static built from the
geography) and case 9 boundaries from the source's hourly (GFS) or 3-hourly (IFS) leads. Both doors
take the same shapes: `--point LAT,LON --radius-km R`, `--ellipse LAT,LON,A_KM,B_KM[,AZIMUTH]` and
`--shape FILE` (a polygon, lat-lon box or cap Shape row, or GeoJSON; `country --polygon` as before).
Use `--devices` to split the region into one rank per selected card
on the same host. The region's partition is built from its own grid and
each selected card must pass admission. See the
[regional walkthrough](hex-point-hrrr.md#run-one-regional-domain-across-cards-on-one-host-experimental).

## Source pin selection

`--physics-pin-set rrfs-44c0849` selects the route whose `init_producer` is
`rrfs-mpas-44c0849`. Without an explicit pin, the door follows the route marked
`route_default` (implicit true for existing rows). The new route stays off default
until the whole forecast proof is accepted. The old `rrfs` pin remains selectable.

Both producers use `rw_mpas_init_v831` and the existing bridge ABI. The new row
selects configured hybrid coordinates (default true, transition 30,000 m), omits
retired `defc_a` and `defc_b`, includes `tke` from the new init Registry, and
clears unfrozen ice and snow over open water.
Static and GSL orography sources are unchanged between these pins.

## Proof at 1d6e370e

Every stored value is compared with the fork's own strict native `init_atmosphere` (GNU, single
precision, no FP contraction, one MPI rank) on real GFS inputs; no field is excluded and there is
no tolerance.

| Check | Result |
|---|---|
| Producer module replay, landed code: 22 case-7 inits (x1.2562 and x1.10242, 2023-03-31 and 2022-12-22, RUC9 and Noah4 soil, canonical hrrrv5, field-order fixtures, a CONUS cut, conus12km) and 104 case-9 boundary files (GFS and RRFS hydrometeor options, 25 hourly endpoints per date, conus12km) | 126 files, 1,359,006,343 values, 0 different |
| Fork static (MODIS 15 s, BNU, LAI, nvegopt 2) on x1.2562 | 74 fields, 1,316,394 values, 0 different |
| GSL drag statistics generator (78 native cases, x1.2562 to x1.40962) | 5,839,920 words, 0 different |
| The door's own job builder from the table: canonical hrrrv5 case 7 on both meshes and dates and the CONUS cut | 97,943,436 values, 0 different; every recipe value equal to the replayed jobs |
| The door's boundaries (carrier from its case-7 init) on four hourly case-9 files | 5,924,138 values, 0 different |

These were measured before 0.7.0. From 0.7.0 the RRFS case-7 and case-9 producers read relative
humidity below zero after the horizontal step as zero (CHANGELOG 0.7.0, Fixed); the replayed
modules are unchanged, and a whole file differs only in the columns where that happens and
in the vertical velocity of their neighbours.

One exceptional-terrain fixture (non-finite terrain input) is bitwise equal to the replayed
producer, but a rerun of the native writes different NaN payloads than its original run did, so
that row is equal to the producer of record, not to a fresh native rerun.


## Proof at 44c0849

The referee is the strict single-precision, one-rank init derivative with exactly
two optional aerosol pointer `NULLIFY` statements carried from the earlier
approved init correction. The pristine native binary segfaults on these case-7
inputs. The reference publication labels the carried correction as confirmation
pending; these results are against the labelled derivative.

| File | Stored values | Different |
|---|---:|---:|
| x1.2562, 2023-03-31 12Z, hrrrv5 RUC9 case 7 | 9,072,521 | 0 |
| lam7k, same time and recipe, case 7 | 34,645,137 | 0 |
| lam7k case 9, 12Z | 14,131,908 | 0 |
| lam7k case 9, 13Z | 14,131,908 | 0 |
| Total | 71,981,474 | 0 |

Both the engine module replay and the door's table-built job replay pass this
matrix with no excluded fields or tolerance. The engine's committed plan is
`tools/rustwx/crates/rw-mpas/tests/rrfs_native/module-file-replay-44c0849-v1.json`.
The door uses `tests/rrfs_init_door_replay.py --physics-pin-set rrfs-44c0849`.
The plan authenticates the published native executable, correction, audit,
rebuild, run manifests, inputs and reference files.

### What this matrix proves on boundaries, and where the default differs

The boundary rows above ran native with `config_lbc_hydrometeors_rrfs=true`,
`config_lbc_hydrometeors_gfs=false` on a GFS first guess, and both replays run
`absent_numbers=zero`. That proves the Rust producer equals native at those switches. It is
neither NOAA's GFS recipe nor what the door writes by default:

| Recipe | Switches on a GFS parent | Rain, cloud, ice number the model gets | Graupel number the model gets |
|---|---|---|---|
| NOAA `exrrfs_lbc.sh` at rrfs-workflow 570c81f | `gfs=true`, `rrfs=false` | zero (fields not written) | zero (field not written) |
| The matrix above | `gfs=false`, `rrfs=true`, numbers zero | zero | from mass, as the fork does |
| The door's default | `gfs=false`, `rrfs=true`, numbers from mass | from mass | TEMPO's own number, and its volume |

NOAA's switches are also exact at 44c0849: the producer against the same native derivative with
`gfs=true`, `rrfs=false`, numbers zero, on lam7k case 9 at 12Z and 13Z, gives 8,257,278 values per
file, 0 different. Mass, wind, temperature and aerosol fields are the same under all three
recipes; only the number fields differ. So `exact` applies to native at the named switches with
numbers zero, and the default is a declared departure from it, in the boundary files' number
fields and in the case-7 init's `nr`, `nc` and `ni`.

Two more departures belong to the default since 0.8.0, under fast numerics and not under `--boundary-recipe noaa`.
Graupel: the fork writes a number (from the NSSL scheme's hail constants) and no volume. TEMPO sets both itself only
where both are zero, so it read every graupel particle that came over the edge as its densest class, 800 kg/m3. The
file now holds the number and the volume of TEMPO's own relation for a host without them (500 kg/m3, one-moment
Thompson graupel, as HRRR's is; WOOF-ArWen's TEMPO starts use the same). On a 3 km region over Iowa (HRRR 2024-05-21 13Z,
4,410 edge points with graupel over 0.01 g/kg, all of them without a volume) the median volume diameter at 0.1 to
1 g/kg goes from 2.8 to 4.7 mm and the echo of that graupel from 35 to 40 dBZ. Weight: the columns are balanced with
the cloud and rain they carry, as the start is (docs/init-condensate-balance.md).

Why the default departs. TEMPO reads rain mass with zero number as the largest drops it allows,
and GFS carries light rain almost everywhere. On lam7k from GFS 2023-03-31 18Z, 6 h, fast numerics,
one card, same init:

| Boundary rows at the time shown | Door default | NOAA's GFS switches | Default without graupel number |
|---|---:|---:|---:|
| Outer 2 rows, mean composite reflectivity, 19Z | -17.5 dBZ | 12.9 dBZ | -15.3 dBZ |
| Outer 2 rows, at least 20 dBZ, 19Z | 0.0 % | 47.5 % | 0.0 % |
| Inner 5 rows, at least 40 dBZ, 23Z (GFS storms at the edge) | 4.3 % | 18.0 % | 16.8 % |

The storms inside the domain are in the same places in all three runs.

On an RTX 5090 host, the old worker/producer took 1.084 s prepare and 5.142 s case 7 on
x1.2562. The new door/producer took 0.733 s prepare and 2.194 s case 7 on the
same input. These are single-run wall times on a shared machine.
The final worker also preserves the old producer on x1.2562 and the regional
hourly cut: 13,096,075 stored values, zero differences.
