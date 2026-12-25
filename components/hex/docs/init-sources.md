# Init sources: one table, one path

`woof hex init-source` builds an initial condition from any row of
`woof/hex/data/init-sources.v1.json` or `woof/hex/earth2_init_rows.json`.
Every row travels the same four
stages; no line of `woof/hex/init_sources.py` names a source, and
`tests/test_init_sources.py::test_the_path_names_no_source` holds that.

```
acquire  ->  [remap]  ->  decode (met_intermediate)  ->  init door  ->  [order + case JSON]
```

```sh
python -m woof.hex.cli init-source --list
python -m woof.hex.cli init-source --source ifs-ens --member 1 --cycle 2026-10-03T12 \
  --out-dir OUT --grid GRID.nc --static STATIC.nc --vertical-spec SPEC.json \
  [--order-map ordering.nc --hex-order hex_order --case-template case.json] \
  [--staged DIR] [--writer met_intermediate] [--remapper gdt101_remap]
```

`--writer` and `--remapper` are optional. Without them the door finds both
binaries the way it finds every engine: its own variables
(`WOOF_HEX_MET_INTERMEDIATE`, `WOOF_HEX_GDT101_REMAP`), woof's
(`WOOF_MET_INTERMEDIATE`, `WOOF_GDT101_REMAP`), the `libexec/bridges`
directory the woof wheel installs them in, `~/.woof/bridges`, then `PATH`.
`woof hex doctor` reports `met_intermediate`. The writer, the remapper and the
Vtable are all resolved before anything is downloaded.

The receipt `OUT/init-source-receipt.json` records the table digest, the row,
every product's address, byte count and SHA-256, the writer argv and digests,
and the init argv. The init door's own provenance receipt sits beside the init.

## What a row declares

| Key | Meaning |
|---|---|
| `products` | Files to acquire. `url` is a template or a list of mirror templates (`{yyyymmdd}`, `{hh}`, `{member}`, `{member_tag}`, set keys). `index` selects records of a large file by its JSON-lines index (`select` is a key/value map, or `"member"`). `transport: cds` is a Copernicus request. `codec: bz2` unwraps on arrival. `expand` repeats the product over one of the row's `sets`. |
| `members` | Control and perturbed member addressing: a filename tag, or index keys. |
| `sets` | Named lists of template variables (pressure levels, soil nodes, soil layers). |
| `remap` | For a source on an unstructured grid: mesh size, centre, the regular target, and which products carry latitude, longitude and land fraction. Each product then names its record selector and remap method. |
| `decode` | The Vtable (under the package's `data/vtables/`, so every wheel and sdist carries it) and the `met_intermediate` map-source label; `file_label`, where the decoded file is to name its source more closely than that label does. |
| `first_guess` | `nfglevels`, `nfgsoillevels`, `use_spechumd`: facts of the source's ladder. |
| `vertical`, `surface`, `grid`, `limits`, `license` | What the source publishes, in words a reader can check. |
| `status: refused` + `refusal` | A source whose bytes cannot travel the path, with the breakage named. |
| `surface_input` | A companion analysis the init reads as MPAS's surface input (`--sfc-met`): the products of `product_role`, decoded with their own `vtable` and `map_source` into a second WPS intermediate whose SEAICE is interpolated over water with that file's own LANDSEA. Never part of the primary decode (`ifs`, `ifs-0p1`, `ifs-ens`, `aifs`, `aifs-ens`: the same cycle's GFS ICEC and ICETK, because ECMWF open data publishes sea-ice thickness only, and AIFS no sea-ice field). |
| `cycles` | The publication's own cycle window: `first` (the earliest cycle posted) and `refused` windows `[from, until)` of posted cycles that cannot make an init, each with its sentence. Checked from the table alone, before the mesh, the static or any download (`ifs-0p1`: the first cycle, 2026-10-20 06Z, has no soil). |

`run_switches` at the top of the table holds the init switches that belong to
the run and the mesh. They are the same for every row, so two sources differ
only in their meteorology.

## Adding a source

1. Inventory real bytes (`grib2_inventory`) and write the rows a Vtable needs.
   Reuse an existing Vtable when the centre's codes match.
2. Add the row. If the centre is new to `met_intermediate`, its closed
   map-source vocabulary needs a row there (the rules come from WPS `rrpr.F`).
3. Run `init-source`, then `initial-source-skill audit` on the init.

No Python is added. If a source needs a transform the path does not have, the
transform is added once as a declared stage (as `remap` was), never as a
branch on the source's name.

## Rows today

| Row | Products | Vtable / map source | First guess |
|---|---|---|---|
| `gfs` | one pgrb2 0.25-degree file | `Vtable.GFS-hydrometeors.rw` / `ncep-gfs` | 34 levels, 4 soil; cloud water, ice, rain, snow and graupel |
| `ifs` | one open-data oper file, plus the same cycle's GFS ICEC + ICETK + LAND (surface input) | `Vtable.ECMWF-OD.rw` / `ecmwf` | 15 levels, 4 soil |
| `aifs` | one open-data AIFS file, plus the same cycle's GFS ICEC + ICETK + LAND (surface input) | `Vtable.ECMWF-OD.rw` / `ecmwf` | 15 levels, 2 soil, specific humidity |
| `ifs-ens` | one member's records by index, plus the oper terrain record and the same cycle's GFS ICEC + ICETK + LAND (surface input) | `Vtable.ECMWF-OD.rw` / `ecmwf` | 15 levels, 4 soil |
| `gefs` | one member's pgrb2a + pgrb2b pair | `Vtable.GFS-hydrometeors.rw` / `ncep-gefs` | 32 levels, 4 soil; cloud water (GEFS posts no ice, rain, snow or graupel) |
| `era5` | CDS pressure-level + single-level GRIB1 | `Vtable.ERA5.rw` / `ecmwf` | 38 levels, 4 soil |
| `icon` | 120 bz2 records on the native icosahedral mesh, remapped | `Vtable.ICON.rw` / `dwd` | 19 levels, 8 soil |

The `icon` row needs the engine at or after the commit that gives
`gdt101_remap` a whole-sphere target and `met_intermediate` the `dwd` map
source and the soil-water-mass rule. Every other row runs on the unchanged
writer.

## Alaska from HRRR, and the archived NAM

`woof hex regional --source hrrr-ak` starts a region in Alaska from NOAA's 3 km Alaska HRRR: every three hours since
11 July 2018, to 48 h from the 00, 06, 12 and 18 UTC cycles and 18 h from the others. `--source nam` starts one in the
contiguous US from the 12 km NAM's archive, 16 September 2021 to its last cycle, 3 November 2026 06Z, every 3 h to 84 h. Both need
gpuwm 3.0.11 or later and take their own files at the edges (`--boundary-source gfs` takes GFS's). Their levels end at 50 hPa. From
gpuwm 3.1 on the air above, 40 to 1 hPa, is GFS's at the same hour, and so are temperature, wind and moisture at 50 hPa itself; the
heights go on from the source's own 50 hPa. So `hrrrv5` and the RRFS suites, whose model top is at about 22 hPa, start from both. If
GFS cannot be read the start stops and says so. GFS's archive for this begins on 22 March 2021, 12 UTC: from an older Alaska HRRR the suites with a lower top
start as before, and `hrrrv5` is refused at the plan.

HRRR gives sea ice as yes or no. A start takes how much of each icy cell is covered from the newest GFS analysis:
[repairs of the start](start-corrections.md#ice).

## ERA5's thin snow on high ground

ECMWF's snow analysis takes the satellite snow map below 1,500 m only, so on high plateaus ERA5's snow is its model's own: a few
millimetres over most of Tibet, where the map has bare ground. The rows `era5` and `era5-cds` read NOAA's daily snow map (IMS,
4 km, the northern hemisphere, from 25 February 2004; `decode.snow_map` in the table). On land above 1,500 m a point with less than 50 mm
of snow water keeps all of it where the map sees snow on half or more of the 28 km round it, none where it sees none, and in
between in proportion. Deeper snow is never touched. Tibet above 3,000 m on ERA5's own 0.25 degree grid, with the cover that Noah
makes of the water:

| Day, 00Z | Seen by the map | Cover from ERA5's snow | Now | Mean absolute error, before and now |
|---|---|---|---|---|
| 10 February 2026 | 0.26 | 0.40 | 0.28 | 0.21, 0.09 |
| 5 May 2026 | 0.40 | 0.50 | 0.39 | 0.24, 0.15 |
| 27 November 2026 | 0.34 | 0.49 | 0.35 | 0.26, 0.13 |

Between 1,500 and 3,000 m in the rest of the hemisphere the same error falls from 0.14, 0.09 and 0.15 to 0.11, 0.07 and 0.11.
ECMWF's open data needs none of this and is left as it is: on 20 December 2026 it had 1 mm or more on 1 % of Tibet's high
ground where the map sees none; ERA5 had it on 18 to 34 % on the three days above. The southern hemisphere has no such map.

Four 24 h runs at 120 km (`global-120km`, `--physics-row mpas`), with the map and without it, from 27 November and 10 February 2026
00Z, against the 2 m temperature of the stations above 2,000 m in and round Tibet, every three hours (374 and 260 reports):

| Start | Mean error, before and now | Mean absolute error, before and now |
|---|---|---|
| 27 November 2026 | -1.27 C, -0.76 C | 3.74 C, 3.81 C |
| 10 February 2026 | -1.02 C, -0.52 C | 3.97 C, 3.90 C |

The cold afternoons gain the most (at 12Z the absolute error falls from 4.35 to 4.20 C and from 4.29 to 3.93 C); some nights, which
were not too cold, get 0.1 to 0.3 C worse.

The receipt's `decode.snow_map` gives the map's address and counts the points. A start that cannot read a map says so in
one line and keeps ERA5's snow; `WOOF_HEX_SNOW_MAP=off` and strict numerics do the same.

## Snow on the ground over the US

HRRR, RRFS, GFS and ERA5 have the mountain snow of the western US far too light. Where stations above 1,800 m with a deep pack
measured 1114 mm of depth on average (32 starts, April 2023 to December 2026), HRRR has 341 mm. With gpuwm 3.1 a start takes the US national snow analysis
(SNODAS, 06Z each day) on the land it covers, through the same table and reader as woof's starts. The analysis is carried to the
hour of the start with HRRR's hourly analyses: their temperature and dew point above freezing melt it, and the snow HRRR gained
since 06Z is added. HRRR's own snow is not taken. Within 200 km beyond the analysis's edge the source's snow takes a share of the
correction that fades to none, at most five times its own snow, so there is no step along the Canadian border.

A start from HRRR on `hrrrv5` or an RRFS suite, whose surface step writes the snow of HRRR (or RRFS) again, takes the analysis
once more on those cells. The init receipt's `observed_snow` gives the analysis, the hours it was carried and the cells. Water,
sea ice and all other land keep the source's snow. A start keeps it everywhere, and says so, before 30 September 2003, without a
network, or with an older woof. `WOOF_HEX_SNOW_ANALYSIS=off`, `WOOF_HEX_SNOW_DEPTH=mpas`, `--noaa-settings` and strict
numerics do the same.

## The temperature of the sea

The start programs copy a source's skin temperature into the sea. The skin of a 0.25 degree point beside land is part land, so the
sea along a coast starts too warm by day and too cold at night, and with `sst_update` off it stays so all run. A file with the
sea's own temperature repairs it in either of two ways:

- `--sfc-met FILE`: a WPS file with `SST` and `LANDSEA`. Every water cell with a water point of that file near it keeps its value.
- `SST` in the first-guess file, beside `SKINTEMP`: read for every water point where the two differ. A file whose `SST` repeats the
  skin gives nothing.

The receipt's `inland_water` (`open_water` on the RRFS suites) counts the cells: `cells_on_the_surface_file`,
`cells_on_the_sources_sst`.

## Ground above the source's own

A 3 km ridge can stand 400 m above the ground of a 0.25 degree source. The start programs move the source's skin and soil
temperature there by 6.5 K per km, and hour 0's 2 m temperature took the same rate. A ridge stands out of the cold air of a clear
night, so it began too cold. Since 0.8 ground above the source's own takes the fall of the source's own air: in part between its 2 m
temperature and 850 hPa, in part from 850 to 500 hPa, held between -4 and +6.5 K per km, so high ground never starts colder than
the start programs have it. The skin takes the whole change, the soil a
part that fades by e in 0.15 m of depth. Ground below the source's own keeps 6.5 K per km. A source on its own native grid (HRRR,
RRFS) has no pressure levels in its file and keeps the start program's values. The receipt's `ridge_temperature` counts the cells;
`WOOF_HEX_RIDGE_TEMPERATURE=fixed` leaves it out.

## Ice and water of the Great Lakes

A start gives the Great Lakes the day's observed ice cover and water temperature: NOAA's Great Lakes Surface Environmental
Analysis (GLSEA), through the same table and reader as woof's starts, the newest day at most 48 h old. A cell with 2 % ice
or more is an ice column and any other is open water, as the init writes the driving model's ice. An ice cell the driving
model had too keeps its temperature; a new one takes the 2 m air's over its ice, 0 C at most. The init receipt's
`observed_lakes` names the analyses and counts the cells. Smaller lakes take the ice of NOAA's daily snow and ice map, or of the
source's soil where the map is not there: [repairs of the start](start-corrections.md#ice).

## ECMWF cycles before 12 May 2026 and hrrrv5

ECMWF's open data (`ifs`, `ifs-ens` and the AIFS rows) ended at 50 hPa, about 20 km, through the run of
2026-05-12 00Z, and reaches 10 hPa (27 km or more) from the 06Z run of that day on. hrrrv5 and the RRFS suites have their
model top at 25.2 km, and their start program does not extrapolate temperature. A start of one of them from an earlier
cycle is refused before the mesh and any download, in every season. `--source ifs-gfs-top` starts from the same IFS
cycle with GFS above 50 hPa. Other suites start from those cycles as before.

## Soil water from a source with other soils

ECMWF's land model and the land models here hold water differently: one amount of water is a wetter soil in
one than in the other. The init reads the source's soil model from the decoded file's own soil layers (ECMWF's
are 7, 21, 72 and 189 cm thick, Noah's 10, 30, 60 and 100) and, where the land model that runs has other soils,
moves the water to them by the same place between wilting point and field capacity. A value above ECMWF's field
capacity keeps its place between field capacity and saturation. This holds for every start from ECMWF fields, the AIFS
family included, on RUC, before its nine levels are made (docs/rrfs-init.md). Water from GFS and GEFS, which run Noah, is
moved for RUC too.

RUC needs four soil layers, to 1 m. AIFS and the AIFS ensemble publish two, to 28 cm. A start of either on a suite with RUC
(hrrrv5, `rrfs_v2_dev`) takes the layers below 28 cm from ECMWF's IFS run of the same cycle by itself, in every door, and
says so in one line: `aifs` starts as `aifs-ifs-soil`, `aifs-ens` as `aifs-ens-ifs-soil`. All members of an ensemble share that
one deep soil. On Noah suites both rows start from their own two layers as before.

The water of a 0.25 degree file is a mean over the ground round each of its points. With gpuwm 3.1 it is read against the mean
of the soils there, with weights that fall to zero at the next file point; an older woof reads it against the one soil in the
middle, and half-wet ground between sand and loam started as wet sand or as dry loam. ERA5's water is read against ERA5's own map of
soils, which differs from the 9 km IFS's on 9 % of land: the files of `era5`, `era5-cds` and of generated starts on ERA5's
surface name their source `ECMWF ERA5` for it (a row's `decode.file_label`).

On Noah and the WOOF-ArWen route's Noah-MP, ECMWF's water is kept as published, as real.exe and native MPAS-A keep it, up to
what Noah's soil can hold: water over saturation starts at saturation (exact mode keeps the copy). The
remap dried it there, because ECMWF's wilting point lies well above Noah's (0.151 against 0.066 for a loam), and IFS
starts on `convection_permitting` were worse against stations with it. Mean absolute error of the 2 m temperature and
dew point over 12 hours, as published and then moved: Iowa, 28 Jul 2026 12Z (61 stations), 2.52 and 3.32 C, 1.70 and
2.19 C; Spain, 24 Jun 2026 06Z (11), 1.21 and 1.67 C, 2.43 and 2.99 C; Arkansas, 12 Aug 2026 12Z (58), 1.43 and 1.43 C,
1.84 and 1.89 C. Water from GFS and GEFS on Noah or Noah-MP, and from RUC's own soils (HRRR, RRFS), is not moved either.

`init.nc.provenance.json` records it under `source_soil`: the source's soil model, the target model, the soils
the water was read on, and the mean water of each level over land before and after. A woof with a map of ECMWF's
soils takes the source's soil class from that map; any other takes the class nearest in texture that can hold the
water. `--soil-remap off` keeps the source's water as published.

### Snow near glaciers and in spring

ECMWF's analyses hold a glacier, or the last snow of a mountain range, in single grid points: 442 mm of snow water at
one 0.25 degree point of the Alps on 7 July 2026, none at most points round it. A start takes its snow from the four
source points round each cell, so such a point put snow, and its cold ground, on every cell within 25 km, valleys
included. Where the four points disagree, the start now uses their heights:

- the averaged snow from the height of the lowest snowy point up. Below it the snow fades evenly with height, to none
  at the highest bare point, or 300 m below the snowy one where a bare point stands closer to its height or above it;
- a cell that loses its snow takes its skin and soil temperature from the bare points, in the same measure.

ERA5 marks a glacier with 10 m of snow water, and so did ECMWF's open data until May 2026. On a 0.25 degree grid the points
round a glacier hold a part of it, so cells near an ice cap started under metres of ice. A point that holds 3 m of snow
water or more, or 1 m and five times the median of the points round it, is taken for a glacier. Up to two points from one
of 3 m, 0.3 m is enough if it is more than five times the most that any point up to two from it holds that is clear of the
glaciers and not over 300 m lower: ECMWF's 955 mm at 36.00 N, 81.25 E on 15 March 2026, among points of about 12 mm. It
and the points that touch it give way to the nearest land point clear of them, and the cell takes its snow, its snow's
density and its ground from that. A cell at least as high as the highest such glacier point among its own four keeps the
averaged snow. On cold ground it does so only where that point holds 1 m or more and no bare land point next to it stands
as high: ECMWF's 4039 mm at 4922 m beside 4 mm at 5089 m says nothing about the snow at 4922 m.

This holds in winter too. Where the ground is cold a cell beside a glacier keeps at least 20 mm of its snow, even if the
clear points have none, and its own ground temperature: of 4,643 such cells round the glaciers of Iceland, Alaska, the
Alps and the Karakoram on three winter days, 63 % have snow on the snow map. What can stay: a point of 0.3 to 1 m beside
a glacier is not taken for one, and where no clear point is near, a deep one can stand in for its neighbours.

The step only ever takes snow away. Away from glaciers it does nothing where the bare points' top soil is at 5 C or colder
(fully from 10 C; beside a glacier 2 and 5 C), so winter snow stays as it was. Land ice keeps its snow. Sea and lake
points take no part. Land cells at 3 km against the snow cover map of the US National Ice Center:

| Start | Snow where the map has none, before | after | Snow where the map has it, before | after |
|---|---|---|---|---|
| IFS, Alps, 7 July 2026 | 525 | 233 | 122 | 116 |
| IFS, Alps, 15 April 2026 | 1528 | 1452 | 2103 | 2103 |
| IFS, Alps, 15 January 2026 | 601 | 599 | 4762 | 4762 |
| IFS, southern Norway, 7 July 2026 | 512 | 473 | 107 | 107 |
| ERA5, Iceland, 7 July 2026 | 2833 | 361 | 1368 | 1173 |
| ERA5, southern Alaska, 7 July 2026 | 4086 | 1004 | 9062 | 7743 |
| ERA5, Iceland, 15 January 2026 | 278 | 278 | 9192 | 9192 |

From ERA5 some true snow goes with it: cells close to an ice cap whose nearest clear points are bare.

It runs for every start from ECMWF fields, ERA5 included, on every land model. The init receipt's `snow_by_height` says
how many cells changed. `WOOF_HEX_SNOW_BY_HEIGHT=off` keeps the averaged snow.

### Snow depth

MPAS's init reads a source's snow water and lays it at 200 kg/m3. Fresh snow is about half as dense, so a start had about
half its source's depth. A start now takes the depth from its source: each cell gets the density of the source's snow at
the four points round it, and its depth is its water over that density. The density is kept within 58.8 to 500 kg/m3, the
range of the RUC land model. Where a source gives water only, the snow stays at 200 kg/m3 and the receipt says so.

| Rows | What the source gives | Start before | Start now |
|---|---|---|---|
| `hrrr`, and the part of a blend that is HRRR | water, depth | 200 kg/m3 (HRRR's depth in an `hrrrv5` blend) | HRRR's depth |
| `rrfs`, `rrfs-ens`, `rrfs-ens-ak`, `-hi`, `-pr`, `gem-hrdps`, and their part of a blend; `hrrr-ak`; `nam` | water, depth | 200 kg/m3 | the source's depth |
| `gfs`, `gfs-gdex`, `gfs-rrfs`, `gefs` | water, depth | water doubled, at 200 kg/m3 | water doubled, GFS's depth |
| `ifs`, `ifs-0p1`, `ifs-gfs-top`, `ifs-ens` from the 11 February 2026 12Z run on | water, density | 200 kg/m3 | ECMWF's density |
| the same from the 20 November 2025 12Z run to then | water only | 200 kg/m3 | 200 kg/m3 |
| `ifs`, `ifs-ens` before 20 November 2025 12Z; `aifs`, `aifs-ens` and their `-ifs-soil` rows | none; GFS's water and depth are taken | GFS's water as published, at 200 kg/m3 | GFS's water doubled, GFS's depth |
| `era5`, `era5-cds` | water, density | 200 kg/m3 | ERA5's density |
| `icon`, `icon-eu`, `icon-d2` | water, depth | 200 kg/m3; the source's depth on the RRFS suites | the source's depth |
| `cfs` | water, depth over land only | 200 kg/m3; the source's depth on the RRFS suites | CFS's depth, and 200 kg/m3 where it gives none |
| `gem-rdps` | depth; the water is made from it at 200 kg/m3 | RDPS's depth | RDPS's depth |
| `hafs-a`, `hafs-b`; `gfs` with a storm merge or source parameters | GFS's water only | GFS's water as published, at 200 kg/m3 | GFS's water doubled, at 200 kg/m3 |
| the AI models that woof composes, on GFS's or GDAS's land | GFS's water; a depth from GDAS alone | GFS's water as published; GDAS's depth, else 200 kg/m3 | GFS's water doubled; GDAS's depth, else 200 kg/m3 |

GFS's water is doubled as WPS doubles it. Against the snow analysis SNODAS over the US, ten winter days at 06Z from
December 2024 to December 2026, 41,894 GFS points with snow: the water as published is 49.6 mm too low on average, doubled
34.6 mm too low, where SNODAS has 64.7 mm; the average is nearer doubled on each of the ten days. Point by point the mean
absolute error is 51.3 mm as published and 45.8 mm doubled. `WOOF_HEX_GFS_SNOW_CONVENTION=raw`
keeps the published water in every start of `init-source`, `regional`, `country` and `global` that reads or borrows it, and
a published depth is the same under both; `wps` is the default. It is woof's `[ingest] gfs_snow_convention`. The GFS v17 starts
do not read it.

On sea ice the water stays as published. GFS's ice model keeps its snow at 330 kg/m3 and its files give water and depth in
that ratio at 97 to 99 of 100 Arctic ice points (21 May 2024, 15 January and 15 September 2026); doubled, that snow would
weigh 660 kg/m3. `WOOF_HEX_SNOW_DEPTH=mpas` and strict numerics double it there too, as WPS does.

This is so on every land model. The init receipt's `snow_depth` says how many cells took the source's density.
`WOOF_HEX_SNOW_DEPTH=mpas` brings MPAS's arithmetic back, bit for bit, and strict numerics use it: the first guess holds the
published depth under a name (`SNOD`, `SNOW_DEN`) that no start program reads.

### Water vapour and heights

The init makes vapour from relative humidity as MPAS-A does: the number times its own saturation over water. The centres mean
something else by the number (NCEP and ECMWF count ice saturation in the cold, and each has its own curve), so a start had
0.15 kg/m2 more water than GFS in the global mean column, 0.31 more than IFS, and 5 to 11 % more at 100 hPa. The decoded
first guess now holds the relative humidity from which that formula gives the source's own mixing ratio: from its specific
humidity where the file has it (IFS, ERA5), else from its relative humidity on the publisher's own curve (GFS, GEFS, CFS,
ICON, and the GFS levels above ICON's top). Boundary files are read the same way.

AIFS publishes humidity up to 50 hPa and everything else up to 10 hPa. The levels above 50 hPa take the vapour of 50 hPa;
they were read as dry.

A source that publishes geopotential (AIFS, ERA5 from the Climate Data Store, ICON, and every ECMWF terrain) names its
gravity in `decode.geopotential_gravity`, 9.80665 for both centres. WPS divides by 9.81, which put the 500 hPa surface 1.9 m
too low.

`WOOF_HEX_NUMERICS=strict` keeps WPS's file as it is in all three. The receipt's `decode.vapour` and
`decode.heights_from_geopotential` say what was done. Code: `woof/hex/start_vapour.py`, `woof/hex/init_sources.py`.

### Cloud and rain from the source

A start takes the cloud water, cloud ice, rain, snow and graupel its source publishes, and so does every boundary file of
a regional run, so a front brings its cloud and rain in with it. On any physics suite:

| source | what it publishes | |
|---|---|---|
| GFS, GDAS, HRRR, RRFS | all five, by level | taken as published |
| GEFS | cloud water, by level | taken as published |
| ERA5 | cloud water and ice by level; rain and snow too in the Climate Data Store's files, not in Google's archive | taken as published |
| ECMWF open data, 0.25 and 0.1 degree | cloud water, cloud ice and rain of the whole column, and the cloud cover | placed in levels, below |
| ICON | cloud water, cloud ice, rain and snow of the whole column, and the total cover | placed in levels, below |

ECMWF's column holds one cloud amount (`tcw` less `tcwv`) up to the 20 October 2026 12Z run; from then on cloud water
(`tclw`), cloud ice (`tciw`) and rain (`tcrw`) are apart. Its total cover (`tcc`) begins with the 20 November 2025 12Z run
and the cover by height (`lcc`, `mcc`, `hcc`) with the 20 October 2026 12Z run. A column amount goes into levels like this:

- a cell gets cloud where the cover is at least a half; where the source publishes no cover, where the column holds at
  least 0.05 kg/m2 of cloud;
- the cloud goes into the moistest layers that are at least 80 % saturated, above the lowest 200 m; where the cover is
  published by height, the low, middle and high band are each taken by themselves;
- a layer takes the more the moister it is and the more vapour it can hold (by the square root of its saturation mixing
  ratio), so a layer at -40 C takes much less than one at 5 C. Put to GFS's column amounts on four dates, whole globe,
  this gives the cloud a mean height of 656 to 661 hPa where GFS's own cloud by level has 652 to 669. Up to 0.7.13 the
  humidity alone decided, which gave 580 hPa and twice the ice above 400 hPa;
- those layers are brought to saturation, and the pressure stays as it was. No layer takes more than 0.5 g/kg;
- rain falls through the layers warmer than freezing below the cloud, snow through the colder ones.

A source or an old file with none of these fields starts with a clear sky. The init receipt's `column_cloud` says what
was read and how many cells got cloud; the boundary receipt has the same for each time. `--first-guess-hydrometeors no`
(on the init and on `lbc`; a series follows its start's choice), `WOOF_HEX_SOURCE_CLOUD=off` and strict numerics leave
the cloud out.

### The first hours of rain at 3 km from a coarse start

GFS has cloud and rain, and a start takes them, but not storms of 3 km size. A 3 km region from GFS needs about six hours to make its
own, and has too little rain until then. A start from HRRR carries HRRR's storms and rains from the first hour. Two storm days, 3 km,
225 km radius, `convection_permitting`, the same cells for all, mean rain in mm:

| Hours | Start | Radar (MRMS) | HRRR | from `gfs` | from `hrrr` |
|---|---|---|---|---|---|
| 0 to 6 | 21 May 2024 12Z, Iowa | 6.3 | 4.8 | 2.4 | 4.5 |
| 6 to 12 | | 6.7 | 6.4 | 6.0 | 5.9 |
| 0 to 6 | 22 June 2024 00Z, Minnesota and Iowa | 13.8 | 12.9 | 7.2 | 12.1 |
| 6 to 12 | | 5.8 | 7.6 | 7.3 | 7.9 |

Inside HRRR's area `--source hrrr` is the better start for the first six hours. Where only a global model covers the region,
start it six hours or more before the hours that matter. Start and edges came from the same model in each run.

### What a forecast says about its start

A forecast prints what its start was made with, one line each, beginning `START SETTING`: whose soils the soil water comes
from and the RUC soil step, the snow depth and the mean density, the source's cloud, and whether the start kept its 2 m
temperature for hour 0. Each names who chose it: the default, a variable by its name, or strict numerics. The lines are
read from the receipt beside the start; a start without one is said to have none.

### HRRR's level heights

HRRR's native file publishes a height for each level that is not the height of the pressure it publishes for that
level: the lowest is given at 10.7 m above ground where its pressure sits at 8.6 m, and levels aloft are up to 100 m
out (2024-05-21 12Z). A start takes the lowest level's pressure at its published height and integrates upward from
there, so its surface pressure came out 0.4 hPa too high on average and the air at 6 km 0.18 K too warm. Under fast
numerics the intermediate now carries heights integrated from HRRR's own surface pressure, terrain, level pressures,
temperature, vapour and condensate (the averages become -0.02 hPa and 0.03 K), for the start and its boundaries alike.
Strict numerics keeps the published heights. `level_heights` in the intermediate's receipt says which were written.
It needs the projected MET entry of gpuwm 3.1.0 or later.

### HRRR's land

A start of `regional` or `country` from HRRR on a RUC suite (`hrrrv5`, the RRFS suites) takes HRRR's own land of that
hour: its soil at nine levels, skin temperature and snow through the intermediate, and from its `wrfsfc` file its green
cover, canopy water, snow water and snow depth, in place of the monthly table's green cover and a dry canopy. The blend
rows (`hrrr-gfs`) do the same. `WOOF_HEX_HRRR_SURFACE=table` keeps the monthly table and a dry canopy; `rrfs` takes the
land from RRFS instead. The init receipt's `hrrr_surface` gives the means before and after. If HRRR's file cannot be read
the start keeps the table and says so (`FALLBACK`). `WOOF_HEX_SNOW_DEPTH=mpas` holds here too: HRRR's snow water then
lies at 200 kg/m3.

Days of 2026 from HRRR at 12Z, `hrrrv5` with transpiration by leaf area, 3 km, 12 hours; mean absolute error of the
daytime station reports, the monthly table against HRRR's land:

| Day | Stations | Green cover, table / HRRR | 2 m temperature | 2 m dew point | 10 m wind |
|---|---|---|---|---|---|
| Ohio, 22 April | 100 | 47.5 / 47.0 % | 1.33 / 1.30 C | 2.02 / 1.93 C | 1.33 / 1.32 m/s |
| Iowa, 28 July | 74 | 71.0 / 94.3 % | 1.28 / 1.24 C | 2.13 / 2.12 C | 1.11 / 1.10 m/s |
| Illinois, 8 October | 80 | 42.2 / 47.2 % | 1.17 / 1.22 C | 2.18 / 2.20 C | 0.94 / 0.95 m/s |

The October day is the one where HRRR's land did not help: the run was already 1 C too cool by day, and with HRRR's
land its 10 city stations came out cooler and moister still (2 m temperature miss 1.30 against 1.10 C by day).

On the pinned transpiration of RUC (`WOOF_HEX_RUC_TRANSPIRATION=ruclsm`) the Iowa day came out slightly worse with
HRRR's cover (2 m temperature 2.67 against 2.60 C, dew point 3.67 against 3.51, at 15, 18, 21 and 00Z), and the carry
was off by default until transpiration followed the leaf area.

### Frozen soil of HRRR, RRFS and RAP

Where the soil of HRRR, RRFS or RAP is frozen it is too cold. Against 114 stations of the US Climate Reference Network on 45
winter days, at 00 and 12 UTC, HRRR's frozen soil stood 5 to 6 C below the station's at 5, 10 and 20 cm, with and without
snow, RAP's 4 to 5 C; soil above freezing was right to 0.4 C on average (3 to 3.5 C rms). A start
keeps the source's soil.

`WOOF_HEX_FROZEN_SOIL=repaired` (experimental, off by default) brings frozen soil nearer to 0 C at the start. A fifth of what
lies below 0 C stays, and no level gets warmer than the surface plus 0.5 C for each centimetre of depth. HRRR's error at 5, 10,
20 and 50 cm falls from 7.2, 7.1, 6.6 and 5.8 to 6.7, 6.0, 4.5 and 2.3 C.

- In woof with the default heat step the 2 m temperature error on one frozen day without snow (Kansas, 15 December 2025, 3 km, 30 h,
  2,198 airport reports) falls from 1.89 to 1.76 C rms. On a calm night in the Midwest (16 December 2026, 1,298 reports: 1.26 and
  1.25 C), over snow in New York (3 February 2026, 97 reports: mean absolute error 2.65 and 2.69 C) and in Colorado (20 December
  2026, hour 6, 46 airports: 2.67 and 2.69 C) it makes no difference to speak of.
- The next forecasts ran with `WOOF_HEX_RUC_HEAT=whole` (woof: `GPUWM_RUC_HEAT_BOOKS=1`), which is off by default.
  On one frozen day without snow (Kansas, 15 December 2025, 3 km, 30 h, 43 stations) the 2 m temperature error of
  2.19 C fell by about 0.1 C, by day and by night. So did the default WOOF-ArWen suite's (2.03 C); with snow on the ground it did not:
  2.36 to 2.39 C over 30 h in Illinois on 27 January 2026, no change beyond 0.05 C over 6 h in Colorado on 20 December 2026. In New York, under 45 cm of snow on 3 February 2026, hex's
  2 m temperature error grew by 0.01 to 0.06 C at hours 3, 6, 9 and 12 (24 airports). Without the 0.5 C limit the soil is nearer to the
  stations and hex's first night is 1.5 C too warm.
- The first level (the surface in RUC, 5 cm in Noah and Noah-MP), soil at or above 0 C, water, sea ice, land ice and
  everything outside 21-53 N, 134-61 W stay as published. There are no stations below 1 m: the deeper levels take the same
  factor by assumption.
- The start states no ice in the soil; the land model splits the water by the repaired temperature in its first step.
- The rows are woof's (`soil_temperature_repairs` in its `land-state.v1.json`), one per source. For RUC the levels are
  those of a woof start. For Noah and Noah-MP woof repairs the source's levels and then forms the layers, hex repairs the
  finished layers, and the first (5 cm) stays: from HRRR's soil in New York it is -4.8 C as published, -3.6 in woof and -4.8 in
  hex, and the next (25 cm) -3.7, -0.6 and -0.3. Beside a woof without the table the soil stays as published and the receipt's `frozen_soil` says so.

Strict numerics keep the source's soil. tests/test_frozen_soil.py.

## Blended starts

A blend row names a regional analysis for inside its map and a global row for
everywhere else, with a smooth edge (`blend.taper_km`): `rrfs-gfs` (RRFS v1
inside) and `hrrr-gfs` (HRRR inside, with HRRR's own soil). On a globe or a
zoom globe the door builds the outside init itself. On a limited-area mesh
(conus3km) the init and its boundaries come from the regional or deck
producer, so give that init as the outside half:

```sh
woof hex init-source --source hrrr-gfs --cycle 2022-03-05T15 --out-dir BLEND \
  --grid conus3km.grid.nc --static conus3km.static.nc --physics-suite hrrrv5 \
  --outside-init DECK/init/init.nc
```

A region's own source, when none is named: HRRR where HRRR's grid holds the whole region; HRRR inside its grid and GFS
outside it (`hrrr-gfs`) where only the region's edges leave the grid, at 00, 06, 12 or 18 UTC; else GFS (a start hour between
GFS cycles is the newest cycle's forecast for that hour). Its edges come from the source it starts from for as long as
that cycle runs, and from GFS past it: a 24-hour region from the 15Z HRRR, whose cycle ends at 18 hours, takes GFS edges.
`--boundary-source` and `--boundary-cycle` name another. For a blend named by `--source`, `--boundary-cycle` is also the run its
outside half starts from, so HRRR can start inside GFS or GEFS at any hour: `--source hrrr-gfs --cycle 2026-12-22T21
--boundary-cycle 2026-12-22T18` takes the 3-hour forecast of the 18Z GFS outside HRRR and at the edges.

It is also how a start at an hour with no GFS analysis gets its outside half:
HRRR is hourly, GFS six-hourly, so the deck builds its init from the last GFS
cycle's forecast (for 15Z, 12Z f003) and the blend takes that init.

The door refuses an `--outside-init` valid at another hour than the start.

A zoom globe whose `mesh-plan --run` names no `--source` takes the automatic start: the first blend row whose
inside map holds the refined core (its finest region and that region's transition) and whose two halves post the
cycle (`--boundary-cycle` for the outside half), else that row's global row alone (`gfs`). The door prints
`SOURCE <row> (automatic: ...)` with the reason, writes `source_choice` in the receipt, and runs the blend with
`--blend-fallback outside`, so a failed inside half still starts the run from the global row and says so. A named
`--source` wins. Rows over an ensemble are never chosen automatically.

Snow, graupel, ice and the drop and crystal numbers that only the inside half holds (GEFS posts cloud water alone) come in at
the weight of every other field, against none outside; the receipt lists them with their largest value as `cloud_only_inside`.

Two winds mixed with a weight that slopes blow air together where neither half does. The blend takes that out: one small
wind change, the same at every height under the inside source's lid, without turning and eased in over the outer rim of the
seam (weight under 0.1), gives each column of the seam the
gain of air its two halves have, in the blend's shares. It touches only edges whose two cells have weight; everything outside keeps the
outside's bytes. `seam_wind` in the receipt has the false flow before and after (hPa an hour) and the size of the change.

Members through a blend (experimental, opt-in): `refs-gfs` (one REFS member inside, GFS outside, 400 km taper),
`refs-gefs` (a REFS member inside, a GEFS member outside) and `hrrr-gefs` (HRRR inside, a GEFS member outside, 300 km
taper, 15-20 km lid taper). `--member N` names the inside row's member (REFS 1..5), `--outside-member N` the outside
row's (GEFS 0..30, 0 the control); each is checked against its own row before the mesh, and a half that is an
ensemble must be given its member. `regional` and `country` read the same two words; `regional` also takes a lone
GEFS member of `hrrr-gefs` as `--member`. A REFS member takes the deterministic RRFS's cloud and precipitation
(`--start-condensate source` starts it dry, as published) and `--source-cache DIR` shares the companion's files between
members of one cycle. The receipt's `member` is `{"inside": N, "outside": M}`.

```sh
woof hex mesh-plan --global-mesh --generate --run --point 35.5,-97.5 --radius-km 150 --fine-dx-m 3000 \
  --background-km 96 --source refs-gfs --member 3 --cycle 2026-12-10T06 --boundary-cycle 2026-12-10T00 \
  --hours 6 --physics-suite hrrrv5 --card 32gb --out-dir RUN
woof hex mesh-plan ... --source hrrr-gefs --outside-member 5 ...
```

With `--outside-init` the outside half is the caller's file, so one GFS init serves every REFS member of a cycle; its
`ugwp_oro_data.nc` (hrrrv5's GSL drag statistics) is linked beside each blended start.

Which box the blend cuts by: the inside source's map is a Lambert grid, not a lat-lon box, and the cut is a lat-lon
box inside it. The door takes the region the start is for (a limited-area mesh's interior, a zoom globe's refined
core, or `--blend-core LAT,LON,KM`), fits a box to it inside the map, plans that cut and the cut by the largest box
over the whole map (25.0-49.65 N, 123.1-71.9 W for RRFS and HRRR) on the mesh, and takes the one that gives the
region more of the inside source; a uniform globe takes the whole-map box. It prints the two weights and the
region's share (`blend-start: rrfs share of the limited-area interior: ...`; `region_share` in the receipt). The
whole-map box's west side runs at 123.1 W, so a start over Washington and Oregon cut by it had the coast, Puget
Sound and the Willamette valley outside the cut. Measured on a 3 km regional mesh at 45.6 N 120.6 W
(`woof hex regional --point 45.6,-120.6 --fine-dx-m 3000 --radius-km 480 --background-km 12 --source rrfs-gfs`,
RRFS 2026-12-08 12Z): the whole-map cut gave 7.0 % of the interior's area by weight and 0 at Portland, Salem,
Eugene and the coast; the fitted cut (west side at 125.6 W) gives 11.3 %, Portland 0.61, Salem and Eugene 0.51,
Astoria 0.27. Seattle stays near 0: RRFS's map ends near 50 N there and the taper is 400 km. In the middle of CONUS
the whole-map box already gives the region as much weight and is kept, so those starts are unchanged.

How large a region a blend needs: the inside analysis has full weight only where a cell lies more than the taper
(300 km for `hrrr-gfs`) inside the cut, and the outer rings keep the outside init untouched so the start agrees
with its boundaries. The door prints the three counts. Measured with `hrrr-gfs` on two caps round 36N 96W built by
`woof hex country --source gfs` (2026-11-15 12Z, the hrrrv5 suite): a 350 km radius gave no cell at full HRRR
weight (16,353 in the taper, 11,971 GFS alone); a 700 km radius gave 1,908 at full weight, 14,718 in the taper and
11,837 GFS alone, and a 3-hour forecast from it ran with the region's own boundaries. `woof hex regional` and
`woof hex country` take a blend row as a region's `--source` and run both steps: the outside row gives the start and the
edges, and the inside row is laid over that start.
The HRRR half is cut from the outside init's own vertical grid, so the two
halves share every level, and the blend writes `BLEND/init.nc` without
touching the given file.

What the blend costs (0.7.4): the outside init is cut once (the static and the vertical cut are the same file, so the
second is a hard link); the cut maps the parent rather than reading it whole and copies on every core in batches whose
buffers stay under `RW_MPAS_CULL_BUFFER_GIB` (default 8); on a classic-format init (every init hex writes) the blend
reads and writes only the cut's cells, on threads, beside a parallel copy of the outside init. On NOAA conus3km
(2,341,818 cells, a 32.4 GB start, 12 threads) the whole blend stage took 444 s and 33 GiB of private memory, against
1,055 s and 37 GiB in 0.7.1; the blended file is the same bytes. A netCDF-4 init takes the 0.7.1 route.

## Generated Earth-2 forecasts

The Earth-2 extension lists each model's output channels, pressure levels,
units, transforms, explicit exclusions, source licences and pinned weights
revision. There are no model adapter modules. Generation uses the engine's
shared Earth2Studio runner. Its existing Rust composition profiles read the
forecast and physical surface/soil donor, then export WPS intermediate.
The export's actual atmospheric and soil level counts drive hex initialization.
The installed model contract and Rust mapping are checked before inference.

```sh
woof hex global --row global-120km --source earth2-fcn3 \
  --cycle 2024-10-08T06 --hours 24 --work-dir earth2-global
woof hex s2s --row global-120km --source earth2-fcn3 \
  --cycle 2024-10-08T06 --days 30 --members 2 --lagged 0,6 \
  --work-dir earth2-s2s
```

`--cycle` names the hex initialization time. The model starts one forecast
step earlier, so even source lead zero consumes a positive-lead forecast.
For a lagged S2S member, the requested source lead is added to that step;
all members retain the common hex valid time. The inference receipt records
both clocks. Surface and soil fields come from the physical donor at the
inference cycle, broadcast in time by the shared engine composition.

FCN3 and SFNO weights are Apache-2.0; Aurora weights are MIT; WeatherNext 2's
are CC BY 4.0, which allows sale with its credit, so its rows carry an
`attribution` that every start receipt repeats. These are the default rows,
with licence links in the table. Other verified weight grants
require `--accept-licence 'EXACT NAME'` on the global, S2S or init-source door.
Rows without a weight grant or a compatible global pressure-column contract
refuse with the concrete missing requirement. A research opt-in does not
override those refusals.

Install the engine's Earth2Studio environment and set `WOOF_EARTH2_PYTHON`
to its interpreter. The shared runner checks its pinned Earth2Studio version;
model-specific runtime dependencies remain the engine's responsibility.
Inference and Rust composition use 14 workers by default. `RAYON_NUM_THREADS`
or `init-source --jobs` sets another budget. On Linux the inference child
inherits a bounded CPU affinity, which the engine uses to size Torch and BLAS
pools; the caller's affinity is restored even when inference fails.
The initialization receipt includes the extension digest, inference receipt,
channel bindings, Rust export command and effective first-guess counts.

For ARCO surface donors, `generation.global_donor` declares an explicit
360-degree native request. It bypasses the corner-string dateline heuristic;
Rust acquires only the surface and soil fields needed by composition.
Rerunning the same work directory reuses the generated forecast only when
its model contract, clocks, member, checkpoint revision and every output's
size and SHA256 match the saved runner receipt. A mismatch refuses before
inference instead of overwriting a forecast of different provenance.

### One forecast, many starts: `--earth2-input`

A forecast already made on a card starts hex with no second inference. Name the folder
`woof fetch --source earth2-<model>` wrote (its `earth2-run.json`, global, any members and
length) on any door:

```sh
woof fetch --source earth2-weathernext2 --cycle 2026-12-08T00 --hours 240 \
  --member 0,1,2,3 --out wn2-0p25
woof hex mesh-plan --global-mesh --point 44.92,-122.20 --background-km 96 \
  --fine-dx-m 3000 --radius-km 400 --card 96gb --generate --run --source earth2-weathernext2 \
  --cycle 2026-12-08T06 --hours 24 --earth2-input wn2-0p25 \
  --physics-suite hrrrv5 --out-dir wn2-zoom
woof hex regional --source earth2-weathernext2 --cycle 2026-12-08T06 --hours 24 \
  --earth2-input wn2-0p25 ...
woof hex mesh-plan ... --members 0-3 --earth2-input wn2-0p25  # hex member k from model member k
```

`--card` names a measured card key (`docs/global-vr.md`); a global mesh is priced on it before it runs.
`--members` names the members (`0-3`, `0,1`), not a count.
`--cycle` is still the hex start; the folder must hold the inference cycle one model step
earlier, the member, and every hour the run reads. The engine's own reuse check admits it by
model row, initial-condition source, inference cycle, member, hours and each frame's SHA-256.
A folder that does not hold the start is refused with what it holds against what the start
needs; it never falls back to a new inference. A published row refuses the flag.

Without the flag, a region (`regional`, `country`) from a generated row makes one forecast
through its last boundary hour, and every hour reads it: before, each boundary hour ran an
inference of its own, several at once on one card. Every start receipt names the generated
member and its noise seed (`source_member`).

A generated row may declare an `upper_air_donor`, as a published row does: its levels are
appended above the model's top after the Rust export, at the model's own issue time. A ladder
that stops at 50 hPa then starts the suites whose producer will not extrapolate above the
first guess (hrrrv5 and the RRFS suites).

### WeatherNext 2

Google DeepMind's WeatherNext 2 is five rows: `earth2-weathernext2` (training run 1,
0.25 degree), `earth2-weathernext2-model2`, `-model3`, `-model4` (runs 2 to 4) and
`earth2-weathernext2-mini` (1 degree). The engine runs them through Hugging Face
transformers from the pinned Hub revision, started from the ECMWF open-data IFS
analysis and the analysis 6 h before it. Member k (0 to 999) draws its own noise from
seed 333 + k, so hex member k of an ensemble is WeatherNext 2 member k, and every
start receipt names both (`source_member`). The model's 13 levels stop at 50 hPa: the
rows take the column above from NCEP GFS 0.25 degree, blended from 100 hPa
(`upper_air_donor`, as `ifs-gfs-top`), so hrrrv5 and the RRFS suites start from them.
Vertical velocity, 100 m wind, SST and 6 h precipitation are not read into the start;
surface and soil come from the IFS analysis at the inference cycle. The model is experimental, a research
model per its own card; a forecast started from it is ours, not Google's or ECMWF's.
Every map of a run started from these rows ends its source line with the rows' `map_credit`
("© Google LLC, © 2026 ECMWF, CC BY 4.0, modified"; "The credit a start asks for", below).
The Cyclones checkpoints the earlier rows named are `earth2-weathernext-cyclones` and
`-cyclones-mini` (ERA5 start, research opt-in).

```sh
woof hex mesh-plan --global-mesh --point 33.0,-91.0 --background-km 96 \
  --fine-dx-m 3000 --radius-km 600 --card 96gb --generate --run \
  --source earth2-weathernext2 --cycle 2026-12-08T06 --hours 24 \
  --physics-suite hrrrv5 --out-dir wn2-zoom
```

## The credit a start asks for

Some start data and some model weights may be used freely if their owner is named where the result is shown: ECMWF open
data, DWD's ICON, ECCC's GEM, ERA5, and the CC BY 4.0 weights (WeatherNext 2, GraphCast, GenCast, AIFS). Each such row
carries the line for a map (`map_credit`) and the whole notice for a receipt (`attribution`). `woof hex` then puts the
line on every picture of the run: the forecast's own maps, soundings and meteograms, ensemble maps, pictures drawn later
by `products` or `render`, sensitivity maps and an edit set's difference maps. The notice is in the start's receipt (`init-source-receipt.json`),
in `forecast-receipt.json` and in an export's `export-receipt.json`, under `source_credit`.

A host that prints its own line sets `WOOF_HEX_SOURCE_CREDIT`; every map then carries that line instead. A start whose
data asks for nothing (GFS, GEFS, HRRR, RRFS) adds nothing. Whoever publishes the exported numbers names the source as
the receipt states it.

| start | line on the map |
|---|---|
| `ifs`, `ifs-0p1`, `ifs-gfs-top`, `ifs-ens`, `aifs`, `aifs-ens` and their `-ifs-soil` rows, `hrrr-ifs` | © 2026 ECMWF, CC BY 4.0, modified |
| `icon`, `icon-eu`, `icon-d2` | Source: Deutscher Wetterdienst, CC BY 4.0, modified |
| `gem-hrdps`, `gem-rdps` | Data Source: Environment and Climate Change Canada |
| `era5`, `era5-cds`, and generated starts from ERA5 whose weights ask for nothing | Contains modified Copernicus C3S information 2026 |
| `gfs-gdex` | NCEP GFS, NSF NCAR GDEX d084001, CC BY 4.0, modified |
| `earth2-weathernext2*` | © Google LLC, © 2026 ECMWF, CC BY 4.0, modified |
| `earth2-graphcast-*`, `earth2-gencast-mini`, `earth2-weathernext-cyclones*` | © Google LLC, CC BY 4.0; Copernicus C3S 2026; modified |
| `earth2-aifs*` | © ECMWF, CC BY 4.0; Copernicus C3S 2026; modified |
