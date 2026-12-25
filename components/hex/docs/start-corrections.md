# Repairs of the start

The programs that make a start and its edges, `rw_mpas_init_v831`, `rw_mpas_init` and `rw_mpas_lbc`, are ports of NOAA's and
NCAR's `init_atmosphere`, word for word. Some of that text is wrong for the forecast. The programs of gpuwm 3.1 hold each repair
under a name and run it for a job that names it; hex 0.8 names all of them. `--physics-mode exact` and `--numerics strict` name
none, and the programs then write the bytes they always wrote.

`WOOF_HEX_START_REPAIRS` is `all` (the default), `none`, or the names to take, with commas. The receipt beside the start
says under `start_corrections` what was taken. Edge files take the repairs of the air column that the start beside them took, so
that the two meet. A start made again (`start_again`) keeps the repairs it had. An older program is asked only for what it
has, and the command says which repairs are missing and what stays wrong.

## The start and edge programs

| name | what was wrong | sources it touches | edges |
|---|---|---|---|
| `ground_pressure` | The pressure at the ground was read between the source's levels by a line in its logarithm. The logarithm bends as well, and it came out 0.3 to 0.7 hPa too low on ground 1,600 to 2,900 m high. | isobaric with at most 7 levels at or below 700 hPa: AIFS, IFS, ICON | yes |
| `level_humidity` | Vapour between two such levels was read by a line in height. It falls off as a curve, so the air between was too moist: 7 % at 2 to 3 km. | the same | yes |
| `ground_air` | The lowest layers were made from the source's levels alone, and its own 2 m temperature, 2 m dew point and 10 m wind were not used. Valleys below the source's ground began too warm at dawn. | the same, when it has those fields | yes |
| `level_updraught` | The first `w` had the sign of the wind along the levels reversed: the first map showed air sinking where the wind climbs a hill, and air began to blow through the slopes. A forecast puts it right within minutes. | every source over hills | no |
| `lake_ice_share` | A lake cell that starts frozen had an ice share of 0. Its skin stayed at the start's temperature all run and its snow was dropped. | every source | no |
| `tempo_graupel` | Graupel arrived with a mass and no number and no volume. TEMPO then made all of it 5 mm across in its first step, and the echo of storms rose at once. The start gives it the number and volume TEMPO itself takes for that mass. | suites with TEMPO (`hrrrv5`, `rrfs_*`), sources with graupel | yes |
| `ice_number` | Cloud ice arrived with a mass and no number, and every crystal was taken as 0.1 mm wide. Thompson and TEMPO count that as snow, and the thin high cloud of the start was gone within the hour. | sources with cloud ice by mass alone: GFS, HRRR over Alaska | yes |

A source with more levels near the ground than that (GFS, GEFS, ERA5, ICON-EU) and every source on its own model levels (HRRR,
RRFS, RAP) keeps its pressure, vapour and lowest layers bit for bit.

### The rules in words

- `ground_pressure`: between two levels the pressure follows the weight of the air there and not a line. In the layer that holds the
  source's ground, the source's own ground pressure says how much of that bend is there, from none to all of it. The ground is never
  a point of its own: some files give the pressure of one ground and the height of another, up to 60 m apart, which would be 6 hPa.
- `level_humidity`: between two levels the relative humidity runs along a line, and the vapour is what that air then holds.
- `ground_air`: the difference between the source's 2 m air and what its levels say at that height is laid on the lowest
  layers of the cell, along the cell's own ground, and fades by two thirds every 40 to 60 m going up. Air colder than the levels say, and the
  wind, count less on a hill above the source's ground, and the 10 m wind is used only where the two grounds lie within 200 m.
- `ice_number`: a crystal is as wide as HRRR's own are at that temperature, 0.028 mm at -66 C and colder to 0.060 mm at -20 C and
  warmer. HRRR's files over the United States hold their number: on four days between December 2021 and August 2026 their medians lie
  between 13 micrometres under this line (in the coldest cirrus) and 6 over it. A number the source gives is kept.
- `level_updraught`: `w` is that of air which stays on the model's levels, so that none passes through them at hour 0.

## Ice

**Small lakes.** A lake the source does not resolve was ice when the ground beside it was colder than 271.4 K at that hour: a cold
night froze every lake and a mild afternoon thawed them. A start now asks NOAA's daily snow and ice map (IMS, 4 km,
northern hemisphere, 0.4 MB) for the lake nearest to each, up to 200 km away. Without the map, and in the southern
hemisphere, a lake is frozen where the source's first two soil layers are below freezing on average. AIFS publishes no ice at all, so
the lakes it does hold (Mille Lacs is one of its water points) take the map's word as well, unless a sea or a great lake is nearer;
a source with ice of its own keeps it there. Against the map itself, over
27,219 lake cells on ten days from 28 November 2025 to 20 April 2026, the old rule was right for 65 to 89 in 100 lakes and
the new one without the map for 69 to 93. The receipt's `small_lake_ice` says what was used. `WOOF_HEX_SNOW_MAP=off` leaves
the map out. The Great Lakes keep their own analysis ([init sources](init-sources.md#ice-and-water-of-the-great-lakes)).

HRRR and RRFS have a lake model, and their starts follow the rule WOOF-ArWen starts from (woof's `lake_ice`). A lake under 1,000 km2 keeps the
source's ice or open water. One that the source has below 0 °C without ice, with its skin or the air under -1.75 °C, begins as IMS at 1 km
sees it that day; a lake the source does not hold counts as cold as the air. Without the map a lake is frozen where the
source's own skin is under -1.75 °C, or where the ground round a lake it does not hold is frozen, and one line says so. The skin is that
of the source's nearest point (`LAKESKIN` in the first guess): `SKINTEMP` is a mean of the points round it, on open lake points round
Lake Superior on 10 December 2025 2.7 °C colder than the lake on average and 16 °C at most. Lake cells with ice in three starts at 3 km, and HRRR's lakes that start
the same way in WOOF-ArWen, before and after:

| start | lake cells | with ice before | after | lakes above 0 °C begun as ice, before | after | same in WOOF-ArWen, before | after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Utqiagvik, 20 December 2026, 12 UTC | 162 | 162 | 158 | 4 cells | 0 | 9 of 9 | 9 of 9 |
| Utqiagvik, 14 July 2026, 12 UTC | 168 | 9 | 5 | 0 cells | 0 | 9 of 9 | 9 of 9 |
| south of Lake Superior, 10 December 2025, 14 UTC | 996 | 642 | 643 | 58 cells | 0 | 96 of 105 | 102 of 105 |

**Sea ice from HRRR.** HRRR publishes sea ice as yes or no, and every ice cell began as one closed sheet. Each now takes the
share of the newest GFS analysis at or before the start, which NCEP reads from its daily ice analysis: 96 % on average round Alaska on
20 December 2026, under 90 % for one cell in ten. HRRR still says where there is ice. A cell's skin temperature is the mean of its
ice and its water. 1 MB to fetch, kept in `~/.cache/gpuwm-hex/sea-ice-share`; without a line to NOAA the ice stays whole
and the command says so. `WOOF_HEX_SEA_ICE_SHARE=off` leaves it out. The receipt's line is `sea_ice_share`.

## The plant cover of towns

The satellite's plant cover and leaf area are blank on 64 % of the pixels of towns and 93 % of those of land ice. MPAS-A counts a
blank pixel as bare ground, so a town had a third of its plants. `rw_mpas_static` and the RRFS suites' own static now take the mean of
the pixels that hold a value; a cell with none takes the nearest one within 0.3 degrees. A static that does so says it in the global
attribute `rw_mpas_blank_plants = "left out"`. `--native-subpixels`, and exact mode, count them as MPAS-A does.

The ready statics of the 240, 120, 60 and 30 km globes were made before. The package carries what the repair does to their cells
(`data/published-plant-cover`), and a start is made with it, as with the cells beside 180 degrees
([the global door](global-door.md)). A static of the 15 and 10 km globes that an older version built on your machine is built again
once; where that is not possible it is kept, and the command says so.
