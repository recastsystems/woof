# Radar-display export for AWIPS II (experimental)

`woof export-awips` turns saved forecast history into the fields a forecaster
reads beside live radar: reflectivity, differential reflectivity, specific
differential phase, correlation coefficient, hail size and precipitation type.
It writes CF NetCDF and WMO GRIB2 files, and the small set of AWIPS II
localisation files that tell EDEX what the grid, the model and the parameters
are called.

```console
woof export-awips RUN_DIRECTORY --out radar-display
```

It is experimental and opt-in. Nothing runs it for you, it changes no forecast,
and no other product is different because it exists. The files were read back
with ecCodes, GDAL, netCDF-C and HDF5; they have not been loaded into an AWIPS II
installation by the WOOF authors.

The values are simulated from a forecast. There is no radar in them: no beam
broadening, no attenuation, no ground clutter, no noise and no range limit.
Every value is what a radar looking horizontally at the model cell would
measure from the cell alone. For simulated scans from a radar site, with a beam
and attenuation, use [`woof simulated-radar`](simulated-radar.md).

## What it writes

One `<NAME>-radar_dNN_<time>.grib2` and one `.nc` per history frame, each with
the same planes, plus `manifest.json` (every field, level, code, omission,
file hash and timing) and `awips2-localization/`.

| Field (`--fields`) | GRIB2 | Units | Written to | What it is |
| --- | --- | --- | --- | --- |
| `reflectivity` | 0.16.4 | dBZ | 0.01 | the history's `REFL_10CM`, interpolated in mm6 m-3 |
| `zdr` | 0.16.220 (WOOF) | dB | 0.01 | differential reflectivity |
| `kdp` | 0.16.221 (WOOF) | degree km-1 | 0.001 | specific differential phase, one way |
| `rhohv` | 0.16.222 (WOOF) | 1 | 0.0001 | co-polar correlation coefficient |
| `hail_diameter` | 0.1.171 | m | 0.0001 | largest hailstone of the cell's size distribution |
| `hydrometeor_type` | 0.1.19 | code table 4.201 | 1 | dominant type in the cell |
| `composite_reflectivity` | 0.16.5 | dBZ | 0.01 | column maximum |
| `precipitation_type` | 0.1.19 | code table 4.201 | 1 | type at the ground |
| `categorical_rain`, `categorical_freezing_rain`, `categorical_ice_pellets`, `categorical_snow` | 0.1.33 to 0.1.36 | 0 or 1 | 1 | the flags the precipitation-type map draws |
| `mesh` | 0.16.223 (WOOF) | mm | 0.1 | maximum estimated size of hail from reflectivity |
| `shi` | 0.16.224 (WOOF) | J m-1 s-1 | 0.1 | severe hail index |
| `posh` | 0.16.225 (WOOF) | % | 0.1 | probability of severe hail |
| `hail_diameter_column` | 0.1.171 | m | 0.0001 | column maximum of `hail_diameter` |
| `hailcast_diameter` | 0.1.31 | m | 0.0001 | HAILCAST maximum at the ground since the previous history frame |
| `hail_psd_ground`, `hail_psd_column` | 0.1.171 | m | 0.0001 | the forecast's own size-distribution hail maximum since the previous frame |

The first six are volumes; the rest are planes. `woof export-awips --list`
prints the catalog.

### Parameter numbers

A field takes the WMO code where WMO has one (code table 4.2 and 4.201 of the
[WMO GRIB2 tables](https://github.com/wmo-im/GRIB2)). WMO defines no
differential reflectivity, specific differential phase, correlation
coefficient, severe hail index, probability of severe hail or radar hail size.
NSSL numbers several of them in its
[MRMS product table](https://github.com/NOAA-National-Severe-Storms-Laboratory/mrms-support)
(discipline 209, centre 161), but those codes mean an observed NSSL mosaic, and
a forecast written under them would be labelled as one. These six therefore use
WOOF's own local entries: discipline 0, category 16 (forecast radar imagery),
numbers 220 to 225, local table 1.

Every message is written under originating centre 255 (missing) and generating
process 254, so one AWIPS II model entry names them all and no file claims to
come from another centre. A decoder without the table shows the six local
fields as unknown parameters with the right numbers and levels.

### Levels

| Option | Default | GRIB2 surface | NetCDF dimension |
| --- | --- | --- | --- |
| `--heights-msl M,M,...` | `mrms`: the 33 heights of the MRMS volumes, 500 to 19000 m | 102 | `height_msl` |
| `--heights-agl M,M,...` | 1000, 4000 | 103 | `height_agl` |
| `--isotherms C,C,...` | 0, -10, -20 (written as 273.15, 263.15, 253.15 K) | 20 | `isotherm` |
| `--native-levels` | off | 105, counted from the ground | `model_level`, with `height_of_model_level` |

`none` drops a set. A level below the ground or above the model top is missing.
Between the ground and the lowest model level the lowest level's value holds.
An isotherm is the highest level at that temperature, the melting level a radar
sees above an inversion.

Reflectivity is interpolated as mm6 m-3, and the polarimetric fields from the
additive moments they are ratios of, so a strong cell is not averaged with
empty air as an equal. Hail diameter and type are the nearest model level's.

### Missing and no echo

No echo is -35 dBZ, the floor the model's own reflectivity has. The three
polarimetric fields are missing where reflectivity is below `--min-dbz`
(default 0 dBZ). Missing is a bitmap in GRIB2 and `_FillValue` in NetCDF. A
level that is missing everywhere is left out of the GRIB2 file, because some
decoders give such a message back as zeros; `manifest.json` names those levels.

## Where the numbers come from

The scattering is the simulated radar's. `--operator auto` takes:

| Operator | Microphysics | What it does |
| --- | --- | --- |
| `finite-particle` | Thompson 8 and 28, Milbrandt-Yau 9, NSSL 18, P3 50 to 53 | T-matrix tables integrated over the scheme's own particle size distributions |
| `bulk` | the other schemes the S-band bulk operator represents (Lin, WSM6, WDM6, Morrison, Thompson graupel-hail and more) | a Rayleigh approximation of particle shape and melting, S band only |

P3 has one ice, from crystals to hail. Its unrimed share scatters as crystals
and its rimed share as graupel, or hail from 5 mm up. Two-category P3 (52)
scatters each category by itself, and three-moment P3 (53) takes the width of
its ice distribution from the predicted sixth moment.
The tables start at 25 kg m-3. P3's lighter flakes are scaled from that row by
their density; another scheme's scatter as 25 kg m-3, and `manifest.json` gives
the largest share of such ice in a cell (`max_light_ice_mass_fraction`).

`--band C` and `--band X` use the 53.5 mm and 33.3 mm tables and need a
finite-particle scheme. Reflectivity is then the operator's own, because
`REFL_10CM` is an S-band quantity. `--reflectivity operator` does the same at S
band, and so does a history without `REFL_10CM` or with one that is 0 in every
cell, as a scheme that never fills it leaves it. `manifest.json` names the
source.

`hail_diameter` is the size, as solid ice of 900 kg m-3, of the particle with
0.0005 larger ones per cubic metre, the threshold of the forecast's own hail
diagnostic ([HAIL-DIAMETER.md](public/HAIL-DIAMETER.md)). It is 0 below 5 mm,
the smallest size called hail. P3 ice counts only where at least half of it is
rime; that half is a stated choice. `mesh`, `shi` and `posh` follow Witt et al.
(1998, Weather and Forecasting 13, 286-303) with the column's own 0 C and -20 C
heights.

## What is refused

A field this forecast cannot give is listed with its reason, in the output and
in `manifest.json`, and the rest is written. A field named in `--fields` that
cannot be given stops the export (exit 2) with the same reason. Examples:

- `hail_diameter` from Thompson or any bulk-operator scheme: no predicted hail
  size distribution.
- `hail_psd_ground` and `hail_psd_column` from P3: the forecast's
  size-distribution hail diagnostic does not cover it, and the zeros a history
  can carry under those names do not mean no hail. `hail_diameter` and
  `hailcast_diameter` do cover P3.
- a maximum since the previous frame, when that frame is not among the inputs:
  pass the whole run folder, and choose frames with `--times`.
- C or X band from a scheme without a size-distribution closure.
- `zdr`, `kdp`, `rhohv` and `hail_diameter` from a history whose microphysics
  neither operator represents (for example ISHMAEL, 55) or that lacks the
  scheme's number or rime fields. Its own `REFL_10CM`, and the composite, hail
  index and precipitation type that follow from the model's state, are written.
- the types as well, where nothing tells snow, graupel and hail apart in the
  scheme's ice: ISHMAEL, and P3 without its rime.
- any field from a history that lacks `P`, `PB`, `T`, `PH`, `PHB`, `QVAPOR` or
  `QRAIN`. The `full` history preset, the default, keeps every field named here.
  `severe` drops P3's rime, and NSSL's particle volumes, whose graupel and hail
  then scatter at a fixed density.
- a grid whose projection attributes do not place its own latitudes and
  longitudes.

## Loading it into AWIPS II

1. Copy `awips2-localization/common_static` into the site level of the EDEX
   localisation, `/awips2/edex/data/utility/common_static/site/<SITE>/`. It
   holds a grid coverage, a model entry, two parameter tables and a NetCDF
   product description, in the formats of NSF Unidata's AWIPS manual
   ([Ingest a New Grid](https://unidata.github.io/awips2/edex/new-grid)).
2. Restart ingest: `sudo service edex_camel restart ingestGrib`.
3. Drop a `.grib2` file into `/awips2/edex/data/manual/` to test, or send each
   with `notifyAWIPS2-unidata.py`.

The grid is named `<NAME>_dNN_<nx>x<ny>`; `--model-name` sets `<NAME>`
(default `WOOF`). Load the GRIB2 files or the NetCDF files, not both.

While a forecast runs, repeat the command with `--append`: it writes only the
frames the folder does not hold yet.

```console
woof export-awips RUN_DIRECTORY --out radar-display --append
```

## Hex forecasts

Convert the hex history to a Lambert or latitude-longitude grid first, with
every field, then run the same command on the converted folder:

```console
woof hex export HEX_RUN --window region:36.2,-97.2,380,380 --field-set full --out hex-grid
woof export-awips hex-grid/region --out radar-display
```

A P3 run needs nothing more: the conversion carries P3's rime mass and volume,
which its scattering needs and which name the scheme. A hex history does not
say which other scheme it ran, so name it with `--microphysics`: a WRF number
or the hex name (`mp_wsm6`, `mp_thompson`, `mp_thompson_aerosols`, `mp_nssl2m`,
`mp_tempo`). A name the file contradicts is refused.

## Cost

It runs on the CPU, on every core, and needs no GPU. One frame of a 704 x 704 x
50 grid (3 km, 2,112 km square, storms over 16 % of it) took 7.5 s and 2.9 GB
of memory on 24 threads with the default levels: 229 GRIB2 messages in 43 MB
and a 50 MB NetCDF file.
