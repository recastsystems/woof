# CF diagnostic fields

`woof render --cf FILE.nc --variable NAME` reads diagnostic fields directly.
It uses the production `rw_wrfbatch` panel renderer and reports the NetCDF
`source` attribute as provenance. There is no WRF conversion or model-state import.
Classic NetCDF and NetCDF-4, CF UTC time, 1-D latitude/longitude axes and matching
2-D coordinates are supported. Latitude may run in either direction. Longitude
rows and their values are normalized and rotated together to the -180..180 seam.

```sh
woof render --cf gust.nc --variable fg10m --valid 2024-05-22T00:00:00Z \
  --bounds=-125,-66,24,50 --overlays stations.json --out renders \
  --receipt renders/gust-receipt.json

woof render --cf precipitation.nc --variable tp --valid 2024-05-22T00:00:00Z \
  --bounds=-125,-66,24,50 --observation MRMS_QPE06H.grib2.gz --out renders

woof render --cf water-vapor.nc --variable tcwv --valid 2024-05-22T00:00:00Z \
  --bounds=-180,-60,0,65 --contour-file probabilities.nc \
  --contours climnet_ar --overlays tracks.json --out renders
```

The equivalent native door is `rw_wrfbatch --cf ... --out-dir renders`.
With no size each panel's canvas is planned from the map it shows, so a wide
extent fills a wide picture with its colour bar underneath. `--size 1200x900`
fixes each panel in the Python CLI; the native door accepts `--width` and
`--height`. `--bounds W,E,S,N` requires ordered longitudes in
-180..180. An omitted extent uses the diagnostic grid's extent, including for
both sides of an observation comparison. Each comparison draws native grids on
the same map extent and ladder and composes the finished PNGs in Rust. It does
not regrid observations to the coarser model or compute verification scores.
Outputs follow `cf-grid/product/valid-day/` under the output directory.

Product identity is data in
`tools/rustwx/crates/rw-wrfbatch/data/cf-products.json`. `--cf-table FILE.json`
loads a replacement table. A row matches an exact variable name first, then
`standard_name`; ambiguous matches fail. A new variable is a new row. Rows carry
the product/title, production recipe, display units, explicit unit factors,
default input units and optional contour threshold and observation product.
A row may carry its own `scale` (`levels`, one RGB `colors` entry per interval,
and optional `mask_below` in display units: values under it are left blank
instead of drawn in the first colour, so a dry precipitation window is a blank map).
A row may instead give only `levels`, two or more increasing edges, and take its
colours from the blue to red ladder. A row with its own edges, either way, is drawn
in classes: one colour per class on the map, the same colours in equal bands on the
bar, and a label at every edge. A value exactly on an edge belongs to the class above
it. `class_standard` names whose classes they are and is written in the
subtitle; `class_names` names each class, lowest first, and is written on the bar
beside the edges when every name fits. To draw another agency's classes, copy the
packaged table, put that agency's edges, its name and its class names in the row, and
pass the file with `--cf-table`:

```json
{"names":["fwi_fwi"],"standard_names":[],"product":"fwi_fwi","title":"Fire Weather Index",
 "default_units":"1","display_units":"1","unit_factors":{"1":1.0},
 "class_standard":"My agency's classes","class_names":["low","moderate","high"],"levels":[0,10,20,100]}
```

`"land_only":true` leaves open water blank when the file carries a land mask: a
variable with the standard name `land_binary_mask` or `land_area_fraction`, or named
`LANDMASK`, `land_sea_mask` or `lsm`, where under half land is water. Without one the
map is drawn everywhere and one line says so. `python -m woof.fire_danger_state`
writes one: `spinup` fetches ERA5's, and `run` keeps its inputs' own. `"title_first":true` writes the
product's name before the file's `source`. The packaged fire rows set both, and are
drawn in classes:

| Rows | Edges |
|---|---|
| FFMC, DMC, DC, ISI, BUI, FWI | the fire danger classes of the European Forest Fire Information System (EFFIS), low to very extreme: https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/fire-danger-forecast (read 15 Dec 2026). Agencies elsewhere set their own for the same indices |
| KBDI | bands of value, every 100 points from 0 to 800, the index's own range (Keetch and Byram, 1968). The edges 200, 400 and 600 are the stage edges of the Wildland Fire Assessment System's guidance, as drought.gov gives it (https://www.drought.gov/data-maps-tools/keetch-byram-drought-index, read 15 Dec 2026); 100, 300, 500 and 700 only halve those stages |
| NFDRS moistures, GSI, ERC, BI, SC | bands of value, not danger classes (fuel moistures run from dry in red to wet in blue): NFDRS danger is rated against percentiles of each station's own record, so no national edges exist |

A signed difference field takes a zero-centred diverging recipe: `div_bwr` (blue,
white, red) and `div_brbg` (brown, white, teal), and the named rows
`temperature_difference`, `humidity_difference`, `wind_difference` and
`pressure_difference`. Ten bands run from `-half_range` to `+half_range` with zero
exactly between the two white bands; a row may set `half_range`, and without it the
range is fitted to the field (the 99.5th percentile of its magnitude, rounded to a
1, 2, 2.5 or 5 step).
Defaults apply only when the file omits units. Explicit unknown units fail rather
than painting numbers against the wrong ladder. Gust uses the production wind
ladder in knots; QPF and precipitable water use their production inch ladders.
Probability rows use the fraction ladder. Packed CF values are masked before
scale/offset and display conversion. Contours can share the input file or use a
companion at the selected UTC time on exactly the same grid.

An observation may be another CF file (`--observation-variable NAME` overrides
the diagnostic variable name). GRIB2 and gzipped GRIB2 use the existing
`comparison-observations.json` rows and decoder, including the MRMS six-hour
MultiSensor QPE Pass2 row. The decoded message identity and valid time must match.

`--overlays` retains the standard geographic overlay JSON fields. It also accepts
CSV sources in the CF door. Paths are relative to the overlay JSON:

```json
{
  "csv_points": [{
    "paths": ["stations-a.csv", "stations-b.csv"],
    "units": "kt",
    "value_columns": ["gust", "peak_wind_gust"],
    "time_column": "valid",
    "start": "2024-05-21T18:00:00Z",
    "end": "2024-05-22T00:00:00Z"
  }],
  "csv_tracks": ["tracks.csv"]
}
```

A point CSV has `station,lat,lon,value` by default. `path` accepts one file;
`paths` merges several before reducing the window to a maximum per station.
Configured value columns are combined by maximum; missing and negative gust
values are omitted. Times are UTC, both window endpoints are inclusive, and no
sustained wind is substituted for a missing gust. Marker fills use the panel's
own ladder and black outlines. Track CSV columns are
`path,step,valid_time,tclat,tclon`; later points are excluded, and missing fixes,
step gaps and date-line jumps split polylines. Other columns are ignored.
