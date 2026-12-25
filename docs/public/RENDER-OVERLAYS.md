# Map overlays, value ranges and colour ladders (`woof render`)

This page covers four options of the Rust map renderer:

- `--overlays FILE.json` draws lines, markers, labels, range rings and CSV
  tables of points (cities, storm reports) on every map.
- `--range PRODUCT=LOW:HIGH[:STEP]` draws one product on a fixed value range.
- `--ladder PRODUCT=NAME|FILE` draws one product with your own colours.
- `--theme FILE.json` can hold the same ranges and ladders, so a set of maps
  shares one look.

None of them changes a map you did not ask to change. With none of them
given, the renderer draws exactly what it drew before.

## Example: match a reference figure

The reference figure shows reflectivity 1 km above ground on a 5 to 75 dBZ
bar, five cities, and tornado reports as red triangles.

```bash
woof render wrfout_d03_2012-03-02_22_00_00 \
  --products 1km_reflectivity \
  --ladder 1km_reflectivity=nws-reflectivity \
  --overlays kentucky.json \
  --out maps
```

`kentucky.json`:

```json
{
  "labels": [
    {"lat": 38.04, "lon": -84.50, "text": "Lexington", "size": 2.0, "bold": true},
    {"lat": 38.25, "lon": -85.76, "text": "Louisville", "size": 2.0, "bold": true}
  ],
  "tables": [
    {"csv": "120302_rpts_torn.csv",
     "marker": {"shape": "triangle", "color": "#000000", "fill": "#ff0000",
                "radius_px": 9, "width_px": 2}},
    {"csv": "cities.csv", "label_column": "name",
     "label": {"size": 2.0, "bold": true}}
  ]
}
```

`cities.csv` (any CSV with a header row works):

```text
name,lat,lon
Jackson,37.55,-83.38
Huntington,38.42,-82.45
Cincinnati,39.10,-84.51
```

`120302_rpts_torn.csv` is a storm-report file as the Storm Prediction Center
publishes it (`Time,F_Scale,Location,County,State,Lat,Lon,Comments`). The
renderer finds the `Lat` and `Lon` columns by name.

## Ranges

`--range PRODUCT=LOW:HIGH` sets the ends of the product's colour bar. Each
value keeps the colour the product's own bar gives it, so 40 dBZ is the same
colour on both bars. A value past the ends of the product's own bar takes its
end colour.

`--range PRODUCT=LOW:HIGH:STEP` also puts a band edge every STEP, for example
`1km_reflectivity=5:75:5`.

Values below LOW stay clear when the product leaves low values clear
(reflectivity does).

## Ladders

`--ladder PRODUCT=NAME` uses a built-in ladder:

| Name | What it is |
|---|---|
| `nws-reflectivity` | reflectivity, 5 to 75 dBZ in 5 dBZ bands, the US National Weather Service radar colours |
| `gray-reflectivity` | reflectivity, 5 to 75 dBZ in greys, for print |
| `velocity` | radial velocity, -40 to 40 m/s, greens toward the radar and reds away |

`--ladder PRODUCT=FILE` reads your own ladder from a text file:

```text
# value  colour   (the colour fills from this value up to the next row)
5    #04e9e7
10   #019ff4
15   #0300f4
20   #02fd02
75                (the last row gives only the top of the bar)
```

- One row per line: a value, then a colour (`#rrggbb` or `#rrggbbaa`).
- Values must rise from row to row.
- The last row has a value and no colour: the top of the bar.
- `#` followed by anything other than a colour starts a comment.
- Commas, tabs and spaces all work as separators.

Give `--range` and `--ladder` for the same product to spread the ladder's
colours over the range.

PRODUCT is the name you give `--products` (`1km_reflectivity`,
`composite_reflectivity`, `var:REFL_10CM_1KM`, ...). Repeat either option for
more products.

### In a theme file

```json
{"colormaps": {"ranges":  {"1km_reflectivity": [5, 75, 5]},
               "ladders": {"composite_reflectivity": "nws-reflectivity"}}}
```

A ladder file named in a theme is found relative to the theme file. A range or
ladder outranks the theme's `products` and `levels` colours for the same
product.

`colormaps.levels` gives a product its own colour steps and keeps its colours:

```json
{"colormaps": {"levels": {"total_precipitation_surface": [0.01, 0.1, 0.5, 1, 2, 4, 8]}}}
```

Rain, snow and surface temperature have two units: inches and degrees F on a
map of the United States, mm, cm and degrees C elsewhere (`RUSTWX_UNITS=us` or
`metric` sets one). The numbers of a theme's `levels`, `ranges` and ladder files
are in inches and degrees F, and a map in the other units shows the same steps
converted (0.1, 1 and 8 in are 2.5, 25 and 200 mm). Write
`"colormaps": {"units": "metric", ...}` when your numbers are in mm, cm and
degrees C. A theme that names no units gets one warning line a render when its
steps are converted; `"units": "us"` or `"metric"` ends it. `--range` and `--ladder` are always in the units the map shows.

### Environment

`RUSTWX_RANGES` and `RUSTWX_LADDERS` hold the same rows, separated by `;`
(`1km_reflectivity=5:75;composite_reflectivity=0:70`). `woof render` sets
them for every renderer it starts. A command-line flag outranks them for the
same product.

## The overlay file

One JSON object. Every key is optional. Coordinates are latitude and
longitude in degrees.

```json
{
  "lines":  [{"points": [[38.0, -85.0], [38.5, -84.0]], "color": "#ff0000",
              "width": 2, "closed": false}],
  "points": [{"lat": 37.92, "lon": -83.26, "shape": "triangle",
              "color": "#000000", "fill": "#ff0000", "radius_px": 8, "width_px": 2}],
  "labels": [{"lat": 38.04, "lon": -84.50, "text": "Lexington", "size": 2.0,
              "color": "#000000", "halo": "#ffffff", "bold": true,
              "placement": "above_right", "dot": true}],
  "rings":  [{"lat": 37.59, "lon": -83.31, "radii_km": [50, 100],
              "color": "#444444", "width": 1}],
  "tables": [{"csv": "reports.csv", "lat_column": "Lat", "lon_column": "Lon",
              "label_column": "Location",
              "marker": {"shape": "triangle", "fill": "#ff0000"},
              "label": {"size": 1.5}}]
}
```

### `lines`

| Key | Default | Meaning |
|---|---|---|
| `points` | (needed) | `[lat, lon]` pairs, in drawing order |
| `color` | `#101418` | line colour |
| `width` | 2 | line width in pixels |
| `closed` | false | join the last point back to the first (a box) |

### `points` (markers)

| Key | Default | Meaning |
|---|---|---|
| `lat`, `lon` | (needed) | where the marker goes |
| `shape` | `plus` | `circle`, `plus`, `cross`, `triangle`, `triangle_down`, `square`, `diamond` or `star` |
| `color` | `#101418` | outline colour |
| `fill` | none | colour inside a closed shape (circle, triangle, square, diamond, star) |
| `radius_px` | 6 | size: centre to tip, in pixels |
| `width_px` | 2 | outline width in pixels |

An unknown shape name is refused with the list of shapes.

### `labels`

| Key | Default | Meaning |
|---|---|---|
| `lat`, `lon`, `text` | (needed) | where the label goes and what it says |
| `size` | 1 | text size as a multiple of the normal size, 0.25 to 8 |
| `color` | dark grey | text colour |
| `halo` | white | the outline round the text that keeps it readable over any colour |
| `bold` | false | bold text |
| `placement` | `above_right` | where the text sits from the point: `center`, `left`, `right`, `above`, `below`, `above_left`, `above_right`, `below_left`, `below_right` |
| `dot` | true | draw the small dot at the point |

### `rings`

| Key | Default | Meaning |
|---|---|---|
| `lat`, `lon` | (needed) | the centre |
| `radii_km` | (needed) | one ring per radius, in kilometres |
| `color` | `#101418` | ring colour |
| `width` | 1 | ring width in pixels |

### `tables` (CSV files)

| Key | Default | Meaning |
|---|---|---|
| `csv` | (needed) | the CSV file, relative to the overlay file |
| `lat_column`, `lon_column` | `lat`/`latitude`, `lon`/`longitude` | the coordinate columns (any upper or lower case) |
| `label_column` | none | the column a label's text comes from |
| `marker` | plain marker | a `points` entry without `lat` and `lon`: every row's marker |
| `label` | plain label | a `labels` entry without `lat`, `lon` and `text`: every row's label style |

- The first row is the header. A later row that holds both coordinate column
  names starts a new section, as in the combined daily storm-report file.
- Quoted fields may hold commas (`"West Liberty, KY"`).
- A row whose coordinates are not numbers is skipped.
- With a `label_column` and no `marker`, a table draws labels only.
