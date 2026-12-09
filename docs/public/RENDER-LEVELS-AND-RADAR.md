# Fields at any level, and observed radar (`woof render`)

Two kinds of map the Rust renderer draws on request:

- any 3-D model field at a height above ground, a pressure level or a model
  level that you name;
- observed radar (NEXRAD level II) on the same map frame as the model.

Both are generic products (`var:...`), so `--range`, `--ladder`,
`--overlays` and `--theme` work on them as on any other product
(docs/public/RENDER-OVERLAYS.md).

## A field at a level

Write the field, `@`, and the level:

| Product | Map |
|---|---|
| `var:W@1500m` | vertical velocity 1500 m above the ground |
| `var:W@1.5km` | the same |
| `var:REFL_10CM@700hPa` | reflectivity on the 700 hPa surface |
| `var:QVAPOR@k1` | water vapour on the lowest model level (`k1` is the lowest) |
| `var:temperature@850hPa` | air temperature (K) on 850 hPa |

```bash
woof render wrfout_d04_2012-03-02_22_00_00 \
  --products var:W@1500m,var:REFL_10CM@1500m \
  --range var:W@1500m=-20:20 --out maps
```

- The field is any variable in the wrfout file on the model's 3-D grid.
  Staggered fields (`W`, `U`, `V`, `PH`) are averaged onto the cell centres.
  Four derived fields can be named too: `temperature` (K), `theta` (K),
  `pressure` (hPa) and `height` (m above sea level).
- Heights and pressures are interpolated in a straight line between the two
  model levels around them (in the logarithm of pressure for a pressure
  level). Where the level is below the ground or above the model top, the map
  is left empty.
- `W` maps use the colours of the 1 km vertical velocity product, and
  `REFL_10CM` maps the colours of 1 km reflectivity. Other fields get a colour
  bar fitted to their values; `--range` and `--ladder` set your own.
- Only the levels you ask for are computed, so other renders cost nothing
  more.

## Observed radar

```bash
woof render wrfout_d03_2012-03-02_22_00_00 \
  --products 1km_reflectivity,var:obs_radar_lowest_tilt,var:obs_radar_composite \
  --radar-volumes radar/ \
  --ladder 1km_reflectivity=nws-reflectivity \
  --ladder var:obs_radar_lowest_tilt=nws-reflectivity \
  --overlays kentucky.json --out maps
```

| Product | Map |
|---|---|
| `var:obs_radar_lowest_tilt` | reflectivity on the lowest beam that reached each map cell, from the nearest radar that saw it |
| `var:obs_radar_composite` | the highest reflectivity in any beam above each cell, from any radar |

- `--radar-volumes` names level II files or folders (repeat it, or separate
  with `;`). For each map time and each radar, the renderer uses the volume
  whose start time (from the file name, as the public archive spells it:
  `KJKL20120302_220006_V03.gz`) is nearest the map's valid time and no more
  than 10 minutes from it. One folder can serve a whole series of maps.
- Several radars make one mosaic: the lowest-tilt map takes each cell from
  the nearest radar that saw it; the composite takes the highest value from
  any radar.
- Each cell takes the gate the beam passes over it (a standard 4/3-earth
  beam), so there are no holes on a model grid finer than the radar's beam.
  Radar data is used out to 230 km from each radar.
- Gates the radar marks as second-trip echoes are not used. An echo under 45
  dBZ with a correlation coefficient under 0.80 is treated as not weather
  (birds, insects, ground clutter).
- "Below threshold" (the radar looked and saw nothing) and cells no radar
  saw are both drawn clear.
- The import log names each volume used and how many seconds it is from the
  map time.

Level II volumes for past days are in the public archive bucket
`unidata-nexrad-level2` (one folder per day and radar, for example
`2012/03/02/KJKL/`).
