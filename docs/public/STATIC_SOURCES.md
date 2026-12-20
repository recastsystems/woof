# Published static sources

A configuration can select a published static file through a row in
`woof/data/static_sources/static-sources.v1.toml`. The row pins its URL,
SHA-256, size, grid, attributes, field inventory and field rename map.
Decoding, cropping and same-spacing fractional sampling run in Rust. Aligned
windows store exact float64 promotions of source float32 values. A row can
declare nearest sampling for categories and bilinear sampling for continuous,
monthly and fractional fields when the target starts between source cells.
Derived deep-soil temperature and projection fields retain their existing
definitions.

```toml
[static]
source = "hrrr-conus-v4"
```

The `hrrr`, `hrrr-prs` and `hrrr-native` configuration metadata selects this
row by default. A defaulted row is used only on its own projection. When a
configuration names no `[static] source` and its `[projection]` differs from
the row's (another `map_proj`, `truelat1`, `truelat2` or `stand_lon`: every
`woof domain --point` or `--polygon` domain), no field is taken from the
file. The statics build from WPS_GEOG, with the datasets the row names in
`off_cone_geog_data_res`: for `hrrr-conus-v4` that is `bnu_soil_30s`, HRRR's
own soil texture (the BNU pair, 16 MB to download and 1.9 GB unpacked). No
one states that pair's licence ([DATA.md](DATA.md#provenance-and-attribution)),
so no default download stages it: such a domain reads it where the geography
tree holds it. Elsewhere it builds on SoilGrids, as 3.0.15 did, prints one
line with the command that adds the pair, and its static receipt says
`NOT_STAGED`. HRRR's analysed soil moisture is made on the BNU texture. On
SoilGrids texture, the dominant category differs from HRRR's on
58% of the land of a 2.5 km Midwest domain; with the BNU pair 12% differ, the
sampling of one map onto two grids. Every domain of a nested tree takes the
same texture. Land use, leaf area and terrain stay on the default datasets.
The static receipt carries
`static_source_fallback` with the reason "defaulted source did not match;
WPS_GEOG used", the differing values and the tokens used. An explicit
`[static] source = "hrrr-conus-v4"` with `source_fields = ["recipe"]` says the
same thing.
A source the configuration names itself is never set aside: a projection
that differs from the row's is refused, naming the row.

Experimental, off by default: a recipe-only source can name the WPS_GEOG
datasets itself, at any spacing and on any projection.

```toml
[static]
source = "hrrr-conus-v4"
source_fields = ["recipe"]
geog_data_res = "bnu_soil_30s+modis_15s"
```

`modis_15s` is the 15 arc-second MODIS land use HRRR's own file is made from.
It agrees with that file on 91% of the land of the same Midwest domain; the
default 30 arc-second set agrees on 77%, with more open cropland, so smoother
ground and a faster 10 m wind. Measured on one case, the Arctic front of 18
Dec 2025 (2.5 km, 480 x 480, 6 h from HRRR's 18Z analysis, about 445
stations): the 10 m wind vector error at +3 h is 3.38 m/s, against 3.50 on the
default land use and 3.26 in HRRR's own forecast, and 2 m temperature is
unchanged. Limits: the set has no lake class, so inland lakes keep the
source's surface temperature and the lake model has no lake to run. It is 65
MB to download and 3.7 GB unpacked; `woof fetch-geog --config CONFIG.toml`
stages it; datasets named here and not staged are refused, never replaced.
A token the static builder does not build is refused by name, and
so is the key beside any other `source_fields`. The stock WRF namelist written
beside a native HRRR preparation keeps `num_land_cat = 21`; set it to 20 to
run stock WRF on this land use.

The domain planner aligns native-spacing configurations to source mass
points. A hand-written configuration at that spacing can keep a fractional
centre when its row declares field sampling. Its offset must remain
constant at all four corners, and every sampled point must remain inside
the source extent. The receipt records the fractional offset and each
field's method. File coordinates are checked on the original source lattice
before sampling. At other spacings, the WPS geography builder runs with
the datasets the row names in `off_grid_geog_data_res`, in place of WPS's
default inventory, wherever the namelist's `geog_data_res` is `default`. For
`hrrr-conus-v4` that is `bnu_soil_30s+modis_lai`: HRRR's BNU soil texture and
30 arc-second MODIS leaf area. HRRR's analysed soil moisture is made on BNU
texture; built on WPS's default STATSGO texture, a 1 km domain disagreed with
HRRR's soil category on 63% of land cells, read the soil 0.05 wetter in RUC
moisture availability, and forecast cold and moist 2 m air. The coverage
report records `static_source_recipe`. The two soil datasets are read where
the geography tree holds them; elsewhere such a domain builds on SoilGrids and
prints the command that adds them (through 3.0.15 it was refused, and
`fetch-geog --config` staged them). `lai_modis_30s` is not in the WRF door's
mandatory nine: `fetch-geog --config` stages it, and a run without it is
refused. Both fetches together:

```console
woof fetch-geog --datasets bnu_soiltype_top,bnu_soiltype_bot,lai_modis_30s --source ncar --root GEOG_ROOT
```

A namelist naming its own `geog_data_res` keeps it. The recipe leaves land
use on WPS's default 30 arc-second MODIS dataset; a namelist that wants the
15 arc-second set names `modis_15s` itself.

The full selection copies land use and soil fractions and categories,
terrain and slope category, monthly green fraction, LAI and albedo,
maximum snow albedo, soil temperature, lake depth and sub-grid drag fields.
The lake category comes from the source land-use legend. Large-scale drag
names are renamed from `CON`, `VAR`, `OA*` and `OL*` to their `LS` names;
the `SS` names remain unchanged. The pinned file carries equal large- and
small-scale sets. Runtime vegetation fraction comes from the analyzed
surface GRIB in percent, rather than substituting monthly green fraction.
Native acquisition selects that runtime record through source metadata.
If an index cannot prove safe subset coverage, the Rust fetcher takes the
full file and the Rust inventory reader extracts the original record by
its numeric selector. A selected field sharing an envelope with unrelated
fields is refused rather than appending those extra quantities.

`source_fields = ["recipe"]` takes no field from the file and binds the
domain to neither its projection nor its spacing: only the row's off-cone
datasets are used. For controlled comparisons, `source_fields` can select `soil`, `landuse`,
`terrain`, `vegetation`, `albedo`, `soil_temperature`, `lake_depth` or
`drag`. Its default is `all`.

```console
woof fetch-geog --static-source hrrr-conus-v4 --root GEOG_ROOT
```

Files are staged at `GEOG_ROOT/static_sources/<id>/<filename>` and verified
against the pin on every resolution. `WOOF_STATIC_SOURCE_ROOT` can name
a shared cache with the same `<id>/<filename>` layout. Ordinary geography
indexes remain required by preparation catalog checks. The publisher's
version folder can rotate; the table currently has no published mirror.
A retained local copy preserves the pin while a durable mirror is pending.

Configurations whose source metadata declares no static source, and
configurations whose defaulted row is on another projection, retain the
existing static builder and configuration output.

The WPS geography builder also accepts the `bnu_soil_30s` dataset token.
It selects the alternative 16-category top and bottom soil maps distributed
by NCAR, with 30 arc-second scalar categorical pixels. The existing Rust
category sampler builds the soil fractions and dominant categories.

```console
woof fetch-geog --datasets bnu_soiltype_top,bnu_soiltype_bot --root GEOG_ROOT
```

Select it independently for each domain in `namelist.wps`:

```fortran
geog_data_res = 'bnu_soil_30s+default', 'bnu_soil_30s+default',
```

Token priority is field-specific. This selection changes only soil categories
and fractions; the other fields use the later token or the established
default. It does not override a published static source that supplies soil
on its own grid. The archive rows use the upstream NCAR source automatically
because the mirror does not carry these archives.

The operational HRRR tokens build too: `modis_15s` selects the 15
arc-second MODIS land use (`modis_landuse_20class_15s`, 20 categories, no
lake class), `modis_fpar` the MODIS FPAR greenness fraction
(`greenfrac_fpar_modis`, identical to `default`), and `modis_lai` the 30
arc-second MODIS LAI (`lai_modis_30s`), each as WPS 4.6 `GEOGRID.TBL.ARW`
names them. The first and last are not in the default fetch:

```console
woof fetch-geog --datasets modis_landuse_20class_15s,lai_modis_30s --root GEOG_ROOT
```

A domain built from `modis_15s` has 20 land-use categories, so its
namelist sets `num_land_cat = 20`, as WRF requires.

When high-resolution terrain and land cover are enabled, retain the selected
WPS soil maps with `soil_source = "wps-geog"` in `[static.highres]`.
The overlay skips SoilGrids downloads and reconciles soil water categories
with its land mask in Rust. Land cells with valid soil retain the source
fractions exactly; newly resolved land with water soil takes the nearest
valid land-soil cell. The omitted option keeps the established SoilGrids
overlay and its existing configuration bytes.
