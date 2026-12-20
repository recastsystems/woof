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
| `decode` | The Vtable (under the package's `data/vtables/`, so every wheel and sdist carries it) and the `met_intermediate` map-source label. |
| `first_guess` | `nfglevels`, `nfgsoillevels`, `use_spechumd`: facts of the source's ladder. |
| `vertical`, `surface`, `grid`, `limits`, `license` | What the source publishes, in words a reader can check. |
| `status: refused` + `refusal` | A source whose bytes cannot travel the path, with the breakage named. |
| `surface_input` | A companion analysis the init reads as MPAS's surface input (`--sfc-met`): the products of `product_role`, decoded with their own `vtable` and `map_source` into a second WPS intermediate whose SEAICE is interpolated over water with that file's own LANDSEA. Never part of the primary decode (`ifs`, `ifs-0p1`, `ifs-ens`, `aifs`, `aifs-ens`: the same cycle's GFS ICEC, because ECMWF open data publishes sea-ice thickness only, and AIFS no sea-ice field). |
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
| `ifs` | one open-data oper file, plus the same cycle's GFS ICEC + LAND (surface input) | `Vtable.ECMWF-OD.rw` / `ecmwf` | 15 levels, 4 soil |
| `aifs` | one open-data AIFS file, plus the same cycle's GFS ICEC + LAND (surface input) | `Vtable.ECMWF-OD.rw` / `ecmwf` | 15 levels, 2 soil, specific humidity |
| `ifs-ens` | one member's records by index, plus the oper terrain record and the same cycle's GFS ICEC + LAND (surface input) | `Vtable.ECMWF-OD.rw` / `ecmwf` | 15 levels, 4 soil |
| `gefs` | one member's pgrb2a + pgrb2b pair | `Vtable.GFS-hydrometeors.rw` / `ncep-gefs` | 32 levels, 4 soil; cloud water (GEFS posts no ice, rain, snow or graupel) |
| `era5` | CDS pressure-level + single-level GRIB1 | `Vtable.ERA5.rw` / `ecmwf` | 38 levels, 4 soil |
| `icon` | 120 bz2 records on the native icosahedral mesh, remapped | `Vtable.ICON.rw` / `dwd` | 19 levels, 8 soil |

The `icon` row needs the engine at or after the commit that gives
`gdt101_remap` a whole-sphere target and `met_intermediate` the `dwd` map
source and the soil-water-mass rule. Every other row runs on the unchanged
writer.

## Soil water from a source with other soils

ECMWF's land model and the land models here hold water differently: one amount of water is a wetter soil in
one than in the other. The init reads the source's soil model from the decoded file's own soil layers (ECMWF's
are 7, 21, 72 and 189 cm thick) and, where that model is ECMWF's, moves the water to the soils of the land model
that runs by the same place between wilting point and field capacity. A value above field capacity keeps its place between field
capacity and saturation. This holds for every start from ECMWF fields, the AIFS family included, on Noah and on
the WOOF-ArWen route's Noah-MP, both with Noah's soils, and on RUC with its own, before its nine levels are made
(docs/rrfs-init.md). RUC needs four soil layers, which AIFS has only with the IFS soil (`aifs-ifs-soil`). Water from
Noah's or RUC's own soils (GFS, GEFS, HRRR, RRFS) is not moved.

`init.nc.provenance.json` records it under `source_soil`: the source's soil model, the target model, the soils
the water was read on, and the mean water of each level over land before and after. A woof with a map of ECMWF's
soils takes the source's soil class from that map; any other takes the class nearest in texture that can hold the
water. `--soil-remap off` keeps the source's water as published.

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

Members through a blend (experimental, opt-in): `refs-gfs` (one REFS member inside, GFS outside, 400 km taper),
`refs-gefs` (a REFS member inside, a GEFS member outside) and `hrrr-gefs` (HRRR inside, a GEFS member outside, 300 km
taper, 15-20 km lid taper). `--member N` names the inside row's member (REFS 1..5), `--outside-member N` the outside
row's (GEFS 0..30, 0 the control); each is checked against its own row before the mesh, and a half that is an
ensemble must be given its member. `--start-condensate companion` lends the deterministic RRFS's cloud and
precipitation to a REFS member (it starts dry otherwise) and `--source-cache DIR` shares the companion's files between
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
11,837 GFS alone, and a 3-hour forecast from it ran with the region's own boundaries. `woof hex country` does not
take a blend row as a region's `--source`: it says so and names these two steps.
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
  --forecast-arg=--physics-suite=hrrrv5 --out-dir wn2-zoom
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
  --forecast-arg=--physics-suite=hrrrv5 --out-dir wn2-zoom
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
| `ifs`, `ifs-0p1`, `ifs-gfs-top`, `ifs-ens`, `aifs`, `aifs-ifs-soil`, `aifs-ens`, `hrrr-ifs` | © 2026 ECMWF, CC BY 4.0, modified |
| `icon`, `icon-eu`, `icon-d2` | Source: Deutscher Wetterdienst, CC BY 4.0, modified |
| `gem-hrdps`, `gem-rdps` | Data Source: Environment and Climate Change Canada |
| `era5`, `era5-cds`, and generated starts from ERA5 whose weights ask for nothing | Contains modified Copernicus C3S information 2026 |
| `gfs-gdex` | NCEP GFS, NSF NCAR GDEX d084001, CC BY 4.0, modified |
| `earth2-weathernext2*` | © Google LLC, © 2026 ECMWF, CC BY 4.0, modified |
| `earth2-graphcast-*`, `earth2-gencast-mini`, `earth2-weathernext-cyclones*` | © Google LLC, CC BY 4.0; Copernicus C3S 2026; modified |
| `earth2-aifs*` | © ECMWF, CC BY 4.0; Copernicus C3S 2026; modified |
