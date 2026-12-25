# The kept store: every run can be drawn again

A hex run writes its fields on the mesh's own cells, and every map of it is a resample of those cells onto a grid.
The product door keeps that resample, hour by hour, as the run's **store**, so any map, any layer and any bare globe
frame can be drawn again later, with no model re-run and without the history files.

```
woof hex products RUN/fc                                     # maps, and the store (kept by default)
woof hex redraw RUN/fc --list                                # what the store holds
woof hex redraw RUN/fc --products 700mb_rh_height_winds --hours 6-12 --view tier-2p4km --out maps/
woof hex redraw RUN/fc --products all --view all --out maps/  # every product, hour and view
woof hex redraw RUN/fc --products composite_reflectivity --bare-frame -180,180,-90,90 --out frames/
woof hex store RUN/fc --follow                               # keep each hour of a running forecast as it finishes
```

These are `woof hex` commands; the engine's `woof` front door has no `hex` command.

The forecast door keeps the store while the forecast runs: it starts `woof hex store RUN/fc --follow` beside the
integration (CPU only, half the cores while the forecast runs and all of them once it has ended, niced; its lines in
`RUN/fc/store.log`), which keeps each hour once the next is on disk, and the product stage at the end finds those hours
kept. When hours wait, a view keeps several of them at once, one for every 4 of its cores and at most 6, and the next one is
converted ahead where the host's free memory holds it (0.8.0); `WOOF_HEX_KEEP_HOURS_AT_ONCE=1` keeps one after the other.
The store is the same either way: hours are written to it one at a time, and the list of products comes from the import that
saw every hour. `woof hex forecast --no-store` keeps none,
for a caller that keeps the store itself (the live-cycle kit).

**A forecast that dies keeps every hour it finished.** When the forecast fails, is stopped (SIGTERM) or is killed,
the hours already on disk are kept before anything else ends:

- the door writes `RUN/fc/store-forecast-ended.json` (the exit status and why) and, when the forecast did not
  complete, waits until the follower has kept every whole hour on disk, then prints which hours the store holds;
- if the door itself is killed (it holds the card), the follower carries on alone: it runs CPU only and marked
  `WOOF_CARD_TAIL=keep`, which a card scheduler can honour by releasing the cards and leaving it to finish;
- a history the forecast was writing when it died (no `<history>.durable.json` beside it) is not a whole hour: it is
  named, not kept;
- the index records what happened under `forecast`: `state` (`completed` or `died`), why, the hours on disk, the hours
  kept, and each hour not kept with why. `redraw --list` prints it;
- if the follower was stopped too, `woof hex store RUN/fc --after-forecast` keeps the rest after the fact and records
  the same.

## Where it is and what is in it

`<out>/<case>/store/`, beside the maps (`<out>` is the product door's `--out`, `RUN/fc/products` by default):

| Path | What it holds |
|---|---|
| `index.json` | The run's index (`gpuwm-hex.store-index/v1`): the run start, the mesh, the converter and renderer that wrote the store (path and sha256), every view with its window, grid, spacing and the part of the globe it holds (`inside`, W,E,S,N degrees), the hours, planes, pressure-level volumes and products of each view, what could not be kept, and how the maps are drawn (the place's units, the globe's central meridian) |
| `<view>/` | A plain rw-store root, as the renderer writes it: `wrf/<run>/run.json`, `grid.rwg`, one `fNNN.rws` an hour. Any rw-store reader (`rws ls`, the data-tile writer, `rw_wrfbatch --store-root`) reads it |
| `<view>/import.json` | The renderer's saved import: `rw_wrfbatch --store-root <view> --from-import <view>/import.json` draws from it alone |
| `<view>/overlays.json` | The view's latitude-longitude graticule, as the maps carry it |
| `receipts/<view>.jsonl` | One line an hour: the history file it came from, seconds, bytes, planes, refusals |

### The views

Found from the mesh, never from a hand list:

- **`global`**: the whole sphere on a regular latitude-longitude grid at the mesh's background spacing or finer.
- **`tier-<spacing>`**: one grid per spacing tier. The finest tier is the cells within 1.25 times the mesh's finest
  spacing; each next tier holds the cells up to twice the one before, until the background. Each tier's grid covers
  its cells' box plus four points of margin, at the spacing of the finest cells that tier adds, so no grid is coarser
  than the cells it holds. Separate regions of a tier are separate views (`tier-2p0km-1`, `tier-1p9km-2`).
- **`fill-<spacing>-...`**: added until every cell is read (by the rule below) from a grid at most 1.1 times its own
  spacing: a patch of fine cells too small to be a tier, a transition ring the tiers leave to a coarser grid, the
  cells round a pole on the globe's grid. When that would take more than 12 views, or most of the mesh is read too
  coarsely, the globe itself is kept finer instead. `index.json` records the result under `plan.coverage`
  (`cells_read_coarser_than_factor`, `worst_ratio`), and `redraw --list` prints it.
- A limited-area mesh has one view, `domain`, at its finest spacing. A grid wider than the converter's 2,000
  points a side is kept as overlapping tiles (`global-1`, `global-2`, ...).

Views are listed coarsest first; a point is read from the last view whose `inside` box holds it.

On the California 2.25 km mesh (339,458 cells, 1.9 to 55.7 km) that is seven views and 778,162 points an hour:

| View | Grid | Spacing |
|---|---|---|
| global | 720 x 361 | 55.6 km (0.5 degrees) |
| tier-19km | 576 x 433 | 19.3 km |
| tier-9p7km | 538 x 251 | 9.7 km |
| tier-4p8km | 222 x 172 | 4.8 km |
| tier-2p4km | 275 x 208 | 2.4 km |
| tier-2p0km-1 | 143 x 140 | 1.9 km |
| tier-1p9km-2 | 121 x 152 | 1.9 km |

### The planes

Each hour is converted with `rw_mpas_convert --field-set record --remap product`: every row the `full` render
frame writes, plus every other plane the history and its diag stream carry, as itself, under `MPAS_<NAME>`, which the
renderer stores as `wrf_mpas_<name>` (draw any of them with `--products var:wrf_mpas_<name>`):

- every 2-D field on the cells (the model's own CAPE, CIN, helicity, hourly maxima and means, surface fluxes, land
  and snow state, visibility, ...);
- the diag stream's fields on vertices (the isobaric vorticity), as the mean of each cell's corners;
- soil fields, one plane a layer (`..._SOIL1` to `..._SOIL9`);
- the minima of updraft helicity, as themselves (the frame's rows read them only to fold a southern storm into the
  cyclonic maxima);
- the model's own isobaric fields (`t_isobaric`, `z_isobaric`), one plane a level (`..._500HPA`).

The renderer then imports every product it can make (`--products all`) and keeps them with the planes: on the
California run 459 planes (223 of them the model's own, kept as themselves) and five pressure-level volumes
(temperature, dewpoint, u, v and height on its isobaric levels) an hour, from which it draws 479 to 497 products (the
windowed ones as the hours they need arrive).

A run kept from its diag files alone (its history files never came home) has no 3-D state, so the renderer cannot
compute its sea-level pressure, precipitable water, 1 km reflectivity, chart levels or 2 m dewpoint and humidity.
For each plane it could not compute, the import makes it from the diag stream's fields, the same quantity the
history route draws:

- `mslp` by the history route's own reduction (NCEP Shuell), from the surface pressure the 2 m temperature and 2 m
  potential temperature give (`p = 1000 hPa (T2 / TH2M)^(cp/Rd)`), the lowest model level's temperature
  (`temperature_surface`) and vapour (`dewpoint_surface`), then smoothed over high ground as the computed one is. The
  model's own `MPAS_MSLP` stands in only for a frame without those fields: it is a different reduction and reads 2 to
  3 hPa low over high ground;
- the 200 to 925 hPa humidity over water from the level's own temperature and dewpoint, as the history route
  computes it (never above 100 %). The model's `relhum` is taken over ice in cold air and is not used: a level with
  no dewpoint has no humidity plane;
- `pwat` from `MPAS_PRECIPW`, `reflectivity_1km` from `MPAS_REFL10CM_1KM`, the 200 to 925 hPa height, temperature,
  dewpoint and winds from the diag stream's isobaric fields (and its `z_isobaric`/`t_isobaric` levels), absolute
  vorticity from the model's vertex vorticity plus the Coriolis parameter;
- the 2 m dewpoint and humidity from Q2 and T2 with the surface pressure above (a hypsometric one where TH2M is
  absent; that pressure is not stored).

Each hour's notes name every plane made so. A frame with its 3-D state imports as before. One hour of the California
2.25 km run kept both ways and compared point by point on the 2.4 km tier: sea-level pressure differs by 0.02 hPa on
average over ground above 500 m (0.19 hPa at the 99th percentile), and the 200 to 925 hPa humidity by 0.1 to 1.3 %
on average, never above 100 %.

Resampling: linear on the mesh's own triangles for state; area-conservative for accumulated water; the cell's own value
for categories, integer codes and interval maxima. This is the product door's own remap, so a map drawn from the store
is the map the door draws on the same window.

### What is not kept, and what it would take

Every hour names in its receipt (and the index in `not_kept`) what the history carries and the store cannot hold:

- **Frames between whole hours** (a run written every 30 minutes): the store keeps one frame a forecast hour
  (`fNNN.rws`), so it keeps every whole hour and names the frames between in `not_kept`.
- **Model-level 3-D fields** (hydrometeors, number concentrations, aerosols, density, ...): the store has no
  model-level kind; the renderer keeps temperature, dewpoint, winds and heights on pressure levels from them, stored
  lossy (int16 a 16 x 16 column chunk). Keeping them whole needs a model-level volume kind in rw-store. Every one
  is named, those the render frame carries for the import too (the diag stream's 3-D `refl10cm` among them), each
  with the stream it came from (`history` or `diag`).
- **Fields on edges and vertices at model levels** (the normal wind `u`, the vertex vorticity): the frame carries the
  cell winds, from which the renderer computes vorticity.
- **The snowfall windows** (`snowfall_window`, `snow_10to1_window`, `snow_kuchera_window`, `snowfall_liquid_equivalent`,
  `snow_depth_total`, `snow_depth_change`): the renderer integrates them over a run's consecutive frames at import,
  and the store is fed one frame an hour; their inputs (the model's own snow accumulations) are kept as planes.
  The run's snowfall so far is drawn from the store as `snow_10to1_total` and `snow_kuchera_total`: each stored
  interval's precipitation is split by the type at its end; what fell as snow or sleet counts at 10:1, what fell as snow
  at the Kuchera ratio of the column at its end; an interval that ends in rain or freezing rain keeps its snow and
  graupel as sleet; ice that lands in 2 m air of 3 C or more is hail and counts in neither.
- **The mesh's own numbers**: a regular grid is a faithful resample, not the cells themselves; at or finer than the cell
  spacing it keeps every resolved feature but can trim a single-cell peak (interval maxima are kept at the cell's own
  value for that reason).

## Drawing again: `woof hex redraw`

`RUN` is the store folder, its case folder, or the forecast folder whose products tree holds it. A folder of plain
rw-store roots written by another route (no `index.json`) is read too, for maps.

| Flag | Meaning |
|---|---|
| `--products` | slugs from the renderer's product list, `var:<plane>`, or `all` (every product the store can draw; nothing of the heavy family, by product or by plane, without `--heavy`) |
| `--hours` | `all` (default), `6`, `0-12`, `f006,f012` |
| `--view` | a view from `--list`, several comma-separated, or `all` |
| `--bare-frame W,E,S,N` | bare equirectangular frames of that box instead of maps (below) |
| `--size WxH` | picture size (default 1400x1000; 2048x1024 for a bare frame) |
| `--heavy` | allow the heavy family (the ECAPE family and its kin): its products and its raw planes (`var:ecape_el`, `var:wrf_ecape_cape`, ...). Without it they are neither drawn nor counted in `--list`, even from a store kept with `--heavy` |
| `--list` | the store's views, hours, planes and products |

Maps file as the product door files them: `<out>/<view>/<product>/<valid-day>/<label>_<view>_<product>_fNNN.png`.
Everything is checked before anything is drawn: a product the store cannot draw stops the redraw with the plane it
lacks (`aod_550: the store's tier-2p4km view cannot draw it: missing -- not stored: aerosol_optical_depth_550`), and an
hour the store does not hold is named with the hours it does.

A redraw with the renderer that wrote the store draws the same bytes as the door's own map of the same window. A later
renderer draws too, and says that byte parity holds only with the build named in `index.json`.

### Bare frames for a globe or a web map

`--bare-frame W,E,S,N` draws each product as one frame of that box an hour, `<out>/bare/<product>/fNNN.png`: the
filled field alone, no title, legend, frame line, coast or graticule, transparent where the product's colour table draws
nothing (below its first level, under its mask, no data), row 0 north, pixel `(x, y)` at longitude
`W + (x + 0.5)(E - W)/width`, latitude `N - (y + 0.5)(N - S)/height`. `-180,180,-90,90` is the globe; a box across
180 degrees is written with east above 180 (`170,200,-10,10`). A product drawn as a composed canvas of several
panels (`cloud_cover_levels`, `precipitation_type`) has no one field to lay on the box: with `--bare-frame`,
`all` leaves it out and naming it is refused before anything is drawn; its panels (`low_cloud_cover`, ...,
`categorical_rain`, ...) draw as frames by their own slugs. Every view the box touches is drawn and laid finest over
coarsest by place (never by colour, so a fine view's clear pixel is not filled from a coarse one). The colours are the
renderer's own for that product. Only the filled field is drawn; contours and barbs are left out.

The renderer's own flags, for a caller that drives it directly: `rw_wrfbatch --store-root <view> --from-import
<view>/import.json --products P --frames N --width W --height H --bare-frame W,E,S,N [--bare-inside W,E,S,N
--bare-under DIR]`.

## Keeping a store: `woof hex store`

The product door keeps the store by default (`--no-store` turns it off). `woof hex store` keeps one on its own:

- `woof hex store RUN/fc` keeps every history of a finished forecast;
- `woof hex store RUN/fc --follow` keeps each history of a running forecast as it finishes (a later history exists,
  the forecast's receipt is written or its process (`--forecast-pid`) has ended, or the file has not changed for a
  minute), until the forecast ends or `--until-hour` is kept. Started before the forecast has written anything, it
  waits for the forecast folder and its first history, and writes nothing before then;
- `--history FILE... --mesh GRID.nc --init INIT.nc --out DIR` keeps named history files.

An hour already kept from the same history file is not kept again, so the live draws of a running forecast and the
door's final pass extend one store. Each hour is written atomically by the renderer (rw-store's per-run lock, hour file,
then the run manifest), and the index after it. One store holds one renderer build's hours: a store written by another
build is refused by name, with the build that wrote it. A store that holds no hour yet (its first keep was refused) is
stamped again by the next keep and kept. A keep that was killed leaves its work folder under `store/.work`; the next
keep removes it.

### What each hour keeps

By default each hour keeps the **globe** keep profile: every plane the globe's data tiles, the soundings, the
renderer's own product recipes and hex's own `var:` maps (the snow level on high ground, sea ice, the sea surface, a
chemistry run's species) read, and every plane the model wrote itself. Diagnostics no reader reads are not computed.
`--record-all` (`--store-record-all` on the forecast and product doors) keeps every plane the importer can make, as
every store before 27 Nov 2026 did. Neither keeps the ECAPE family (ECAPE, NCAPE and everything from the entraining
parcel): only `--heavy` does, and it about doubles an hour's import.

Each view-hour is converted by the default **views-all** route: one `rw_mpas_convert --views` call an hour for every
view, from one read of the history. `--keep-route frame` (one call a view, the route before 27 Nov 2026) gives the
same frames and is kept as a proof mode.

Both defaults need the bridges that carry them (an importer with `--keep-profile` and `--keep-planes`, a converter
with `--views`). With older bridges the store keeps `all` by the frame route, says so in its log and in `index.json`
(`keep_chosen`), and the globe is the same; only the keep is slower. Asked for by name, each is refused by an older
bridge instead.

## Cost, measured

California 2.25 km run, one hour (F006), seven views:

- Bytes: 1.03 GB an hour (global 349 MB, tier-19km 330 MB, tier-9p7km 177 MB, the four finest 174 MB together); the
  raw history and diag files are 2.0 GB an hour.
- On a quiet 24-core node, the whole hour (seven views converted and imported side by side): 39 s. With `--heavy`
  (the ECAPE family and its kin): 88 s, for 16 more planes and products. The renderer's import alone: 16 s for the
  globe and 3.3 s for the 2.4 km tier; 35 s and 7.0 s with `--heavy`. The heavy products about double the time, so
  they are off unless asked for, in the store and in every redraw.
- Redrawing from the store: 3,409 maps (every product of F006 on all seven views) in 65 s; 9 maps in 4 to 9 s.

## Each cell as itself, and the globe's data tiles

A store kept from now on holds every mesh cell's own value (`rw_mpas_convert --remap cells`; the model-level winds
stay linear so vorticity is smooth, and the simulated infrared keeps its smoothing over coarse cells), with
`mesh-cells.bin` (the cell centres and spacings) and `cells.wcc` (the mesh's cell-centre file for the globe, about
10 bytes a cell) beside `index.json`. The interpolating remap is the named option: `woof hex store RUN --remap
product`. A store kept earlier keeps the remap its index names. On the 18Z live mesh one hour is 1.40 GB kept as
cells against 2.28 GB interpolated.

```
woof hex globe RUN --tiles-root SITE_TILES/     # a finished run to a globe: keep the hours its store lacks, tile it
woof hex globe RUN --tiles-root SITE_TILES/ --follow   # a running forecast: each hour kept, tiled, then listed
woof hex tiles RUN --out TILES/                 # a kept run: every product of the renderer's table, every hour
woof hex tiles RUN --out TILES/ --products 2m_temperature,mslp_10m_winds --hours 0-12
woof hex tiles RUN --out TILES/ --follow        # a store still being kept: each hour as every view gets it
woof hex redraw RUN --tiles --out TILES/        # the same as tiles, from the redraw door
```

The tiles are drawn cell for cell: wherever a cell is larger than a texel, the texel holds that cell's value, so the
tiles change value only at cell edges. Each fine area of the mesh is written down to the level whose texel is a sixth
of its smallest cell (level 7 on a 1.9 km core). `--no-cells` draws them bilinearly as before. Windowed products
are packed from the hour their window closes.

**What the folder holds**, with no hand step:

| File | What |
|---|---|
| `manifest.json` | Written last, by rename. `run.meshCells: true`, `run.cellValues` (`cells`, or `interpolated` for an older store), `run.cells: "cells.wcc"`, `run.mesh` (cells, finest and background spacing), `run.complete`; `hours` and `hoursWhole`: exactly the hours that have a marker |
| `cells.wcc` | The mesh's cell centres, radii, ids and barb ranks by cube tile (below) |
| `planes/<plane>/NNN.wpk`, `marks/<plane>/NNN.json(.gz)`, `style/<plane>.json` | The tiles, as `rw_wxtiles pack` writes them |
| `hours/NNN.json` | The hour's marker: written once every file of the hour is in the folder, with its planes, bytes and times |
| `.tiles/` | Private state, never served (a dot name): `TILES.json` (the receipt), `draws.jsonl`, the texel maps, claims, logs |

**An hour appears only when it is whole.** An hour is drawn in its own lane under `.tiles/`, joined there, and its
files are then moved into the folder one by one (each by rename); its marker is written after them and the manifest
after that. A reader of the manifest never sees an hour with a plane missing. A view-hour that fails is drawn once
more; if it fails again nothing of that hour enters the folder, the command names it and exits 1, and running the
command again draws only what is missing. An hour already whole from the same store hour, products and renderer is
left as it is (`--again` draws it again: it leaves the manifest first and returns when it is whole).

**Several workers** may run the same command on one folder: an hour being drawn is claimed
(`.tiles/claims/fNNN`, made by `mkdir`), so no hour is drawn twice at once; a claim whose worker is gone is taken
over.

`globe --tiles-root DIR` names the folder `DIR/<YYYYMMDDHH of the run's start>`, the name the globe site lists a run
by. With `--follow` it starts the store's keeper (`store --follow`) unless the forecast door's own keeper is running
(`<RUN>/store.log` exists) or `--no-keep` is given, tiles each hour once every view of the store holds it, and ends
when the forecast has ended and its last hour is whole. Each hour is drawn with the products the store can draw when
it arrives, so a followed run gains its windowed products as their windows close and comes out as the finished run's
command would draw it.

**One folder holds one run.** A folder that holds another run's tiles (another run id or start) is refused by name;
two runs started at the same hour need two folders (`--out`).

**A plane with no value on a finer view** (850 hPa under the fine area of a mountain mesh) is packed from the views
that hold it and listed in the receipt (`packed_without_a_view`). Only a plane the coarsest view did not write is
left out (`not_packed`).

**The cell centres** (`cells.wcc`, `run.cells`; `woof.hex.mesh_centres`) are the store's own file, kept with every
store, or for a store kept before that are made from the mesh its index names (7.1 MB for the 706k-cell live mesh,
6 to 15 s). A page that holds them colours each pixel with the tile's value at the centre of the cell the pixel falls
in, so every cell is one flat colour to its own edge at any zoom, whatever level the tiles were written at.
`--no-cell-centres` leaves the file out; a store with no file of its own whose mesh is not on the machine is tiled
without it, and the receipt says so.

**`--centre-read`** (experimental, off by default) writes each fine area only down to the level whose texel is under
0.707 of its smallest cell: the texel at a cell's centre is then that cell's, which is all the centre read needs
(level 5 instead of level 7 on a 1.9 km core; the same value at 400 of 400 cells of the 2 km tier on the live mesh).
One hour of the live mesh is then 325 MB against 562 MB. A page that does not read `cells.wcc` shows blocks, not
hexagons, close in. It is refused when the folder would have no cell centres.

## Cost of the tiles, measured (25 Nov 2026, CPU only)

Each row on one shared CPU node (other work running beside it), with the threads given.

| Run | Measured on | Store, an hour | Keep, an hour | Tiles, an hour | Tile seconds, an hour |
|---|---|---|---|---|---|
| 60 km global, 163,842 cells, 1 view | 24-core node, 8 threads | 158 to 170 MB | 41 to 43 s | 98 MB (63 products) | 6.5 to 6.9 |
| 3 km region in a 240 km globe, 39,234 cells, 7 views | 24-core node, 16 threads | 156 MB | 16 s | 75 MB (127 products) | 11 to 12 |
| 2.25 km areas in a 120 km globe, 705,794 cells, 10 views | 20-core node, 8 threads | 1.38 GB | 115 s | 558 MB (64 products) | 52 to 55 (80 the first hour) |

`cells.wcc` is 0.4 MB, 1.6 MB and 7.1 MB for the three meshes, written in 0.4 s to 6.4 s.

## The globe store: `woof hex globe-store`

Experimental, opt-in: nothing else writes it, and no forecast or other door changes. `woof hex globe-store RUN --out
STORE_DIR` writes a finished run's globe store, the one the globe page reads: every field in a frame, the derived set
(the sounding analysis per cell, CAPE and its kin, the pressure levels, isobars, height contours, highs and lows and
barbs) on every model level and hour, in rw-store's native-mesh layout:

    STORE_DIR/run.json           the run: its cells, levels, fields, spacing_km and hours (written last, per hour)
    STORE_DIR/mesh-<sha8>.rwm    the mesh once: cells, neighbours, level heights, terrain, areas, land
    STORE_DIR/hours/<HHH>-<sha8>.rwm   one file an hour: every row's maps and every 3-D field's columns
    STORE_DIR/validate/<HHH>.json      each hour file read back whole (not for upload)

From Python: `woof.hex.globe_store.write_store(RUN, STORE_DIR, ...)` returns the same summary.

RUN is the forecast folder or the run folder a door wrote (frames under `RUN/forecast`), of either history route:
the MPAS-physics route's `history.*.nc` and the WOOF-ArWen route's `cuda-history.*.nc`. The store is written by the
engine's own programs, which the wheel carries (`rw_mpas_store`, `rw_store_mesh` and `rw_store_preview`, engine
revision 06099559ba), with the engine's globe kit's command lines: `rw_mpas_store mesh` once, `rw_mpas_store hour` an
hour, then `rw_store_mesh validate --deep --cross` on each hour file (every block inflates and every column decodes to
its maps). `--check` also compares every field, level and cell of each hour with its frame (`rw_mpas_store check`,
within half a step); the rows an hour leaves out by design (radiation, the surface heat fluxes and the maxima since
the last output, at +0 h) are the writer's own rule, which check asks too, so a check that fails fails its hour. An
hour is whole once this door has read that file back; run it again and the whole hours are kept (`--again` writes
them again).

What the writer computes beyond the frame's own fields, besides the sounding analysis: sea-level pressure by NCEP's
Shuell reduction from the model's own ground (the vertical grid's lowest interface) at every height; the mixed-layer
parcel from the pressure-weighted means of its lowest 100 hPa; and, for a frame of TEMPO microphysics with no
`refl10cm` (an `hrrrv5` run without `--history-field refl10cm`), the 10 cm reflectivity on every level, composite
reflectivity, echo top and the column maximum, by TEMPO v3.2.5's own diagnostic with the run's hail setting, each
row's source saying it is computed. A frame of another microphysics (Thompson, the default suite's) gets no computed
radar: TEMPO's diagnostic is not that scheme's radar.

`--previews` (experimental, off by default) then writes the store's low-detail level into `STORE_DIR/previews` with
`rw_store_preview`: `look-<mesh8>.rwp` (each texel centre of the six whole-Earth cube tiles, about 39 km a texel,
placed in the mesh cell that holds it) once a mesh, and `<HHH>-<hour8>.rwp` an hour (every map record's own codes at
those cells, bit for bit), each named by the file it was made from, then checks them code for code against the hour
files. The page draws a whole-Earth first picture from them before it has read the whole map. No byte of the mesh,
an hour or `run.json` changes; an hour already with a preview of its own file is not made again, and a failed preview
step makes the run exit 1.

What it reads, and where from:

- the frames with a durable mark (`<frame>.durable.json`; `--no-durable-marks` for a run written without them);
- the run's start from its receipt, else its first frame (`--simulation-start`);
- the level heights and terrain from `--zgrid` or `--init`, else the run's `meta/zgrid.nc`, else (MPAS-physics route)
  the init its receipt names. An WOOF-route run with no `meta/zgrid.nc` and no `--init` is refused: those frames
  carry no vertical grid;
- the mesh geometry and land mask from `--static`, else the static file the run was bound to, else
  `RUN/mesh/*static*.nc`, else the grid file (`--mesh`);
- a limited-area mesh (boundary rings, `bdyMaskCell`) is found by itself and its box written into `run.json`
  (`--limited-area auto`; `none`, or `S,W,N,E` by hand).

Refused by name, before anything is written: no history frames, a writer program it cannot find (`--store-exe`,
`--store-mesh-exe`, with `--previews` `--store-preview-exe`, or `WOOF_HEX_RW_MPAS_STORE` / `WOOF_HEX_RW_STORE_MESH` /
`WOOF_HEX_RW_STORE_PREVIEW`), no vertical grid as above.

The last line names the store and what it holds, for example
`GLOBE-STORE STORE_DIR/run.json: 7 hours whole (mpas route), 182 rows an hour, BYTES bytes, SECONDS s`.

Cost, measured (28 Nov 2026, CPU only, 8 threads, a shared 24-core node; two runs each, the slower at load 50 to 70):

| Run | Cells, levels | Rows | An hour's file | Writer, an hour | Writer's peak memory | The door, whole run with `--check` |
|---|---|---|---|---|---|---|
| 60 km global, MPAS-physics route, 7 hours | 163,842, 55 | 182 | 308 to 320 MB | 11 to 43 s | 0.80 to 0.85 GB | 2 min 38 s to 5 min 40 s, 0.90 GB |
| 60 km global, WOOF-ArWen route (`tempo_edmf`), 4 hours | 163,842, 55 | 158 | 259 to 266 MB | 10 to 56 s | 0.96 to 1.06 GB | 1 min 8 s to 2 min 43 s, 1.11 GB |

The mesh file is 14.6 MB, written once in 1 to 2 s. These were measured with the writer of engine 0bc754148c; both
stores were then byte for byte the ones the engine's globe kit writes from the same frames with its own build.

Not in it: the page's styles file (`rw_store_styles`, the fixed colour ranges) is not written by this door, and the
store is not uploaded anywhere.
