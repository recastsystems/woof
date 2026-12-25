# The product door: `woof hex products`

A forecast's history on any mesh in, the standard product set out, through
the Rust renderer. It is also the forecast door's last stage: a bare
`woof hex forecast ...` ends by drawing `<out>/products/`
(`--no-products` stops at the history frames and prints this command). By
default the product stage runs as its own CPU-only process, started with the
forecast: it draws each hour's maps as the hour is written (log
`<out>/first-look.log`) and the whole-run maps once the forecast process has
ended (log `<out>/products.log`), and the forecast returns as soon as its
receipt is written, so its cards are released while the maps draw: on four same-host
cards an in-command product stage held about 66 GB per card for 30 minutes
after the forecast ended (rented box, 2026-10-13). `--no-products-detached` runs
the stage inside the forecast command after its last step instead; before it starts, the door
empties its device memory pools and prints how much it released and how much
is still in use.

```
woof hex products RUN/fc
```

Beside the maps the door keeps the run's store, `<out>/<case>/store/`: every hour on every view of the mesh (the globe
and one grid per spacing tier), each with the planes the globe, the soundings and every offered map read (the `globe`
keep profile; every plane with `--store-record-all`), from which `woof hex redraw` draws any offered product, hour and
view again with no history file ([the kept store](store.md)). `--no-store` leaves it out.

`RUN/fc` is the forecast door's `--out` folder. Its `forecast-receipt.json`
names the grid the run was bound to, the init it started from and its start
time, so nothing the forecast already knew is typed again, and the products
are filed in `RUN/fc/products`. Every one of those can still be given
(`--mesh`, `--init`, `--simulation-start`, `--out`), and must be for frames
that have no receipt beside them (`--history FILE... --mesh GRID.nc --out
DIR`). A path the receipt names that is no longer on disk is refused as the
receipt's, with the flag that replaces it.

## What it draws

| View (domain folder) | When | Products |
| --- | --- | --- |
| `global` | always | whole sphere at the mesh's own median spacing; on a variable-resolution mesh (a zoom globe), at its picture's pixels (0.2 degrees across 1800) when the median is finer |
| `refined-core` | the mesh has a refined region | the cells within 2x the finest spacing, at their spacing |
| `refined-context` | the mesh has a refined region | the core and its transition rings, 8x the core's half-width; one picture (never tiles under `--tiles auto`) |
| `north-america`, `europe`, `south-america`, `africa`, `asia`, `australia` | the mesh is uniform | one close-up a continent (Asia: east and south Asia; Australia with New Zealand); ground extents; dx from the cells inside |
| `--region NAME=region:CLAT,CLON,W_KM,H_KM` | asked for | the same rule |
| `points` | always (unless `--no-points`) | a skew-T log-p sounding for every stored hour (`--sounding-every-hours H`: every H hours) and one meteogram per point |

Every view draws every map the run carries the fields for (`--map-set full`,
the default): the surface maps (temperature, dewpoint, humidity, wind, gusts,
pressure, visibility and fog, heat index and apparent temperature, wet-bulb,
the fire-weather maps), height, wind, temperature, humidity and vorticity from
850 to 200 hPa, cloud by layer (a full-size map each for total, low, middle and
high cloud), precipitation, moisture transport, the freezing levels, simulated
satellite and radar, the CAPE and CIN of each parcel, helicity and shear.
Regional views add the storm-scale maps: updraft helicity and its tracks, 1 km
reflectivity, lightning, vertical motion and, with cells finer than 4 km, the
hour's and the run's largest hail. Left out, and drawn by name with
`woof hex render --products`: the ECAPE family (it doubles a view's time), the
single wind components, and maps that repeat another's shading.

The heat and cold maps are drawn where they show something: the wet-bulb globe
temperature from the first frame on which one cell in a hundred of the map
reaches 50 F (10 C), where its colours begin, the heat index once as many reach
80 F (27 C), and wind chill once as many have air at 50 F or colder. Fewer is a
speck on a map of one colour. A view without one names it once, with the reason,
as `UNAVAILABLE` in its output and under `products_unavailable` in its
manifest; it counts as neither skipped nor failed. A view's own list in
`WOOF_HEX_VIEW_PRODUCTS`, or `woof hex render --products wbgt_2m`, draws the
map whatever it shows.

`--map-set standard` (or `WOOF_HEX_VIEW_PRODUCTS=standard`) draws the shorter
set of 0.7.13. What the full set costs, for one hour of a 120 km globe
(16 December 2026 12Z + 1 h, 32 processor threads on a busy host): the global
view at 1800 x 1000, 86 maps against 15, took 222 s of processor time against
66, held 22.3 GB against 16.4 and wrote 129 MB against 22; the Europe view, 96
maps against 41, 5.2 s against 2.8, 80 MB against 30. Where the host's memory
cannot hold the full set's import, the view draws the standard set and says so.

Precipitation type is one map: rain green, freezing rain pink, ice pellets
orange, a mix purple and snow blue, each in three depths by rate (under 1, 1 to
4 and over 4 mm an hour). It is the model's own: where rain, snow
and graupel reach the lowest level at 0.1 mm an hour or more, the frozen mass
fraction and the 2 m temperature choose the type. The four yes/no maps
(`categorical_rain` and its companions, or `precipitation_type`, all four on
one sheet) and the cloud sheet (`cloud_cover_levels`) are drawn when named. A
`WOOF_HEX_VIEW_PRODUCTS` list that names one still draws it.

Units: every map of a view, the rain and the temperature extremes over a window
of hours included, is in one system. `--units auto` (the default) takes US units
inside the United States and metric elsewhere, by the place the run was made
for; `--units us` and `--units metric` say which.

A limited-area run's maps shade the ground outside the forecast grey and draw
the forecast's edge; the line under the title says "outside the line: no forecast".
The outer seven rows of cells, which follow the driving model, are not drawn and
lie in the grey.

Interval maps (`WINDOWED_PRODUCTS`): 1 h, 6 h, 12 h and 24 h precipitation, the
strongest 10 m wind of the hour, the run and each day, and the maximum, minimum
and range of 2 m temperature, dewpoint, relative humidity and vapour pressure
deficit over hours 0-24, 24-48 and 0-48.
Each is the difference or the extreme of several stored frames, so each view
imports its whole series into ONE renderer store (`woof hex render
--series`) and the renderer closes each window from the frames it holds:
6 h precipitation at f012 is the stored total at f012 minus the one at f006,
filed at f012. The door requests a window only when the stored frames can
close it: 1 h precipitation, the run-maximum wind and the daily temperature
extremes need every hour stored, 6 h precipitation every 6 h, and the 0-24 h
windows a day of run. A window the frames cannot close is not requested; the
manifest's `windows_not_requested` names it with the cadence that rules it out
(a 3-hourly history has no 1 h precipitation, and a snapshot every 3 h is not a
daily maximum temperature). The global rows store hourly frames by default
(`global-120km`, `global-60km`, `global-30km`), so every default product draws;
`global-15km` stores every 3 h, where hourly frames would cost about 125 GB a
day, and `--history-every-minutes 60` adds the hourly windows. A frame before
the first window closes carries a skip in its view's manifest. The same store
also means one renderer start per view instead of two per frame.

The strongest-wind maps read the largest 10 m wind of every model step, not the
wind at the hour: the history holds it as `wind_speed_10m_max` (m s-1), restarted
after each frame at a whole hour of lead, on both physics routes. A history
written before this field existed draws the largest of its hourly winds, and the
map says so. Across a move of a storm-following run the older mesh's frame of the move gives the hour that ended there,
for the strongest wind and for the updraft helicity tracks.

Snowfall: a view with snow in it (1 cm on the ground, or snow fallen since the start) also draws the run's snowfall so
far at every stored hour, at ten to one (`snow_10to1_total`) and by the Kuchera ratio (`snow_kuchera_total`), from the
accumulated precipitation, snow and graupel (`rainnc`, `rainc`, `snownc`, `graupelnc`) every run stores. Each stored
interval counts by the precipitation type at its end: snow and sleet at ten to one, snow alone by the Kuchera ratio; a
rain-snow mix counts its snow and graupel as snow; under rain or freezing rain only the interval's snow and graupel
count, as sleet (ice that fell before the change, or pellets in the freezing rain). Ten to one gives sleet more depth
than it has on the ground (about two to three to one), so that map reads high where sleet falls. Ice that lands where the 2 m air is 3
C or warmer is hail or melting graupel, and neither map counts it. A run on the RUC land
model draws that model's own snowfall depth as well (`snowfall_window`).

The set is the renderer's own slugs (`products_door.view_product_lists`). A
member a history cannot draw is not dropped silently: the manifest's
`products_unavailable` names it with the renderer catalog's own reason (for
example `hail_max_hailcast` on a run without the hail model).

Views draw side by side (`--jobs`, default 3): each is its own converter
and renderer pass over the frames, with its own scratch folder. Inside a
view, frames are converted and imported several at a time (`--frame-jobs`,
default `auto`; `rw_mpas_convert --jobs`, `rw_wrfbatch --import-jobs`). A
frame's conversion and its imported fields depend on that frame alone, so
the pictures are the same for every setting; what changes is memory, one
history and its fields per frame in flight. `auto` plans on half of the
host's available memory, shared by the views drawing side by side, at eight
history files per frame in flight (measured: 7.9 on 30 km global frames,
6.8 on 48-3 km patch frames), two cores per frame, at most 64 (the
converter's own ceiling), and 1
where `/proc/meminfo` cannot be read. An engine built before these flags is
asked (its own `--help`) and runs one frame at a time; the door says so.
`rw_wrfbatch` takes no `--import-jobs`: it imports a series' frames on
lanes it sizes itself from the host's threads and memory, three quarters
of the host's available memory per renderer. So the views' renderer passes
are bounded on their own: as many at once as half of the available memory
carries at 12 GB each (or eight history files, whichever is more), at most
`--jobs`, and one at a time where `/proc/meminfo` cannot be read; the
conversions still run side by side. On a 31 GB host that is one renderer
at a time (measured: three side by side were killed for memory, 8 Dec 2026;
one at a time rendered all 3,401 maps of a 120 km global run at a 16,671 MiB
peak). The log line `PRODUCTS views side by side=...` names the count and
the manifest records it as `renderer_jobs`. A renderer the kernel kills is
named as such (`killed by SIGKILL: the host most likely ran out of memory`).

While a forecast runs, its doors draw each frame the moment it is written,
several frames at once (as many as the host's memory and cores carry), and
each view's converted frame is kept for the run in
`<products>.frame-cache-scratch/` so the pass after the forecast converts no
frame twice: it draws the whole-run maps (windowed precipitation, the run's
maximum wind, the 0-24 h temperature extremes) from those frames, the
soundings, and anything a live draw missed, then removes the cache.
Each hour's soundings are drawn with that hour's maps, into the run's own
`points/` folder and `points.json`, and the meteogram is drawn again over the
hours written so far; the pass after the forecast draws both whole.
The point pictures draw beside the views, and what they need
(`rw_hex_points`, `--init`) is checked before any view starts.

Soundings carry a hodograph (surface to 10 km above ground, coloured by
layer, Bunkers right and left movers marked) and, beside the surface-parcel
numbers, mixed-layer and most-unstable CAPE, 0-1 km shear and 0-1 km and
0-3 km storm-relative helicity. Helicity is taken about the cyclonic Bunkers
motion: the right mover north of the equator, the left mover south of it,
and the chart says which. The temperature and dewpoint lines start at the
ground, with the 2 m values at the surface pressure, and the lowest wind barb
is the 10 m wind. A cap reads `--`, and is `null` in `points.json`, where the
parcel never rises freely: nothing there can form for it to hold down, and
the map beside it is blank.

Points: `--points 'Name@LAT,LON;...'`, on every command that runs a forecast
and on `products`. By default a region draws the place it was asked for
(`--point LAT,LON`) first, then the listed cities on its mesh, nearest first,
up to eight points; a region given as a shape, and each fine region of a zoom
globe, draws its own centre first. A point within 3 km of a listed city
carries the city's name. A uniform global mesh draws seven cities, one or two
a continent: Oklahoma City, Sao Paulo, London, Nairobi, New Delhi, Tokyo and
Sydney. A
point off a limited-area mesh is refused by name. When frames are stored more
often than hourly the soundings are on the whole hours (a run shorter than an
hour: every frame).

## A sounding anywhere

Every run stores the whole column of every grid it draws, for every whole hour, so a sounding at a place nobody named
needs no history file and no new forecast:

```
woof hex sounding RUN --point 36.4,-99.1
woof hex sounding RUN --point Home@36.4,-99.1 --point -33.9,151.2 --every-hours 3 --out soundings/
```

`RUN` is the folder the forecast was run into, finished or still running. Each place is drawn from the finest grid that
covers it: a zoom globe's fine region, else the continent, else the globe (`--grid NAME` picks one). The pictures are
the full sounding window (skew-T, hodograph, parcels, indices), each with its levels and numbers beside it as `.json`,
under `RUN/soundings/<grid>/soundings/<valid-day>/`. A run with no stored columns (`--no-products`,
`WOOF_COLUMNS=off`) is refused with the command that writes them.

## Layout (the render folder law)

```
<out>/<case>/<domain>/<product>/<valid-day>/<grid>_<domain>_<product>_f<lead>.png
<out>/<case>/points/sounding-<point>/<valid-day>/sounding_<point>_<YYYYMMDD_HHMM>_f<lead>.png
<out>/<case>/points/sounding-<point>/<valid-day>/sounding_<point>_<YYYYMMDD_HHMM>_f<lead>.json
<out>/<case>/points/sounding-<point>/<valid-day>/sounding_<point>_<YYYYMMDD_HHMM>_f<lead>.txt
<out>/<case>/points/meteogram-<point>/<init-day>/meteogram_<point>_<YYYYMMDD_HH>.png
<out>/<case>/products-manifest.json
<out>/<case>/index.html
```

`index.html` lists every delivered picture by view and product in lead
order, with relative links, so the case folder can be copied anywhere and
opened in a browser.

`<case>` defaults to `<mesh>-<YYYYMMDDHH>` read from the mesh file name and
the run start (`--case` names it). Each view keeps its render manifest
(engine digests, remap digest, per-frame precipitation budget) in its own
folder; `points/points.json` holds every number a sounding or meteogram
shows, with each picture's own path from the folder `points.json` is in.
Beside each sounding are its levels, the ground first: the `.json` has
pressure (hPa), height above sea level (m), temperature and dewpoint (C) and
wind (m/s, and direction and speed in knots); the `.txt` is the text form
SHARPpy opens. `points.json` gives their paths as `profile` and `sharppy`.

## How mesh fields reach the render grid

`rw_mpas_convert --remap product` (the door default, `crates/rw-mpas/src/remap.rs`):

* **State** (temperature, pressure, moisture, wind, heights, reflectivity,
  fluxes): linear barycentric interpolation inside the triangle of the three
  cell centres that meet at each MPAS vertex (`cellsOnVertex`), the mesh's
  own Delaunay dual. It reproduces a linear field exactly (unit test on the
  sphere to 1e-5), never overshoots its three cell values and has no
  cell-edge steps. On the 30 km global mesh every one of the 885,780 window
  points fell inside a triangle of its nearest cell (0 needed the second
  ring, 0 clamped).
* **Accumulated precipitation** (`RAINC`, `RAINNC`, `SNOWNC`, `GRAUPELNC`):
  first-order area-conservative. A pixel's value is the area-weighted mean of
  the cells overlapping its footprint on the sphere; overlaps are measured by
  quadrature on an n x n sub-grid of each pixel (n >= 8, and at least eight
  samples across the smallest cell under the pixel), weighting each sample by
  the exact area element of the footprint. MPAS cells are the Voronoi regions
  of their generators, so a sample belongs to its nearest cell centre. For a
  window that holds the whole mesh the converter prints and records the
  window integral of RAINC+RAINNC against the mesh's own
  `sum(value * areaCell)`; a regional window claims no budget. Measured
  2026-10-12: on the 30 km global mesh at its own spacing the relative
  difference stayed between -8.6e-5 and +1.1e-5 over eight 6-hourly frames
  (window area within 2.9e-6 of the mesh's); on a 48-3 km mesh drawn globally
  at 48 km, where one pixel holds about 250 cells, -1.6e-4 and -1.0e-4.
* **Categories and soil** (`LANDMASK`, `LU_INDEX`, `TSLB`, `SMOIS`): the
  nearest cell's value. A category has no average, and soil arrays carry
  placeholder values over water that a blend would smear into the coast.

The method per variable is metadata (`fieldmap.rs` `CONSERVATIVE_FIELDS`,
`NEAREST_FIELDS`, linear otherwise), written into every frame as each
variable's `MPAS_RESAMPLE` attribute. `--remap nearest` keeps the frozen
nearest-cell map (every value a model cell's own, extremes untouched);
`--compose` frames always use it, because a composite switches source point
by point and has no single mesh to interpolate across.

Soundings and meteograms (`rw_hex_points`) use the same linear interpolant
as the maps, so a sounding agrees with the map under it. Sea-level pressure
on a meteogram is the maps' Shuell reduction, as the GFS post computes it,
from the lowest model level through a 6.5 K/km column. CAPE and the cap on a
sounding are the maps' own parcel (wrf-core's `cape_cin_core`): the surface
parcel from the 2 m state, the mean of the lowest 100 hPa, and the most
unstable level of the lowest 300 hPa. Storm motion and helicity are the
maps' too, on these soundings and on the ones `woof hex sounding` draws.

## A step that makes no progress

Progress is what the system counts for a process and everything under it: processor time used, and bytes read or
written. A converter, import or render that does nothing at all for 600 seconds is stopped, its view fails by name
(`view europe: CONVERT made no progress for 600 s`), and the other views go on. A slow step is not a stopped one: a
few seconds of processor time, or a few megabytes to or from a disk, in those 600 seconds are progress. Waiting for
another process (the host-memory budget, another draw's import) is not counted.

When the pass's own threads are held inside a library, nothing can interrupt them. The pass then finishes the views
that still move, names each view left open with the line it stands at, writes every thread's stack to its error
output and ends with exit 6. The forecast's files are whole, and the same command draws what is missing.

`WOOF_HEX_STEP_STALL_S=600` is the limit in seconds and its default; `0` turns the watch off. It also covers `woof hex render`, the
maps drawn while a forecast runs, the point pictures and the kept store. The watch reads `/proc`, so it works on Linux
only.

## Refusals

* No history frame in `--forecast`: named, with what to pass instead.
* `rw_hex_points` absent: refused before any view is drawn, by the shared engine
  ladder (`engines.POINTS`: `--points-exe`, `$WOOF_HEX_RW_HEX_POINTS`,
  `$WOOF_RW_HEX_POINTS`, woof's bridge directories, `PATH`; a build beside
  the converter in use is taken first), with the build line and `--no-points`.
  `woof hex doctor` lists it with the other engines. As the forecast's
  automatic last stage the door does not refuse for this: it draws the maps,
  prints `PRODUCTS soundings and meteograms skipped: ...` with the rerun
  command, and the forecast's exit code is unchanged.
* Soundings without `--init`: zgrid lives only there.
* `--remap product` with `--compose`: no single mesh to interpolate across.
* A uniform mesh's `refined-core` view is not a failure: the converter's
  "no refined region" refusal switches the door to the default regions.

Exit codes: 0 every view and the points were drawn; 1 a view or the points failed
(the manifest's `failed_views` and `points.refusal` say which); 2 a named
refusal before anything was drawn.
