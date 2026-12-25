# Wildfire smoke

`--smoke` runs NOAA's smoke scheme (the one in NOAA's RRFS on MPAS) on the GPU, with real fires seen by satellite. It is
experimental and off by default.

```sh
woof hex regional --point 45.5,-113.1 --source hrrr --cycle 2026-08-12T20 --hours 6 --work-dir my-region \
    --physics-suite hrrrv5 --smoke
```

The same flag works on `forecast`, `country`, `mesh-plan --run` and every other command that runs a forecast.

## What it does

1. It turns the scheme on with the settings NOAA's RRFS workflow uses: plume rise, dry and wet deposition and settling
   on, one smoke tracer. `--physics KEY=VALUE` still changes any of them, for example `--physics plume_alpha=0.1`.
2. It fetches the RAVE fire files (NOAA, public domain, hourly, 3 km, about 5 MB each), adds each fire to the mesh cell
   it lies in, and writes one small file for each hour to `forecast/smoke-fires/`. The downloads are not kept.
3. It puts each hour's fires into the scheme as the forecast reaches that hour. `smoke-fires.json` in the same folder
   says which RAVE hour each forecast hour read.

A forecast cannot know the fires after its start, so each hour reads the same hour of the day before the start, again
for each further day. That is NOAA's own choice for its forecasts. For a past case, `--smoke observed` reads the hour
itself. An hour RAVE published no file for reads the same hour one day earlier, up to three days back; if there is none,
the fires of the hour before stay. The run says so in both cases.

The run prints how much is burning before it starts:

```text
SMOKE on: fires of RAVE 2026-08-11 20 UTC, 60 of 9318 cells burning, 28169 MW
```

## What comes out

The history files hold `PM2_5` (ug m-3, every level), `aod550`, `vis`, the fire power `frp_out` (MW) and the plume's top
and base level (`max_bb_plume`, `min_bb_plume`), the smoke itself, `smoke_fine`, and two planes made for maps:
`smoke_surface_concentration` (ug m-3, the lowest level) and `smoke_column_mass` (kg m-2, the whole column). The run's
own maps include both.

## Where it runs, and where it does not

- On the `hrrrv5` suite. Another suite is refused while the run is planned, before anything is downloaded.
- Over North America, which is what RAVE covers.
- On one card or on several cards of one machine (`--samehost-devices`), on a mesh that stays where it is. The
  forecast's own process fetches and maps each hour once; every card takes the fires of its own cells, and the two
  smoke planes are gathered into the one history file.
- Each forecast hour burns its own hour of RAVE: the emission and the height of the plume change on the first step of
  the hour. NOAA's code makes that change on the step before, when the fires of the hour before are still in, so there
  every hour after the first burns the hour before it; `--numerics strict` keeps NOAA's words.
- Rain takes smoke out of cloud at the rate the cloud water turns to rain. NOAA's code takes it out of clear air as
  well, and more of it the shorter the step; `--numerics strict` keeps that.
- Smoke that is already in the air at the start, and smoke that arrives through the edge of a region, are not there:
  every run starts clean.
- Dust (`config_dust_scheme`) is in the same scheme and runs on the GPU, but it needs a soil file for the mesh that no
  command makes yet.

The simpler tracer option of `woof hex global --chemistry-config` is a separate path: see
[chemistry transport](chemistry-transport.md) and [chemistry sources](chemistry-sources.md).
