# Storm surge from a finished forecast: `woof surge`

`woof surge` takes the wind and pressure of a finished forecast and computes how the sea answers: water
level, storm surge and coastal flooding, on the GPU.

```
woof surge runs/my-hurricane
```

The one argument is the forecast's output folder. The sea floor and the coast come from NOAA's ETOPO 2022
(30 arc-seconds, about 0.9 km) and are fetched for the forecast's area on the first run, then kept in
`~/.woof/cache/surge`. Nothing else has to be installed: the kernels are compiled the first time by the
compiler that comes with the pip install, and `rw_bathy`, the program that reads and writes the files, is
fetched with `woof fetch-bridges` or on first use.

What it writes, in `surge/` inside the forecast folder (or `--out`):

| file | what it holds |
|---|---|
| `surge.nc` | `water_level` and `inundation_depth` at each output time, `max_surge` and `max_inundation_depth` over the run |
| `maps/` | maps of the highest surge, the deepest flooding and the water level at each output time |
| `receipt.json` | grid, sources, steps, times and the mass balance |

## Options

| option | use |
|---|---|
| `--spacing-km 1` | surge grid spacing. ETOPO resolves about 0.9 km, so a finer grid needs a finer sea floor |
| `--domain 2` | drive it with a nest instead of the outer grid |
| `--output-hours 1` | hours between water-level frames |
| `--water-level 0.6` | start the whole sea higher, for a storm that arrives at high tide |
| `--bathymetry FILE.nc` | your own sea floor and land heights: 1-D `lat` and `lon`, metres, positive upward |
| `--no-maps` | the NetCDF only |
| `--finish` | write the products and maps again without integrating again |

Hourly forecast output is what the wind is interpolated from in time. With output every three hours a fast
storm's strongest wind can fall between two files, so ask the forecast for hourly output.

## What it computes, and what it leaves out

It solves the nonlinear shallow-water equations on a regular latitude and longitude grid, with wind stress,
air pressure, the Earth's rotation and bottom friction. Land floods and dries. At the open sea edges water
leaves freely and the level follows the air pressure. The solver is described in
`woof/ocean/surge/README.md`, with a measured hurricane case.

It leaves out tides, waves and river water. The sea starts at rest when the forecast starts, so a run should
begin well before the storm arrives. Heights are ETOPO's, on the EGM2008 geoid, close to mean sea level; dunes,
levees, channels and streets narrower than the grid are not in it. Read the result as the surge a storm of
this wind can raise along a coast, not as the flood depth at an address.

Winds are the forecast's 10 m winds turned to true east and north. Sea-level pressure is the forecast's surface
pressure brought to sea level with its 2 m temperature. The forecast's grid may be any projection; the surge
grid is the largest latitude and longitude box inside it. A forecast that crosses 180 degrees longitude needs
`--bathymetry`.

## Your own case file

`woof surge CASE.json --out OUTPUT` runs a case written by hand: any wind and pressure on a regular grid, any
sea floor, tide gauges to verify against and an optional tide at the open edges. The fields are listed in
`woof/ocean/surge/README.md`.

## With waves

`woof ocean run` couples the same surge solver to the spectral wave model on one grid. Its inputs are described
in `docs/ocean/README.md`.
