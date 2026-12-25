# Mesh Studio: draw a variable-resolution mesh (experimental)

`docs/mesh-studio/index.html` is a planning page that runs offline in a browser. It is
experimental and changes no default: nothing in the package reads it, and no door calls it.

Open the file in a browser. Draw refinement regions as polygons, ovals or caps, or trace a
centreline with a width. You can also fit regions to one of four synthetic 12-member hazard swaths.
The page shows:

- the target cell count;
- the finest spacing;
- a planning time step;
- the cell share by regime (under 5 km, 5-10 km, 10-18 km, over 18 km);
- a comparison with a 3 km CONUS cap and a uniform 15 km globe.

**Export spec** writes `custom.json`, the generator's resolution spec. It also prints the commands
that size it, build it and run a forecast on it:

```sh
woof hex mesh-plan --spec custom.json               # the generator's own count and every gate
woof hex mesh-plan --spec custom.json --card CARD   # adds the device footprint on that card; an unknown name lists the known ones
woof hex mesh-plan --spec custom.json --generate --out-dir my-mesh   # builds the mesh, its land and terrain
woof hex zoom --spec custom.json --work-dir my-run   # builds it and runs a forecast on it
```

The page counts cells with the generator's own rule. It sums 2 / (sqrt 3 dx^2) over the
generator's 200,000-point Fibonacci lattice on a 6,371.229 km sphere. It counts both geometry 2
(the continuous ramp, the default since 0.6.2) and geometry 1 (`--geometry 1`, the halving
ladder).

## Checked against the generator (29 Nov 2026 UTC)

Each of the page's six designs was exported, then sized two ways:

- the generator `woof hex` 0.7.0 pins (`engine-bridges.json`, sha256 `d67b9e14...`),
  `rw_mpas_mesh --dry-run`;
- `woof hex mesh-plan`.

| design | page, geometry 2 | generator and mesh-plan | page, geometry 1 | generator and mesh-plan |
|---|---|---|---|---|
| multi-hazard swaths | 2,446,108 | 2,446,108 | 1,316,618 | 1,316,618 |
| Greenfield storm sector | 2,029,979 | 2,029,979 | 1,324,659 | 1,324,659 |
| synoptic + mesoscale | 2,089,013 | 2,089,013 | 1,621,833 | 1,621,833 |
| Rossby storm-track belt | 1,399,900 | 1,399,900 | 1,494,177 | 1,494,177 |
| 3 km CONUS cap | 3,911,990 | 3,911,990 | 1,616,544 | 1,616,544 |
| uniform 15 km | 2,617,840 | (closed form) | 2,617,840 | (closed form) |

The geometry-1 column was checked with the generator's dry run and `mesh-plan --geometry 1` for all
five designs.

The multi-hazard design was also built whole with `--geometry 2 --rings keep`:

- **cells:** 2,446,338, against a target of 2,446,108 (+0.01%);
- **time:** 4 min 1 s on a 24-core host;
- **quality:** no obtuse triangles;
- **receipt:** the build receipt's `region_attainment` row reads 2.25 / 3.00 / 3.00 km for the three
  regions, within 0.5% of the medians below;
- **shortest dcEdge:** 1,777.6 m. The page then admits a 12 s step: its limit is 0.9 x dcEdge / 125 m/s
  = 12.8 s.

Inside each drawn region, the median cell spacing came out within 0.5% of what was asked:

| region | asked | median | 5th-95th percentile |
|---|---|---|---|
| Pacific Northwest | 2.25 km | 2.246 km | 2.190-2.284 km |
| Plains | 3 km | 3.006 km | 2.907-3.074 km |
| Atlantic | 3 km | 2.986 km | 2.873-3.038 km |

## What the page does not do

- It does not estimate wall time or price.
- Its weather swaths are synthetic planning scenarios, not forecasts.
- Mesh relaxation, edge angles and the final time-step admission need the built grid.
- A built grid also needs its static file (`rw_mpas_static`, or `mesh-plan --generate`) before it
  can run.

The base map is Natural Earth (public domain). The page embeds the Source Sans 3 font under
OFL-1.1 (NOTICE section 21).
