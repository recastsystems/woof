# Nudging: hold a forecast to its driving model

A region runs free inside its lateral boundaries. Over a day that is what it is for; over several days its large-scale flow
can leave the driving model's, and the rain falls in another place. `--nudge` holds it: above the boundary layer, wind and
temperature are relaxed toward the driving model while the forecast runs. It is experimental and off by default. Without the
option nothing changes.

```sh
woof hex regional --point 39.5,-98 --fine-dx-m 12000 --radius-km 1400 --source gfs --cycle 2026-12-18T12 \
  --hours 120 --work-dir run --nudge spectral
```

A region needs nothing more: every boundary file holds the driving model on the whole mesh, and the target between two
boundary times is their linear mix. `forecast` takes the same options and reads its `--lbc-dir`.

A globe has no boundary files, so `global --nudge` makes them first: the hours of the source and cycle it started from,
every 6 h, on its own mesh, in the run folder's `nudge/`. On the 40,962 cells of 120 km each is 81 MB. A run that goes on
past its source is held until the source ends.

```sh
woof hex global --row global-60km --source gfs --cycle 2026-12-18T12 --hours 120 --work-dir globe --nudge spectral
```

| Option | Default | What it does |
|---|---|---|
| `--nudge spectral` | off | holds the large scales alone, so the storms stay the region's own |
| `--nudge grid` | off | holds every scale; it damps storms too |
| `--nudge-scale-km` | 1000 | spectral: the wavelength held at half strength, longer ones more, shorter ones less |
| `--nudge-seconds` | 5000 | relaxation time |
| `--nudge-from-m` | 1500 | height above the ground where it begins; whole 1500 m higher |
| `--nudge-moisture` | off | holds the water vapour as well |
| `--nudge-dir` | the run's own files | another folder of `lbc.*.nc` files on this mesh |

## How it works

At each step the held physics tendencies of temperature, wind and, when asked, vapour take `(target - forecast) / time`, the
form of WRF's analysis nudging. The boundary zone keeps its own relaxation and takes none of this one. The difference is
formed again every 10 minutes of the forecast, or every eighth of a shorter relaxation time, and held between.

MPAS cells have no rows and columns for a Fourier transform. `spectral` averages the difference over an even grid on the
sphere, 187 km apart for 1000 km, and spreads the averages by a Gaussian whose response is one half at the named
wavelength. A wave of 4000 km keeps 0.96 of its size and one of 100 km less than 0.01. For the wind, each average is the
wind that fits the normal components of its edges best, so a uniform wind passes through unchanged.

It ends at the last boundary time. The run's receipt has a `nudging` block with the settings, the number of steps and where
it ended.

## Limits

- One time step for the whole mesh: it is refused with a local time step.
- On several cards the averages are summed over the cards of one machine, so no seam between two cards enters them. A run
  over several machines is refused.
- A globe's ensemble (`global --members`) is refused: its members would all be held to one forecast.
- Surface fields and geopotential height are not nudged. woof's own nudging, on its grids, relaxes the height as well.
- A forecast held to an analysis of its own future is a hindcast. Held to the driving model's forecast, it is a forecast.
