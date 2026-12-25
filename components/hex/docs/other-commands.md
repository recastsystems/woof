# Other commands

The commands below are in `woof hex --help` and are not covered by the guides the README links.

- `woof hex sounding RUN --point LAT,LON` draws the full sounding window at any place and every stored hour of a
  finished or running forecast, from the columns the run stored with its maps
  ([products door](products-door.md#a-sounding-anywhere)).
- `woof hex levels RUN` writes a run's native model levels for the globe: every 3-D field on every model level
  and hour, one cell-exact plane each, beside the run's tiles (`--follow` keeps up with a running forecast). It
  writes nothing unless asked: the globe and tiles doors run it with `--levels`.
- `woof hex globe-check FOLDER` is the publish gate of a globe tile folder. Before upload it decodes every plane
  as the page does and refuses blank fills and missing hours. Given the bucket's listing (`--published`), it also
  refuses a published key that would get new bytes. After upload (`--stage after`) it refuses a file whose checksum
  differs, or a key the manifest names that is not there.
- `woof hex lbc-wait LBC_DIR` waits for a regional run's background boundary producer. It returns once every hour
  in `lbc-series.json` has its checked ready receipt, in order, and exits 1 naming the cause if the producer failed
  or `--timeout` passed. A folder written by a foreground `lbc` run is returned as it is.
- `woof hex pair <forecast flags> --source-table <table> --pair-out <dir>` runs one forecast twice, without and
  with a point source, and differences the matched frames. `--source-table` also works on a single `forecast`,
  `regional` or `global` run. The table is text, one waypoint a line:

  ```text
  time,                 lat,   lon,    height_m, rate_kg_s
  2025-05-16T18:00:00Z, 38.10, -85.60, 50,       2.0
  2025-05-16T21:00:00Z, 38.10, -85.60, 50,       0
  ```

  A rate holds until the next line, the source moves in a straight line between two places, and the last line ends the
  release. The mass goes into the cell and level the source is in, then rides the model's own transport, mixing and
  settling. The history holds the tracer (`plume`, kg per kg of dry air), `plume_column_mass` and
  `plume_surface_concentration`, and the maps of the run draw them. The tracer is passive: it changes no weather, so
  the weather of the two legs is the same and the plume is the difference. It runs on the `convection_permitting`,
  `mesoscale_reference` and `hrrrv5` suites, on one card and a mesh that stays where it is; a run that names no
  physics takes `convection_permitting`. Lines such as `# settling_m_s = 0.01`, `# dry_deposition_m_s = 0.001` and
  `# name = ash` above the columns set the tracer.
- `woof hex add-nest RUN --lat LAT --lon LON` adds a WOOF-ArWen nest to a hex run while it runs, on the box already
  running the parent: it starts from a frame the parent has closed (`--start now` by default, or `--start -2h`) and
  is fed by the parent as it writes each frame; `--watch` starts one for every nest a `[hex_nests]` trigger writes.
  The nest's boundaries come at the parent's own history spacing (every 15 minutes from a parent that writes every
  15 minutes); `--cadence-minutes` or `--cadence-hours` picks a coarser whole multiple of it.

## A run that stopped, or that should go on longer

`woof hex resume FOLDER` goes on with a run from its newest checkpoint. FOLDER is a forecast's `--out` folder, or the
`--work-dir` of `global`, `regional`, `country`, `ensemble` or `mesh-plan`. The original command given again in the same
folder does the same. `--hours N` runs a forecast on to N hours, and a region writes its boundaries through the new end.
Every hour already made is kept: a folder that holds another forecast's output is moved beside its place, never removed.

- Every forecast keeps a rolling checkpoint, written beside the steps: every hour of forecast time at 3 km, every 6 h
  at 15 km, once a day at 60 km; the newest one stays on disk. `WOOF_HEX_ROLLING_CHECKPOINTS=off` writes none, and a
  disk or a host without room for one is named and gets none.
- A step that loses stability sends the forecast back to its newest checkpoint (its start in the first hour) and on
  with half the step, at most twice for one place, then back to its own step past it. One line says so. The hours
  already finished are drawn either way. `GPUWM_HEX_RECOVERY=off`, and strict numerics always, stop at that step.

## A drawing program that does not run

A run says before its first step which of the programs it draws with does not load on the system, and why (a program
built against a newer C library than the system's, for example). A program that only draws never fails a forecast: the
run ends as a success with its files kept, and names what was not drawn in its last lines and in
`products-missing.json` in the forecast folder. `woof hex products FORECAST`, the command that file gives, draws it
from the files on disk.

The kept store of a run and its globe store are described in [the kept store](store.md).
