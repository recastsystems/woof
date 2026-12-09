# Other commands

The commands below are in `woof hex --help` and are not covered by the guides the README links.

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
  with a point-source table, and differences the matched frames: the control is derived from the same command, the
  door refuses unless the two legs differ in the table alone, and its summary says a difference between the legs is
  a model result, not a measurement of the atmosphere.
- `woof hex add-nest RUN --lat LAT --lon LON` adds a WOOF-ArWen nest to a hex run while it runs, on the box already
  running the parent: it starts from a frame the parent has closed (`--start now` by default, or `--start -2h`) and
  is fed by the parent as it writes each frame; `--watch` starts one for every nest a `[hex_nests]` trigger writes.
  The nest's boundaries come at the parent's own history spacing (every 15 minutes from a parent that writes every
  15 minutes); `--cadence-minutes` or `--cadence-hours` picks a coarser whole multiple of it.

The kept store of a run and its globe store are described in [the kept store](store.md).
